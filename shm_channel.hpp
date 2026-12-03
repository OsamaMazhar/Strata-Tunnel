#pragma once
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <semaphore.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata_tunnel {
constexpr uint32_t protocol_magic = 0x31544853, protocol_version = 9, capacity = 96 * 1024 * 1024;
constexpr size_t vision_digest_bytes = 32, max_vision_grid_bytes = 12 + 64 * (12 + vision_digest_bytes);
constexpr uint32_t max_window = 8;
constexpr uint32_t max_prefill = 2048;
constexpr uint32_t frame_timeout = 120000, startup_timeout = 600000, no_timeout = UINT32_MAX;
inline unsigned long process_id() {
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return static_cast<unsigned long>(getpid());
#endif
}
enum class Kind : uint32_t { activation = 1, token, finish, finished, window, verdict, begin, begun, shutdown, stopped,
                             prefill, prefilled, checkpoint, checkpointed };
struct Window {
    uint32_t remaining;
    int32_t next_prompt;
    int32_t tokens[max_window];
};
struct Verdict {
    uint32_t keep, proposals;
    int32_t picks[max_window], drafts[max_window];
};
static_assert(sizeof(Window) == 40 && sizeof(Verdict) == 72);
struct Header {
    uint32_t magic, version;
    Kind kind;
    uint32_t cut, position;
    int32_t input;
    uint32_t bytes;
};
static_assert(sizeof(Header) == 28);
inline Header frame(Kind kind, uint32_t cut, uint32_t position, int32_t input, uint32_t bytes) {
    return {protocol_magic, protocol_version, kind, cut, position, input, bytes};
}
inline void require(bool condition, const std::string& why) { if (!condition) throw std::runtime_error(why); }
inline void validate(const Header& header, size_t room) {
    require(header.magic == protocol_magic && header.version == protocol_version, "SHM protocol mismatch");
    require(header.bytes <= capacity && header.bytes <= room, "SHM frame too large");
    const bool stop = header.kind == Kind::finish || header.kind == Kind::finished;
    const bool serial = header.input >= 0 &&
        ((header.kind == Kind::activation && header.bytes > 0) || (header.kind == Kind::token && header.bytes == sizeof(int32_t)));
    const bool speculative = header.input > 0 && header.input <= static_cast<int32_t>(max_window) &&
        ((header.kind == Kind::window && header.bytes > sizeof(Window)) || (header.kind == Kind::verdict && header.bytes >= sizeof(Verdict)));
    const bool prompt = header.input > 0 && header.input <= static_cast<int32_t>(max_prefill) &&
        ((header.kind == Kind::prefill && header.bytes > static_cast<uint32_t>(header.input) * sizeof(int32_t)) ||
         (header.kind == Kind::prefilled && header.bytes <= capacity));
    const bool control = header.input == -1 &&
        ((header.kind == Kind::begin && header.bytes <= max_vision_grid_bytes) ||
         ((header.kind == Kind::begun || header.kind == Kind::checkpoint || header.kind == Kind::checkpointed) && header.bytes == 0) ||
         ((header.kind == Kind::shutdown || header.kind == Kind::stopped) && header.position == 0 && header.bytes == 0));
    require(header.cut != 0 && (stop ? header.input == -1 && header.bytes == 0 : serial || speculative || prompt || control), "Invalid SHM frame");
}
inline std::string prefix(const std::string& id) {
    require(id.size() == 32 && id.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos, "Expected a 32-digit hex run ID");
    return "Local\\StrataTunnel-v" + std::to_string(protocol_version) + "-" + id;
}
#ifdef _WIN32
struct Handle {
    HANDLE value = nullptr;
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { if (value) CloseHandle(value); }
    void bind(HANDLE handle, bool fresh, const std::string& name) {
        const DWORD error = GetLastError();
        value = handle;
        require(value && !(fresh && error == ERROR_ALREADY_EXISTS), "Cannot acquire " + name + " (Win32 " + std::to_string(error) + ")");
    }
};
class Channel {
    struct Slot { Header header; alignas(64) uint8_t payload[capacity]; };
    std::string name_;
    Handle mapping_, empty_, full_;
    Slot* slot_ = nullptr;
    void wait(HANDLE event, DWORD timeout) {
        DWORD result = WaitForSingleObject(event, timeout);
        require(result == WAIT_OBJECT_0, "SHM wait failed: " + name_ + " (wait " + std::to_string(result) + ")");
    }
    void event(Handle& dest, const std::string& suffix, bool initial, bool fresh) {
        auto name = name_ + suffix;
        HANDLE handle = fresh ? CreateEventA(nullptr, FALSE, initial, name.c_str()) : OpenEventA(SYNCHRONIZE | EVENT_MODIFY_STATE, FALSE, name.c_str());
        dest.bind(handle, fresh, name);
    }
public:
    Channel(const std::string& name, bool fresh) : name_(name) {
        HANDLE handle = fresh ? CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Slot), name.c_str()) : OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
        mapping_.bind(handle, fresh, name);
        event(empty_, ".empty", true, fresh);
        event(full_, ".full", false, fresh);
        slot_ = static_cast<Slot*>(MapViewOfFile(mapping_.value, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Slot)));
        require(slot_ != nullptr, "Cannot map " + name);
    }
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;
    ~Channel() { if (slot_) UnmapViewOfFile(slot_); }
    void send(const Header& header, const void* data) {
        validate(header, capacity);
        require(data || !header.bytes, "Missing SHM payload");
        wait(empty_.value, frame_timeout);
        slot_->header = header;
        if (header.bytes) std::memcpy(slot_->payload, data, header.bytes);
        require(SetEvent(full_.value) != 0, "Cannot publish " + name_);
    }
    Header receive(void* dest, size_t room, DWORD timeout = frame_timeout) {
        wait(full_.value, timeout);
        const Header header = slot_->header;
        validate(header, room);
        require(dest || !header.bytes, "Missing SHM destination");
        if (header.bytes) std::memcpy(dest, slot_->payload, header.bytes);
        require(SetEvent(empty_.value) != 0, "Cannot release " + name_);
        return header;
    }
};
#else
inline bool posix_check(bool ok, const std::string& operation) {
    if (!ok) {
        const int error = errno;
        throw std::runtime_error(operation + ": " + std::strerror(error));
    }
    return ok;
}

inline std::string posix_name(const std::string& windows_name) {
    std::string name = "/" + windows_name;
    for (size_t i = 1; i < name.size(); ++i)
        if (name[i] == '\\' || name[i] == '/') name[i] = '-';
    return name;
}

class PosixSemaphore {
    std::string name_;
    sem_t* sem_ = SEM_FAILED;
    bool owner_ = false;
public:
    PosixSemaphore() = default;
    PosixSemaphore(const PosixSemaphore&) = delete;
    PosixSemaphore& operator=(const PosixSemaphore&) = delete;
    ~PosixSemaphore() {
        if (sem_ != SEM_FAILED) sem_close(sem_);
        if (owner_) sem_unlink(name_.c_str());
    }
    void open(std::string name, bool fresh, unsigned initial) {
        name_ = std::move(name);
        sem_ = fresh ? sem_open(name_.c_str(), O_CREAT | O_EXCL, 0600, initial)
                     : sem_open(name_.c_str(), 0);
        posix_check(sem_ != SEM_FAILED, "sem_open " + name_);
        owner_ = fresh;
    }
    void wait(uint32_t milliseconds) {
        timespec deadline{};
        if (milliseconds != no_timeout) {
            posix_check(clock_gettime(CLOCK_REALTIME, &deadline) == 0, "clock_gettime");
            deadline.tv_sec += milliseconds / 1000;
            deadline.tv_nsec += static_cast<long>(milliseconds % 1000) * 1000000;
            if (deadline.tv_nsec >= 1000000000) {
                ++deadline.tv_sec;
                deadline.tv_nsec -= 1000000000;
            }
        }
        int result;
        do {
            result = milliseconds == no_timeout ? sem_wait(sem_) : sem_timedwait(sem_, &deadline);
        } while (result == -1 && errno == EINTR);
        posix_check(result == 0, "SHM wait " + name_);
    }
    void post() { posix_check(sem_post(sem_) == 0, "SHM publish " + name_); }
};

class PosixMapping {
    std::string name_;
    int fd_ = -1;
    bool owner_ = false;
    size_t size_ = 0;
    void* view_ = MAP_FAILED;
public:
    PosixMapping() = default;
    PosixMapping(const PosixMapping&) = delete;
    PosixMapping& operator=(const PosixMapping&) = delete;
    ~PosixMapping() {
        if (view_ != MAP_FAILED) munmap(view_, size_);
        if (fd_ >= 0) close(fd_);
        if (owner_) shm_unlink(name_.c_str());
    }
    void* open(std::string name, bool fresh, size_t size) {
        name_ = std::move(name);
        size_ = size;
        fd_ = shm_open(name_.c_str(), O_RDWR | (fresh ? O_CREAT | O_EXCL : 0), 0600);
        posix_check(fd_ >= 0, "shm_open " + name_);
        owner_ = fresh;
        if (fresh) {
            posix_check(ftruncate(fd_, size) == 0, "ftruncate " + name_);
        } else {
            struct stat info{};
            posix_check(fstat(fd_, &info) == 0, "fstat " + name_);
            require(info.st_size == static_cast<off_t>(size), "Wrong SHM size: " + name_);
        }
        view_ = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        posix_check(view_ != MAP_FAILED, "mmap " + name_);
        return view_;
    }
};

class Channel {
    struct Slot { Header header; alignas(64) uint8_t payload[capacity]; };
    PosixMapping mapping_;
    PosixSemaphore empty_, full_;
    Slot* slot_;
public:
    Channel(const std::string& name, bool fresh)
        : slot_(static_cast<Slot*>(mapping_.open(posix_name(name), fresh, sizeof(Slot)))) {
        empty_.open(posix_name(name) + ".empty", fresh, 1);
        full_.open(posix_name(name) + ".full", fresh, 0);
    }
    Channel(const Channel&) = delete;
    Channel& operator=(const Channel&) = delete;

    void send(const Header& header, const void* data) {
        validate(header, capacity);
        require(data || !header.bytes, "Missing SHM payload");
        empty_.wait(frame_timeout);
        slot_->header = header;
        if (header.bytes) std::memcpy(slot_->payload, data, header.bytes);
        full_.post();
    }

    Header receive(void* dest, size_t room, uint32_t timeout = frame_timeout) {
        full_.wait(timeout);
        const Header header = slot_->header;
        validate(header, room);
        require(dest || !header.bytes, "Missing SHM destination");
        if (header.bytes) std::memcpy(dest, slot_->payload, header.bytes);
        empty_.post();
        return header;
    }
};
#endif

inline void check_reply(const Header& request, const Header& reply) {
    const auto expected = request.kind == Kind::activation ? Kind::token :
                          request.kind == Kind::window ? Kind::verdict :
                          request.kind == Kind::prefill ? Kind::prefilled :
                          request.kind == Kind::begin ? Kind::begun :
                          request.kind == Kind::checkpoint ? Kind::checkpointed :
                          request.kind == Kind::shutdown ? Kind::stopped : Kind::finished;
    require(reply.kind == expected &&
            reply.position == request.position && reply.cut == request.cut && reply.input == request.input, "Wrong SHM reply kind, layer, position or input token");
}
}
