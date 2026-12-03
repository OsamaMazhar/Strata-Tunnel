#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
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
constexpr DWORD frame_timeout = 120000, startup_timeout = 600000;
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
