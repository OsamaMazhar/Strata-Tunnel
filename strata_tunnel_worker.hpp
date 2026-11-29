#pragma once
#include "shm_channel.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace strata_tunnel {
inline uint32_t number(const std::string& text) {
    uint32_t result = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, result);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "Expected a nonnegative integer: " + text);
    return result;
}
inline std::string setting(const char* key) {
    const char* value = std::getenv(key);
    require(value && *value, std::string("Missing ") + key);
    return value;
}
inline std::vector<int> draft_taps(int layers) {
    std::vector<int> taps;
    std::istringstream input(setting("STRATA_TUNNEL_DRAFT_TAPS"));
    for (std::string item; std::getline(input, item, ',');) {
        const auto layer = number(item);
        require(layer < static_cast<uint32_t>(layers - 1) && (taps.empty() || layer > static_cast<uint32_t>(taps.back())),
                "DFlash2 taps must be strictly increasing, within the target layers");
        taps.push_back(static_cast<int>(layer));
    }
    require(!taps.empty(), "Empty DFlash2 tap list");
    return taps;
}

struct LayerSpan { int begin, end; };
inline LayerSpan owned_layers(const char* role, int layers) {
    const uint32_t cut = number(setting("STRATA_TUNNEL_CUT"));
    const bool head = std::strcmp(role, "head") == 0;
    require((head || std::strcmp(role, "tail") == 0) && cut >= 2 && cut < static_cast<uint32_t>(layers), "Invalid SHM layer range");
    return head ? LayerSpan{0, static_cast<int>(cut)} : LayerSpan{static_cast<int>(cut), layers};
}

class VisionPrompt {
    static constexpr int32_t image_pad = 248056;
    std::vector<int32_t> image_rows_;
    std::vector<float> embeddings_;
    size_t width_ = 0;

public:
    void load(const char* grid_path, const char* embeddings_path, size_t width, std::vector<int32_t>& rope) {
        std::ifstream grids(grid_path, std::ios::binary);
        load(grids, embeddings_path, width, rope);
    }

    void load(std::istream& grids, const char* embeddings_path, size_t width, std::vector<int32_t>& rope) {
        embeddings_.clear();
        uint32_t header[3]{};
        require(grids.read(reinterpret_cast<char*>(header), sizeof header) && header[0] == 0x314c5056 &&
                header[1] > 0 && header[1] < rope.size() / 3 && header[2] > 0 && header[2] <= 64,
                "Invalid tunnel vision grid header");
        width_ = width;
        image_rows_.assign(header[1], -1);
        std::ifstream embeddings;
        if (embeddings_path) {
            embeddings.open(embeddings_path, std::ios::binary);
            require(embeddings.good(), "Cannot open the tunnel vision embeddings");
        }
        size_t cell = 0, row = 0;
        int32_t position = 0;
        for (uint32_t i = 0; i < header[2]; ++i) {
            uint32_t grid[3]{};
            require(static_cast<bool>(grids.read(reinterpret_cast<char*>(grid), sizeof grid)), "Truncated tunnel vision grid");
            const uint64_t rows = static_cast<uint64_t>(grid[1]) * grid[2];
            require(grid[0] >= cell && rows > 0 && rows <= 16384 && grid[0] + rows < header[1],
                    "Invalid tunnel vision grid range");
            for (; cell < grid[0]; ++cell, ++position)
                rope[cell * 3] = rope[cell * 3 + 1] = rope[cell * 3 + 2] = position;
            if (embeddings_path) {
                uint32_t image[5]{};
                require(embeddings.read(reinterpret_cast<char*>(image), sizeof image) && image[0] == 0x31455653 &&
                        image[1] == rows && image[2] == grid[1] && image[3] == grid[2] && image[4] == width,
                        "Vision embeddings do not match the tunnel grid");
                embeddings_.resize((row + rows) * width);
                require(static_cast<bool>(embeddings.read(reinterpret_cast<char*>(embeddings_.data() + row * width),
                                                          rows * width * sizeof(float))), "Truncated tunnel vision embeddings");
            }
            for (size_t j = 0; j < rows; ++j, ++cell, ++row) {
                image_rows_[cell] = static_cast<int32_t>(row);
                rope[cell * 3] = position;
                rope[cell * 3 + 1] = position + static_cast<int32_t>(j / grid[1]);
                rope[cell * 3 + 2] = position + static_cast<int32_t>(j % grid[1]);
            }
            position += static_cast<int32_t>(std::max(grid[1], grid[2]));
        }
        require(grids.peek() == EOF && (!embeddings_path || embeddings.peek() == EOF), "Unexpected data after tunnel vision records");
        for (; cell < rope.size() / 3; ++cell, ++position)
            rope[cell * 3] = rope[cell * 3 + 1] = rope[cell * 3 + 2] = position;
    }

    const float* embedding(uint32_t position, int32_t token) const {
        const int32_t row = position < image_rows_.size() ? image_rows_[position] : -1;
        require((row >= 0) == (token == image_pad), "Image token does not match the tunnel vision grid");
        return row >= 0 && !embeddings_.empty() ? embeddings_.data() + static_cast<size_t>(row) * width_ : nullptr;
    }
};

class Worker {
    static bool is_head(const std::string& role) {
        require(role == "head" || role == "tail", "Invalid SHM worker role");
        return role == "head";
    }
    const bool head_;
    const uint32_t cut_, layers_, bytes_, context_, vocab_;
    const uint32_t width_;
    Channel tx_, rx_;
    std::vector<uint8_t> seen_;
    bool outside_ = false;
    float *host_ = nullptr, *device_ = nullptr;
    uint32_t steps_ = 0;

    void verify_layers() const {
        require(!outside_ && std::count(seen_.begin(), seen_.end(), uint8_t{1}) == end() - begin(), "Expert callbacks did not cover exactly this worker's layers");
    }
    struct StopPolicy {
        uint32_t budget = 0;
        int32_t close_think = -1;
        std::vector<int32_t> eos;
    };
    std::vector<int32_t> read_ids(const std::string& ids) const {
        std::vector<int32_t> tokens;
        for (size_t start = 0;;) {
            const size_t comma = ids.find(',', start);
            const auto token = number(ids.substr(start, comma - start));
            require(token < vocab_ && tokens.size() < context_, "Invalid token or list length");
            tokens.push_back(static_cast<int32_t>(token));
            if (comma == std::string::npos) return tokens;
            start = comma + 1;
        }
    }
    std::vector<int32_t> read_prompt(uint32_t& generate, StopPolicy* stop = nullptr, const std::string* command = nullptr) const {
        std::string line, verb, count, sampling, ids;
        if (command) line = *command;
        else require(static_cast<bool>(std::getline(std::cin, line)), "Missing SHM generation request");
        std::istringstream input(line);
        require((input >> verb >> count >> sampling >> ids) && verb == "GEN" && sampling == "temperature=0",
                "Expected GEN <length> temperature=0 [hold=N:ID] [eos=ID,...] <id,id,...>");
        generate = number(count);
        if (stop && ids.compare(0, 5, "hold=") == 0) {
            const auto colon = ids.find(':', 5);
            require(colon != std::string::npos, "Expected hold=N:ID");
            stop->budget = number(ids.substr(5, colon - 5));
            const auto token = number(ids.substr(colon + 1));
            require(stop->budget > 0 && stop->budget < generate && token < vocab_, "Invalid thinking budget or closing token");
            stop->close_think = static_cast<int32_t>(token);
            require(static_cast<bool>(input >> ids), "Missing prompt after hold");
        }
        if (stop && ids.compare(0, 4, "eos=") == 0) {
            stop->eos = read_ids(ids.substr(4));
            require(static_cast<bool>(input >> ids), "Missing prompt after eos");
        }
        std::string extra;
        require(!(input >> extra), "Unexpected fields after the prompt");
        auto prompt = read_ids(ids);
        require(generate > 0 && generate <= context_ - prompt.size() + 1, "Request exceeds the worker context");
        return prompt;
    }
    void finish_head() {
        verify_layers();
        const auto finish = frame(Kind::finish, cut_, steps_, -1, 0);
        tx_.send(finish, nullptr);
        check_reply(finish, rx_.receive(nullptr, 0));
    }
    void finish_tail() {
        require(steps_ > 0, "Empty worker session");
        verify_layers();
        tx_.send(frame(Kind::finished, cut_, steps_, -1, 0), nullptr);
    }
    bool valid_id(int32_t id) const { return id >= 0 && static_cast<uint32_t>(id) < vocab_; }
    template<class Step> void lead(Step& step, const std::string* command = nullptr) {
        uint32_t generate = 0;
        StopPolicy stop;
        const auto prompt = read_prompt(generate, &stop, command);
        int32_t picked = -1;
        uint32_t generated = 0, thought = 0;
        bool thinking = stop.budget != 0, forced = false, eos = false;
        const auto positions = prompt.size() + generate - 1;
        for (; steps_ < positions; ++steps_) {
            const int32_t token = steps_ < prompt.size() ? prompt[steps_] : picked;
            step(token, steps_);
            const auto request = frame(Kind::activation, cut_, steps_, token, bytes_);
            tx_.send(request, host_);
            check_reply(request, rx_.receive(&picked, sizeof(picked)));
            require(picked >= 0 && static_cast<uint32_t>(picked) < vocab_, "Tail returned an invalid token ID");
            if (steps_ + 1 < prompt.size()) continue;
            if (thinking && thought == stop.budget && picked != stop.close_think) {
                picked = stop.close_think;
                forced = true;
            }
            eos = std::find(stop.eos.begin(), stop.eos.end(), picked) != stop.eos.end();
            if (thinking) {
                thinking = picked != stop.close_think && !eos;
                if (thinking) ++thought;
            }
            ++generated;
            std::printf("T %d\n", picked);
            std::fflush(stdout);
            if (eos) { ++steps_; break; }
        }
        if (stop.budget || !stop.eos.empty())
            std::printf("SHM_GENERATION %u %u %u %s\n", generated, thought, unsigned(forced), eos ? "eos" : "length");
        finish_head();
    }
    template<class Step> void follow(Step& step) {
        for (;;) {
            const auto request = rx_.receive(host_, bytes_, steps_ == 0 ? startup_timeout : frame_timeout);
            require(request.cut == cut_ && request.position == steps_, "Received a different layer boundary or a noncontiguous position");
            if (request.kind == Kind::finish) {
                finish_tail();
                break;
            }
            require(request.kind == Kind::activation && request.bytes == bytes_ && steps_ < context_ && static_cast<uint32_t>(request.input) < vocab_, "Wrong activation size, token or context");
            const int32_t picked = step(request.input, steps_);
            require(picked >= 0 && static_cast<uint32_t>(picked) < vocab_, "Invalid argmax in the tail stage");
            tx_.send(frame(Kind::token, cut_, steps_, request.input, sizeof(picked)), &picked);
            ++steps_;
        }
    }
    static uint32_t payload_bytes(size_t prefix, uint32_t rows, size_t row_bytes) {
        const size_t size = prefix + rows * row_bytes;
        require(size <= capacity, "Speculative window exceeds bridge capacity");
        return static_cast<uint32_t>(size);
    }
    void check_verdict(const Window& window, uint32_t rows, const Verdict& verdict) const {
        const uint32_t draft_room = window.remaining > verdict.keep ? window.remaining - verdict.keep - 1 : 0;
        require(verdict.keep > 0 && verdict.keep <= rows && verdict.proposals < width_ &&
                verdict.proposals <= draft_room,
                "Invalid DFlash2 verdict size");
        for (uint32_t i = 0; i < verdict.keep; ++i)
            require(valid_id(verdict.picks[i]) && (i + 1 == verdict.keep || verdict.picks[i] == window.tokens[i + 1]),
                    "Invalid target token in DFlash2 verdict");
        if (verdict.keep < rows) require(verdict.picks[verdict.keep - 1] != window.tokens[verdict.keep], "DFlash2 verdict discarded a matching token");
        for (uint32_t i = 0; i < verdict.proposals; ++i) require(valid_id(verdict.drafts[i]), "Invalid DFlash2 proposal");
    }
    struct SpecStats {
        uint32_t windows = 0, proposed = 0, accepted = 0;
        uint64_t bytes = 0, feedback = 0;
        void add(uint32_t rows, uint32_t keep, uint32_t sent, uint32_t returned) {
            ++windows;
            proposed += rows - 1;
            accepted += keep - 1;
            bytes += sent;
            feedback += returned;
        }
    };
    template<class Source, class Verify, class Commit, class Draft, class Feedback>
    void speculative(const Source& source, size_t feedback_bytes, Verify verify, Commit commit, Draft draft, Feedback feedback,
                     std::vector<uint64_t>& read_bytes, SpecStats& stats) {
        std::vector<uint8_t> payload(payload_bytes(sizeof(Window), width_, bytes_));
        std::vector<uint8_t> reply(payload_bytes(sizeof(Verdict), width_, feedback_bytes));
        uint32_t remaining = 0;
        const auto prompt = head_ ? read_prompt(remaining) : std::vector<int32_t>{};
        Verdict previous{};
        for (;;) {
            Header request{};
            Window window{};
            if (head_) {
                if (steps_ >= prompt.size() && remaining == 0) { finish_head(); break; }
                uint32_t rows = 1;
                if (steps_ < prompt.size()) {
                    window.tokens[0] = prompt[steps_];
                    if (steps_ + 1 == prompt.size()) window.remaining = remaining;
                    else window.next_prompt = prompt[steps_ + 1];
                } else {
                    window.remaining = remaining;
                    rows = std::min({1 + previous.proposals, remaining, width_});
                    window.tokens[0] = previous.picks[previous.keep - 1];
                    std::copy_n(previous.drafts, rows - 1, window.tokens + 1);
                }
                request = frame(Kind::window, cut_, steps_, static_cast<int32_t>(rows), payload_bytes(sizeof(Window), rows, bytes_));
            } else {
                request = rx_.receive(payload.data(), payload.size(), steps_ == 0 ? startup_timeout : frame_timeout);
                require(request.cut == cut_ && request.position == steps_, "Noncontiguous DFlash2 position or wrong layer boundary");
                if (request.kind == Kind::finish) { finish_tail(); break; }
                require(request.kind == Kind::window, "Expected a DFlash2 window");
                std::memcpy(&window, payload.data(), sizeof(window));
            }
            const auto rows = static_cast<uint32_t>(request.input);
            require(rows <= width_ && rows <= context_ - steps_ && request.bytes == payload_bytes(sizeof(Window), rows, bytes_) &&
                    (window.remaining == 0 ? rows == 1 && valid_id(window.next_prompt) :
                     rows <= window.remaining && window.remaining <= context_ - steps_),
                    "Invalid speculative window bounds");
            for (uint32_t i = 0; i < rows; ++i) require(valid_id(window.tokens[i]), "Invalid token in a DFlash2 window");
            auto* activation = payload.data() + sizeof(Window);
            auto* returned_state = reply.data() + sizeof(Verdict);
            if (!head_) std::memcpy(host_, activation, rows * bytes_);
            Verdict verdict{};
            const auto before = source.file_read_bytes();
            verify(window.tokens, rows, steps_, verdict.picks);
            uint32_t returned_bytes = 0;
            if (head_) {
                std::memcpy(payload.data(), &window, sizeof(window));
                std::memcpy(activation, host_, rows * bytes_);
                tx_.send(request, payload.data());
                const auto response = rx_.receive(reply.data(), reply.size());
                check_reply(request, response);
                std::memcpy(&verdict, reply.data(), sizeof(verdict));
                check_verdict(window, rows, verdict);
                returned_bytes = payload_bytes(sizeof(Verdict), verdict.keep, feedback_bytes);
                require(verdict.proposals == 0 && response.bytes == returned_bytes, "Wrong verifier feedback payload");
                commit(verdict.keep);
                draft(window, rows, steps_, returned_state, verdict);
                check_verdict(window, rows, verdict);
                if (window.remaining != 0) {
                    for (uint32_t i = 0; i < verdict.keep; ++i) std::printf("T %d\n", verdict.picks[i]);
                    std::fflush(stdout);
                    remaining -= verdict.keep;
                }
                previous = verdict;
            } else {
                verdict.keep = 1;
                while (verdict.keep < rows && verdict.picks[verdict.keep - 1] == window.tokens[verdict.keep]) ++verdict.keep;
                commit(verdict.keep);
                check_verdict(window, rows, verdict);
                feedback(returned_state, verdict.keep);
                std::memcpy(reply.data(), &verdict, sizeof(verdict));
                returned_bytes = payload_bytes(sizeof(Verdict), verdict.keep, feedback_bytes);
                tx_.send(frame(Kind::verdict, cut_, steps_, request.input, returned_bytes), reply.data());
            }
            read_bytes.push_back(source.file_read_bytes() - before);
            read_bytes.insert(read_bytes.end(), verdict.keep - 1, 0);
            stats.add(rows, verdict.keep, request.bytes, returned_bytes);
            steps_ += verdict.keep;
        }
    }
public:
    Worker(const char* role, uint32_t layers, size_t bytes, uint32_t context, uint32_t vocab, uint32_t width = 1)
        : head_(is_head(role)), cut_(number(setting("STRATA_TUNNEL_CUT"))), layers_(layers), bytes_(static_cast<uint32_t>(bytes)), context_(context), vocab_(vocab),
          width_(width),
          tx_(prefix(setting("STRATA_TUNNEL_RUN")) + (head_ ? "-1_TX" : "-2_TX"), false),
          rx_(prefix(setting("STRATA_TUNNEL_RUN")) + (head_ ? "-1_RX" : "-2_RX"), false), seen_(layers, 0) {
        require(cut_ >= 2 && cut_ < layers && width > 0 && width <= max_window && bytes > 0 && width * bytes <= capacity,
                "Unsupported layer boundary or activation size");
        const auto alloc = cudaHostAlloc(reinterpret_cast<void**>(&host_), width * bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        require(alloc == cudaSuccess, std::string("CUDA pinned SHM staging: ") + cudaGetErrorString(alloc));
        const auto map = cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_), host_, 0);
        if (map != cudaSuccess) { cudaFreeHost(host_); throw std::runtime_error(cudaGetErrorString(map)); }
    }
    ~Worker() { if (host_) cudaFreeHost(host_); }
    uint32_t begin() const { return head_ ? 0 : cut_; }
    uint32_t end() const { return head_ ? cut_ : layers_; }
    float* incoming() const { return head_ ? nullptr : device_; }
    float* outgoing() const { return head_ ? device_ : nullptr; }
    void observe(int64_t layer) {
        if (layer < begin() || layer >= end()) outside_ = true;
        else seen_[static_cast<size_t>(layer)] = 1;
    }
    template<class Cache, class Source> void announce(const Cache& cache, const Source& source, int64_t experts) {
        const char* role = head_ ? "head" : "tail";
        uint32_t gpu[2]{}, ram[2]{};
        for (uint32_t layer = 0; layer < layers_; ++layer) {
            const bool foreign = layer < begin() || layer >= end();
            for (int64_t expert = 0; expert < experts; ++expert) {
                gpu[foreign] += cache.slot_of(layer, expert) >= 0;
                ram[foreign] += source.has_resident(layer, expert);
            }
        }
        std::printf("SHM_CACHE %u %u %u %u %llu\n", gpu[0], gpu[1], ram[0], ram[1], static_cast<unsigned long long>(source.resident_bytes()));
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
            std::printf("SHM_VRAM %zu %zu\n", free_bytes, total_bytes);
        std::printf("SHM_READY %s %lu %u %u %u\n", role, GetCurrentProcessId(), begin(), end(), bytes_); std::fflush(stdout);
    }
    void report(const std::vector<uint64_t>& read_bytes) const {
        const char* role = head_ ? "head" : "tail";
        std::printf("SHM_FILE_BYTES");
        for (const uint64_t bytes : read_bytes) std::printf(" %llu", static_cast<unsigned long long>(bytes));
        std::printf("\n");
        std::printf("SHM_DONE %s %lu %u %u %u %u %llu\n", role, GetCurrentProcessId(), begin(), end(),
                    static_cast<unsigned>(std::count(seen_.begin(), seen_.end(), uint8_t{1})), steps_, static_cast<unsigned long long>(steps_) * bytes_);
        std::fflush(stdout);
    }
    template<class Cache, class Source, class Session> int run_session(const Cache& cache, const Source& source, int64_t experts, Session session) {
        announce(cache, source, experts);
        std::vector<uint64_t> read_bytes;
        read_bytes.reserve(context_);
        session(read_bytes);
        report(read_bytes);
        return 0;
    }
    template<class Cache, class Source, class Prepare, class Step>
    int run_resident(const Cache& cache, const Source& source, int64_t experts, Prepare prepare, Step step) {
        announce(cache, source, experts);
        std::vector<uint64_t> read_bytes;
        read_bytes.reserve(context_);
        const auto measured = [&](int32_t input, uint32_t position) {
            const uint64_t before = source.file_read_bytes();
            const int32_t picked = step(input, position);
            read_bytes.push_back(source.file_read_bytes() - before);
            return picked;
        };
        constexpr size_t max_grid = 12 + 64 * 12;
        for (;;) {
            steps_ = 0;
            outside_ = false;
            std::fill(seen_.begin(), seen_.end(), 0);
            read_bytes.clear();
            if (head_) {
                std::string command;
                if (!std::getline(std::cin, command) || command == "QUIT") {
                    const auto stop = frame(Kind::shutdown, cut_, 0, -1, 0);
                    tx_.send(stop, nullptr);
                    check_reply(stop, rx_.receive(nullptr, 0));
                    return 0;
                }
                const auto first = command.find('\t');
                const auto second = first == std::string::npos ? first : command.find('\t', first + 1);
                require(second != std::string::npos, "Expected a grid, embeddings and GEN command");
                const auto grid_file = command.substr(0, first);
                const auto embeddings = command.substr(first + 1, second - first - 1);
                const auto generation = command.substr(second + 1);
                require(grid_file.empty() == embeddings.empty(), "Vision needs both a grid and embeddings");
                std::string grid;
                if (!grid_file.empty()) {
                    std::ifstream file(grid_file, std::ios::binary);
                    char raw[max_grid + 1]{};
                    file.read(raw, sizeof raw);
                    const auto size = file.gcount();
                    require(size > 0 && size <= max_grid && file.eof(), "Invalid resident vision grid file");
                    grid.assign(raw, static_cast<size_t>(size));
                }
                prepare(grid, embeddings.empty() ? nullptr : embeddings.c_str());
                const auto begin = frame(Kind::begin, cut_, 0, -1, static_cast<uint32_t>(grid.size()));
                tx_.send(begin, grid.data());
                check_reply(begin, rx_.receive(nullptr, 0));
                std::puts("SHM_REQUEST"); std::fflush(stdout);
                lead(measured, &generation);
            } else {
                char raw[max_grid]{};
                const auto begin = rx_.receive(raw, sizeof raw, INFINITE);
                require(begin.cut == cut_ && (begin.kind == Kind::begin || begin.kind == Kind::shutdown),
                        "Wrong resident request boundary");
                if (begin.kind == Kind::shutdown) {
                    tx_.send(frame(Kind::stopped, cut_, 0, -1, 0), nullptr);
                    return 0;
                }
                prepare(std::string(raw, begin.bytes), nullptr);
                std::puts("SHM_REQUEST"); std::fflush(stdout);
                tx_.send(frame(Kind::begun, cut_, 0, -1, 0), nullptr);
                follow(measured);
            }
            report(read_bytes);
        }
    }
    template<class Cache, class Source, class Step> int run(const Cache& cache, const Source& source, int64_t experts, Step step) {
        return run_session(cache, source, experts, [&](auto& read_bytes) {
            auto measured = [&](int32_t input, uint32_t position) {
                const uint64_t before = source.file_read_bytes();
                const int32_t picked = step(input, position);
                read_bytes.push_back(source.file_read_bytes() - before);
                return picked;
            };
            if (head_) lead(measured); else follow(measured);
        });
    }
    template<class Cache, class Source, class Verify, class Commit, class Draft, class Feedback>
    int run_spec(const Cache& cache, const Source& source, int64_t experts, size_t feedback_bytes, Verify verify,
                 Commit commit, Draft draft, Feedback feedback) {
        return run_session(cache, source, experts, [&](auto& read_bytes) {
            SpecStats stats;
            speculative(source, feedback_bytes, verify, commit, draft, feedback, read_bytes, stats);
            std::printf("SHM_SPEC %u %u %u %llu %llu\n", stats.windows, stats.proposed, stats.accepted,
                        static_cast<unsigned long long>(stats.bytes), static_cast<unsigned long long>(stats.feedback));
        });
    }
};
}
