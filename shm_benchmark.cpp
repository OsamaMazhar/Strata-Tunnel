#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t warmup = 256, rounds = 10000, capacity = 128 * 1024;
constexpr uint32_t qwen_row = (4 * 2560 + 2560 + 4) * sizeof(float);
constexpr std::array<uint32_t, 3> sizes{8192, qwen_row, 2 * qwen_row};
constexpr size_t total_frames = sizes.size() * (warmup + rounds);

struct alignas(64) Channel {
    volatile LONG ready;
    uint32_t layer, sequence, length;
    alignas(64) uint8_t payload[capacity];
};
static_assert(offsetof(Channel, payload) == 64 && 2 * qwen_row <= capacity);

class Mapping {
    HANDLE handle_;
    Channel* view_;
public:
    explicit Mapping(const std::string& name) {
        handle_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(Channel), name.c_str());
        if (!handle_) throw std::runtime_error("CreateFileMapping: " + name);
        view_ = static_cast<Channel*>(MapViewOfFile(handle_, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Channel)));
        if (!view_) {
            CloseHandle(handle_);
            throw std::runtime_error("MapViewOfFile: " + name);
        }
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { UnmapViewOfFile(view_); CloseHandle(handle_); }
    Channel& channel() const { return *view_; }
};

void await(Channel& channel, LONG value) {
    const auto start = GetTickCount64();
    uint32_t spins = 0;
    while (ReadAcquire(&channel.ready) != value) {
        YieldProcessor();
        if ((++spins & 4095) == 0 && GetTickCount64() - start >= 15000)
            throw std::runtime_error("Timed out waiting for the peer");
    }
}

void publish(Channel& out, uint32_t layer, uint32_t sequence, const void* data, uint32_t length) {
    if (length > capacity) throw std::runtime_error("Oversized SHM frame");
    await(out, 0);
    out.layer = layer;
    out.sequence = sequence;
    out.length = length;
    std::memcpy(out.payload, data, length);
    InterlockedExchange(&out.ready, 1);
}

void relay(Channel& in, Channel& out) {
    for (size_t frame = 0; frame < total_frames; ++frame) {
        await(in, 1);
        publish(out, in.layer, in.sequence, in.payload, in.length);
        InterlockedExchange(&in.ready, 0);
    }
}

int64_t counter() {
    LARGE_INTEGER ticks;
    QueryPerformanceCounter(&ticks);
    return ticks.QuadPart;
}

void measure(Channel& tx, Channel& rx) {
    LARGE_INTEGER frequency;
    if (!QueryPerformanceFrequency(&frequency)) throw std::runtime_error("QPC unavailable");
    const double tick_us = 1e6 / static_cast<double>(frequency.QuadPart);
    std::mt19937_64 random(42);
    uint32_t sequence = 0;
    for (const auto bytes : sizes) {
        std::vector<uint64_t> sent((bytes + 7) / 8);
        std::vector<uint8_t> echoed(bytes);
        std::vector<double> samples;
        samples.reserve(rounds);
        for (uint32_t index = 0; index < warmup + rounds; ++index, ++sequence) {
            for (auto& word : sent) word = random();
            const auto start = counter();
            publish(tx, 23, sequence, sent.data(), bytes);
            await(rx, 1);
            if (rx.length != bytes || rx.layer != 23 || rx.sequence != sequence)
                throw std::runtime_error("Echo metadata mismatch at frame " + std::to_string(sequence));
            std::memcpy(echoed.data(), rx.payload, bytes);
            InterlockedExchange(&rx.ready, 0);
            const auto elapsed = counter() - start;
            if (std::memcmp(sent.data(), echoed.data(), bytes) != 0)
                throw std::runtime_error("Payload mismatch at frame " + std::to_string(sequence));
            if (index >= warmup) samples.push_back(elapsed * tick_us);
        }
        std::sort(samples.begin(), samples.end());
        std::cout << std::fixed << std::setprecision(3) << "{\"bytes\":" << bytes
                  << ",\"rounds\":" << rounds << ",\"warmup\":" << warmup << ",\"mean_us\":"
                  << std::accumulate(samples.begin(), samples.end(), 0.0) / rounds
                  << ",\"p50_us\":" << samples[rounds / 2 - 1] << ",\"p99_us\":" << samples[rounds * 99 / 100 - 1] << "}\n";
    }
}
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: strata-shm-bench head|tail|local RUN_ID");
    const std::string role = argv[1], prefix = std::string("Local\\StrataBench-") + argv[2];
    if (role == "head") {
        Mapping tx(prefix + "-1_TX"), rx(prefix + "-1_RX");
        measure(tx.channel(), rx.channel());
    } else if (role == "tail") {
        Mapping rx(prefix + "-2_RX"), tx(prefix + "-2_TX");
        relay(rx.channel(), tx.channel());
    } else if (role == "local") {
        Mapping first_tx(prefix + "-1_TX"), first_rx(prefix + "-1_RX");
        Mapping last_tx(prefix + "-2_TX"), last_rx(prefix + "-2_RX");
        auto forward = std::async(std::launch::async, relay, std::ref(first_tx.channel()), std::ref(last_rx.channel()));
        relay(last_tx.channel(), first_rx.channel());
        forward.get();
    } else throw std::runtime_error("Unknown benchmark role: " + role);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}