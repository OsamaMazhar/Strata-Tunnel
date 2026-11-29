#include "shm_channel.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace strata_tunnel;

namespace {
constexpr uint32_t cut = 24, row_bytes = 51216;
constexpr uint32_t warmup = 16;

int32_t payload_token(const uint8_t* data, size_t size) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < size; ++i) hash = (hash ^ data[i]) * 16777619u;
    return static_cast<int32_t>(hash & 0x7fffffffu);
}

void head(const std::string& base, uint32_t rounds) {
    Channel tx(base + "-1_TX", false), rx(base + "-1_RX", false);
    std::vector<uint8_t> payload(row_bytes);
    std::vector<double> samples;
    samples.reserve(rounds);
    std::mt19937 random(42);
    for (uint32_t pos = 0; pos < rounds + warmup; ++pos) {
        for (auto& byte : payload) byte = static_cast<uint8_t>(random());
        const auto expected = payload_token(payload.data(), payload.size());
        const auto frame_header = frame(Kind::activation, cut, pos, static_cast<int32_t>(pos), row_bytes);
        const auto start = std::chrono::steady_clock::now();
        int32_t token = -1;
        tx.send(frame_header, payload.data());
        const auto reply = rx.receive(&token, sizeof(token));
        const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        check_reply(frame_header, reply);
        require(token == expected, "Activation checksum mismatch at position " + std::to_string(pos));
        if (pos >= warmup) samples.push_back(elapsed);
    }
    const auto finish = frame(Kind::finish, cut, rounds + warmup, -1, 0);
    tx.send(finish, nullptr);
    check_reply(finish, rx.receive(nullptr, 0));

    std::sort(samples.begin(), samples.end());
    const auto percentile = [&](size_t p) { return samples[(samples.size() * p + 99) / 100 - 1]; };
    std::printf("PROBE %u %u %.3f %.3f %.3f %.3f\n", rounds, row_bytes,
                std::accumulate(samples.begin(), samples.end(), 0.0) / rounds,
                percentile(50), percentile(95), percentile(99));
}

void tail(const std::string& base) {
    Channel tx(base + "-2_TX", false), rx(base + "-2_RX", false);
    std::vector<uint8_t> payload(row_bytes);
    for (uint32_t pos = 0;; ++pos) {
        const auto request = rx.receive(payload.data(), payload.size(), pos == 0 ? startup_timeout : frame_timeout);
        require(request.cut == cut && request.position == pos, "Unexpected probe position or cut");
        if (request.kind == Kind::finish) {
            require(pos > warmup, "Probe finished before measurement");
            tx.send(frame(Kind::finished, cut, pos, -1, 0), nullptr);
            std::printf("PROBE_TAIL %u\n", pos);
            return;
        }
        require(request.kind == Kind::activation && request.bytes == row_bytes &&
                request.input == static_cast<int32_t>(pos), "Unexpected probe activation");
        const int32_t token = payload_token(payload.data(), payload.size());
        tx.send(frame(Kind::token, cut, pos, request.input, sizeof(token)), &token);
    }
}
}

int main(int argc, char** argv) try {
    if (argc == 3 && std::string(argv[1]) == "tail") {
        tail(prefix(argv[2]));
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "head") {
        uint32_t rounds = 0;
        const auto end = argv[3] + std::strlen(argv[3]);
        const auto parsed = std::from_chars(argv[3], end, rounds);
        require(parsed.ec == std::errc{} && parsed.ptr == end && rounds > 0 && rounds <= 100000, "Expected 1-100000 probe rounds");
        head(prefix(argv[2]), rounds);
        return 0;
    }
    throw std::runtime_error("Usage: strata_bridge_probe tail RUN_ID | head RUN_ID ROUNDS");
} catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); return 1; }
