#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#pragma comment(lib, "Ws2_32.lib")

namespace strata::core::lan_e2e {
constexpr int width = 2560;
constexpr int layers = 48;
constexpr int experts = 512;

class Client {
public:
    Client() : enabled_(std::getenv("STRATA_E2E_LAN_KEYS") != nullptr) {
        if (!enabled_) return;
        std::ifstream f(std::getenv("STRATA_E2E_LAN_KEYS"));
        int l, e;
        while (f >> l) {
            if (!(f >> e)) return;
            if (l < 0 || l >= layers || e < 0 || e >= experts || mask_[l * experts + e]) return;
            mask_[l * experts + e] = true;
            pairs_.emplace_back(l, e);
        }
        valid_ = f.eof() && !pairs_.empty();
    }

    ~Client() {
        if (sock_ != INVALID_SOCKET) closesocket(sock_);
        if (started_) WSACleanup();
        if (enabled_)
            std::fprintf(stderr, "e2e LAN totals: %lld expert rows, %lld batches, manifest %d slots\n", rows_, batches_, static_cast<int>(pairs_.size()));
    }

    bool enabled() const { return enabled_; }
    bool valid() const { return valid_; }
    const std::vector<std::pair<int32_t, int32_t>>& pairs() const { return pairs_; }
    bool holds(int l, int e) const { return l >= 0 && l < layers && e >= 0 && e < experts && mask_[l * experts + e]; }

    bool compute(int layer, const float* x, const int32_t* ids, const int* indexes, int n, float* results) {
        if (n < 1 || n > 4 || !connect_once()) return false;
        std::array<int32_t, 6> header{layer, n, 0, 0, 0, 0};
        for (int i = 0; i < n; ++i) header[2 + i] = ids[indexes[i]];
        std::array<char, sizeof(header) + width * sizeof(float)> request;
        std::memcpy(request.data(), header.data(), sizeof(header));
        std::memcpy(request.data() + sizeof(header), x, width * sizeof(float));
        std::array<int32_t, 6> returned{};
        if (!send_all(request.data(), int(request.size())) || !recv_all(returned.data(), int(sizeof(returned))) || returned != header)
            return false;
        for (int i = 0; i < n; ++i) {
            float* row = results + size_t(indexes[i]) * width;
            if (!recv_all(row, width * sizeof(float))) return false;
            for (int j = 0; j < width; ++j) if (!std::isfinite(row[j])) return false;
        }
        rows_ += n;
        ++batches_;
        return true;
    }

private:
    static int hex(char ch) {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
        return -1;
    }

    bool connect_once() {
        if (connected_) return true;
        if (started_ || !valid_) return false;
        const char* port_text = std::getenv("STRATA_E2E_LAN_PORT");
        const char* token_text = std::getenv("STRATA_E2E_LAN_TOKEN");
        if (!port_text || !token_text || std::strlen(token_text) != 64) return false;
        char* end = nullptr;
        const long port = std::strtol(port_text, &end, 10);
        if (!end || *end != '\0' || port < 1024 || port > 65535) return false;
        std::array<char, 32> token{};
        for (size_t i = 0; i < token.size(); ++i) {
            const int a = hex(token_text[2 * i]), b = hex(token_text[2 * i + 1]);
            if (a < 0 || b < 0) return false;
            token[i] = char((a << 4) | b);
        }
        WSADATA w{};
        if (WSAStartup(MAKEWORD(2, 2), &w) != 0) return false;
        started_ = true;
        sock_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sock_ == INVALID_SOCKET) return false;
        DWORD timeout = 4500;
        int one = 1;
        setsockopt(sock_, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<char*>(&timeout), sizeof(timeout));
        setsockopt(sock_, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<char*>(&timeout), sizeof(timeout));
        setsockopt(sock_, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<char*>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        const char* ip = std::getenv("STRATA_E2E_LAN_IP");
        if (InetPtonA(AF_INET, ip ? ip : "127.0.0.1", &addr.sin_addr) != 1) return false;
        addr.sin_port = htons(static_cast<unsigned short>(port));
        char reply[4];
        connected_ = connect(sock_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0 &&
                     send_all(token.data(), int(token.size())) && recv_all(reply, 4) && std::memcmp(reply, "VEX1", 4) == 0;
        return connected_;
    }

    bool send_all(const void* ptr, int len) {
        const char* at = static_cast<const char*>(ptr);
        while (len > 0) {
            const int sent = send(sock_, at, len, 0);
            if (sent <= 0) return false;
            at += sent;
            len -= sent;
        }
        return true;
    }

    bool recv_all(void* ptr, int len) {
        char* at = static_cast<char*>(ptr);
        while (len > 0) {
            const int got = recv(sock_, at, len, 0);
            if (got <= 0) return false;
            at += got;
            len -= got;
        }
        return true;
    }

    bool enabled_ = false, valid_ = false, started_ = false, connected_ = false;
    SOCKET sock_ = INVALID_SOCKET;
    std::array<bool, layers * experts> mask_{};
    std::vector<std::pair<int32_t, int32_t>> pairs_;
    long long rows_ = 0, batches_ = 0;
};
inline Client& client() {
    static Client instance;
    return instance;
}

}  // namespace strata::core::lan_e2e
#endif
