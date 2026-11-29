#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include "shm_channel.hpp"

namespace strata_tunnel {

inline void socket_check(bool ok, const char* operation) {
    if (!ok) throw std::runtime_error(std::string(operation) + " (Winsock " + std::to_string(WSAGetLastError()) + ")");
}

class Winsock {
public:
    Winsock() {
        WSADATA data{};
        const int error = WSAStartup(MAKEWORD(2, 2), &data);
        require(error == 0, "WSAStartup failed (" + std::to_string(error) + ")");
    }
    Winsock(const Winsock&) = delete;
    Winsock& operator=(const Winsock&) = delete;
    ~Winsock() { WSACleanup(); }
};

class TcpSocket {
    SOCKET socket_;

    void option(int level, int name, DWORD value) const {
        socket_check(setsockopt(socket_, level, name, reinterpret_cast<const char*>(&value), sizeof(value)) == 0, "setsockopt");
    }

public:
    explicit TcpSocket(SOCKET socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)) : socket_(socket) {
        socket_check(socket_ != INVALID_SOCKET, "socket");
    }
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;
    ~TcpSocket() { closesocket(socket_); }

    static sockaddr_in endpoint(const char* ip, uint16_t port) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        require(InetPtonA(AF_INET, ip, &address.sin_addr) == 1 && address.sin_addr.s_addr != INADDR_ANY,
                "TCP bridge needs a specific IPv4 address");
        address.sin_port = htons(port);
        return address;
    }

    uint16_t listen(const char* ip, uint16_t port) const {
        auto address = endpoint(ip, port);
        option(SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
        socket_check(bind(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0, "bind");
        socket_check(::listen(socket_, 1) == 0, "listen");
        int length = sizeof(address);
        socket_check(getsockname(socket_, reinterpret_cast<sockaddr*>(&address), &length) == 0, "getsockname");
        return ntohs(address.sin_port);
    }

    TcpSocket accept() const {
        fd_set ready;
        FD_ZERO(&ready);
        FD_SET(socket_, &ready);
        timeval timeout{static_cast<long>(startup_timeout / 1000), 0};
        const int result = select(0, &ready, nullptr, nullptr, &timeout);
        socket_check(result != SOCKET_ERROR, "select listener");
        require(result != 0, "Timed out waiting for TCP head");
        return TcpSocket(::accept(socket_, nullptr, nullptr));
    }

    void connect(const char* ip, uint16_t port) const {
        auto address = endpoint(ip, port);
        socket_check(::connect(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0, "connect");
    }

    void configure() const {
        option(IPPROTO_TCP, TCP_NODELAY, 1);
        option(SOL_SOCKET, SO_SNDTIMEO, frame_timeout);
        receive_timeout(frame_timeout);
    }

    void receive_timeout(DWORD milliseconds) const { option(SOL_SOCKET, SO_RCVTIMEO, milliseconds); }

    void send_bytes(const void* data, size_t left) const {
        const auto* next = static_cast<const char*>(data);
        while (left != 0) {
            const int count = ::send(socket_, next, static_cast<int>(left), 0);
            socket_check(count != SOCKET_ERROR, "TCP send");
            require(count != 0, "TCP send made no progress");
            next += count;
            left -= count;
        }
    }

    void receive_bytes(void* data, size_t left) const {
        auto* next = static_cast<char*>(data);
        while (left != 0) {
            const int count = recv(socket_, next, static_cast<int>(left), 0);
            socket_check(count != SOCKET_ERROR, "TCP receive");
            require(count != 0, "TCP peer closed before a complete frame");
            next += count;
            left -= count;
        }
    }

    // Both workers use the same little-endian Windows header and FP32 payload.
    void send_frame(const Header& header, const void* payload) const {
        WSABUF buffers[] = {{sizeof(header), const_cast<char*>(reinterpret_cast<const char*>(&header))},
                            {header.bytes, const_cast<char*>(static_cast<const char*>(payload))}};
        DWORD sent = 0;
        socket_check(WSASend(socket_, buffers, header.bytes ? 2 : 1, &sent, 0, nullptr, nullptr) == 0, "TCP send frame");
        require(sent != 0, "TCP frame send made no progress");
        if (sent < sizeof(header)) {
            send_bytes(buffers[0].buf + sent, sizeof(header) - sent);
            sent = sizeof(header);
        }
        const size_t body_sent = sent - sizeof(header);
        if (body_sent < header.bytes) send_bytes(buffers[1].buf + body_sent, header.bytes - body_sent);
    }

    Header receive_frame(void* payload, size_t room) const {
        Header header{};
        receive_bytes(&header, sizeof(header));
        validate(header, room);
        receive_bytes(payload, header.bytes);
        return header;
    }
};

}
