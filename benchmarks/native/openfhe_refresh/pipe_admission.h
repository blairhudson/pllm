#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <unistd.h>

namespace pllm::openfhe {

// Read exactly the handshake bytes. The writer stays open while waiting for
// its peer, so a buffered read can deadlock waiting for a full buffer or EOF.
inline bool read_pipe_exact(int fd, char* bytes, std::size_t size) {
    std::size_t offset = 0;
    while (offset < size) {
        const auto got = ::read(fd, bytes + offset, size - offset);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got <= 0) {
            return false;
        }
        offset += static_cast<std::size_t>(got);
    }
    return true;
}

template <std::size_t N>
bool read_pipe_admission(int fd, char expected, std::array<char, N>& payload) {
    std::array<char, 1 + N> frame;
    if (!read_pipe_exact(fd, frame.data(), frame.size()) || frame.front() != expected) {
        return false;
    }
    for (std::size_t i = 0; i < N; ++i) {
        payload[i] = frame[1 + i];
    }
    return true;
}

}  // namespace pllm::openfhe
