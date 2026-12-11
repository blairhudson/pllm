#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <unistd.h>

namespace pllm::openfhe {

// The peer waits for a request after flushing admission. A buffered read can
// wait for ciphertext that the peer will only send after that request.
template <std::size_t N>
bool read_pipe_admission(int fd, char expected, std::array<char, N>& payload) {
    std::array<char, 1 + N> frame;
    std::size_t offset = 0;
    while (offset < frame.size()) {
        const auto got = ::read(fd, frame.data() + offset, frame.size() - offset);
        if (got < 0 && errno == EINTR) {
            continue;
        }
        if (got <= 0) {
            return false;
        }
        offset += static_cast<std::size_t>(got);
    }
    if (frame.front() != expected) {
        return false;
    }
    for (std::size_t i = 0; i < N; ++i) {
        payload[i] = frame[1 + i];
    }
    return true;
}

}  // namespace pllm::openfhe
