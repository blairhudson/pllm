#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <istream>
#include <unistd.h>

namespace pllm::openfhe {

inline ssize_t read_pipe_some(int fd, char* bytes, std::size_t size) {
    ssize_t got;
    do {
        got = ::read(fd, bytes, size);
    } while (got < 0 && errno == EINTR);
    return got;
}

// Read exactly the handshake bytes. The writer stays open while waiting for
// its peer, so a buffered read can deadlock waiting for a full buffer or EOF.
inline bool read_pipe_exact(int fd, char* bytes, std::size_t size) {
    std::size_t offset = 0;
    while (offset < size) {
        const auto got = read_pipe_some(fd, bytes + offset, size - offset);
        if (got <= 0) {
            return false;
        }
        offset += static_cast<std::size_t>(got);
    }
    return true;
}

// Borrow the descriptor without reading ahead across a key header. Keep the
// same std::istream codec for both spooled keys and the ciphertext that follows.
class PipeInputBuffer : public std::streambuf {
public:
    explicit PipeInputBuffer(int fd) : fd_(fd) {}

private:
    std::streamsize xsgetn(char* bytes, std::streamsize count) override {
        std::streamsize offset = 0;
        if (count > 0 && gptr() != egptr()) {
            bytes[offset++] = *gptr();
            gbump(1);
        }
        while (offset < count) {
            const auto got = read_pipe_some(fd_, bytes + offset, count - offset);
            if (got < 0) {
                throw std::ios_base::failure("could not read private pipe");
            }
            if (got == 0) {
                break;
            }
            offset += got;
        }
        return offset;
    }

    int_type underflow() override {
        if (gptr() == egptr()) {
            if (xsgetn(&byte_, 1) == 0) {
                return traits_type::eof();
            }
            setg(&byte_, &byte_, &byte_ + 1);
        }
        return traits_type::to_int_type(*gptr());
    }

    int fd_;
    char byte_;
};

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
