#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t N = 2048;
constexpr std::size_t Width = 2 * N;
constexpr std::size_t Coordinates = 32;
constexpr std::size_t FullCoordinates = 1305;
constexpr uint64_t Q = 18014398509404161;
constexpr int64_t Half = 1 << 17;
constexpr int64_t Base = 2 * Half;
constexpr uint64_t P0 = 998244353, P1 = 1004535809, P2 = 469762049;
using Wide = unsigned __int128;
constexpr Wide CrtModulus = Wide{P0} * P1 * P2;
constexpr Wide CoefficientBound = Wide{4} * N * Half * (Q - 1);
static_assert(2 * CoefficientBound < CrtModulus);
static_assert(P1 * P1 < UINT64_MAX && 3 * Q < INT64_MAX);

using Spectrum = std::array<uint32_t, Width>;
using Polynomial = std::array<uint64_t, N>;
using Pair = std::array<Polynomial, 2>;
using Rows = std::array<Polynomial, 8>;
using Digits = std::array<std::array<int64_t, N>, 4>;
using Residues = std::array<std::array<uint32_t, N>, 2>;

uint64_t power(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t value = 1;
    for (; exponent; exponent >>= 1) {
        if (exponent & 1)
            value = value * base % modulus;
        base = base * base % modulus;
    }
    return value;
}

template <uint64_t Prime, uint32_t Root>
class Convolution {
public:
    Convolution() {
        if (power(Root, N, Prime) != Prime - 1 || power(Root, Width, Prime) != 1)
            throw std::logic_error("invalid auxiliary root");
        const auto inverse = power(Root, Prime - 2, Prime);
        for (std::size_t length = 2; length <= Width; length *= 2) {
            const auto half = length / 2;
            const auto stride = Width / length;
            const auto step = power(Root, stride, Prime);
            const auto inverse_step = power(inverse, stride, Prime);
            uint64_t forward = 1, backward = 1;
            for (std::size_t k = 0; k < half; ++k) {
                forward_[half + k] = forward;
                inverse_[half + k] = backward;
                forward = forward * step % Prime;
                backward = backward * inverse_step % Prime;
            }
        }
    }

    void prepare(const Digits& digits) {
        for (std::size_t d = 0; d < digits.size(); ++d) {
            auto& spectrum = digits_[d];
            spectrum.fill(0);
            for (std::size_t k = 0; k < N; ++k)
                spectrum[k] = (digits[d][k] + static_cast<int64_t>(Prime)) % Prime;
            forward(spectrum);
        }
    }

    Residues multiply(const Rows& rows) const {
        Residues result{};
        const auto scale = power(Width, Prime - 2, Prime);
        for (std::size_t lane = 0; lane < 2; ++lane) {
            Spectrum sum{};
            for (std::size_t d = 0; d < digits_.size(); ++d) {
                Spectrum row{};
                for (std::size_t k = 0; k < N; ++k)
                    row[k] = rows[2 * d + lane][k] % Prime;
                forward(row);
                for (std::size_t k = 0; k < Width; ++k)
                    sum[k] = (sum[k] + uint64_t{row[k]} * digits_[d][k]) % Prime;
            }
            backward(sum);
            for (std::size_t k = 0; k < N; ++k)
                result[lane][k] = (sum[k] + Prime - sum[k + N]) * scale % Prime;
        }
        return result;
    }

private:
    // Forward DIF leaves bit-reversed spectra. Inverse DIT consumes that order.
    void forward(Spectrum& values) const {
        for (std::size_t half = Width / 2; half; half /= 2) {
            for (std::size_t start = 0; start < Width; start += 2 * half) {
                for (std::size_t k = 0; k < half; ++k) {
                    auto& left = values[start + k];
                    auto& right = values[start + k + half];
                    const uint64_t a = left, b = right;
                    left = (a + b) % Prime;
                    right = (a + Prime - b) * forward_[half + k] % Prime;
                }
            }
        }
    }

    void backward(Spectrum& values) const {
        for (std::size_t half = 1; half < Width; half *= 2) {
            for (std::size_t start = 0; start < Width; start += 2 * half) {
                for (std::size_t k = 0; k < half; ++k) {
                    auto& left = values[start + k];
                    auto& right = values[start + k + half];
                    const uint64_t a = left, b = uint64_t{right} * inverse_[half + k] % Prime;
                    left = (a + b) % Prime;
                    right = (a + Prime - b) % Prime;
                }
            }
        }
    }

    Spectrum forward_{}, inverse_{};
    std::array<Spectrum, 4> digits_{};
};

// Encode x = r0 + P0*t1 + P0*P1*t2, then center before reduction mod Q.
class Recombine {
public:
    uint64_t operator()(uint64_t r0, uint64_t r1, uint64_t r2) const {
        const auto t1 = (r1 + P1 - r0) * inverse0_ % P1;
        const auto low = r0 + P0 * t1;
        const auto t2 = (r2 + P2 - low % P2) * inverse01_ % P2;
        const auto x = low + Wide{P0 * P1} * t2;
        const bool negative = x > CrtModulus / 2;
        const Wide magnitude = negative ? CrtModulus - x : x;
        if (magnitude > CoefficientBound)
            throw std::logic_error("centered coefficient exceeds signed bound");
        const auto residue = static_cast<uint64_t>(magnitude % Q);
        return negative && residue ? Q - residue : residue;
    }

private:
    const uint64_t inverse0_ = power(P0, P1 - 2, P1);
    const uint64_t inverse01_ = power(P0 * P1 % P2, P2 - 2, P2);
};

int64_t centered_remainder(int64_t value) {
    const auto biased = (value + Half) % Base;
    return (biased < 0 ? biased + Base : biased) - Half;
}

Digits decompose(const Pair& acc) {
    Digits digits{};
    for (std::size_t lane = 0; lane < 2; ++lane) {
        for (std::size_t k = 0; k < N; ++k) {
            const auto word = acc[lane][k];
            const int64_t x = static_cast<int64_t>(word)
                - (word >= Q / 2 ? static_cast<int64_t>(Q) : 0);
            const auto quotient = (x - centered_remainder(x)) / Base;
            const auto middle = centered_remainder(quotient);
            const auto high = (quotient - middle) / Base;
            if (high < -Half || high > Half)
                throw std::logic_error("signed top digit out of range");
            digits[lane][k] = middle;
            digits[lane + 2][k] = high;
        }
    }
    return digits;
}

uint64_t word(const unsigned char* bytes) {
    uint64_t value = 0;
    for (int k = 7; k >= 0; --k)
        value = (value << 8) | bytes[k];
    return value;
}

template <std::size_t Size>
void read_exact(std::array<unsigned char, Size>& bytes, std::istream& input = std::cin) {
    if (!input.read(reinterpret_cast<char*>(bytes.data()), Size))
        throw std::runtime_error("short request");
}

void exact_eof(std::istream& input) {
    if (input.peek() != std::char_traits<char>::eof() || !input.eof() || input.bad())
        throw std::runtime_error("expected exact request EOF");
}

Polynomial polynomial(const unsigned char* bytes) {
    Polynomial poly{};
    for (std::size_t k = 0; k < N; ++k) {
        poly[k] = word(bytes + 8 * k);
        if (poly[k] >= Q)
            throw std::runtime_error("noncanonical coefficient");
    }
    return poly;
}

// CRC-32 detects fixture corruption; it is not cryptographic authentication.
uint32_t crc32(const unsigned char* bytes, std::size_t size, uint32_t prior = 0) {
    static const auto table = [] {
        std::array<uint32_t, 256> entries{};
        for (uint32_t i = 0; i < entries.size(); ++i) {
            uint32_t value = i;
            for (int bit = 0; bit < 8; ++bit)
                value = (value >> 1) ^ ((value & 1) ? 0xedb88320 : 0);
            entries[i] = value;
        }
        return entries;
    }();
    uint32_t value = prior ^ UINT32_MAX;
    for (std::size_t k = 0; k < size; ++k)
        value = (value >> 8) ^ table[(value ^ bytes[k]) & 255];
    return value ^ UINT32_MAX;
}

Rows read_rows(std::size_t coordinate, std::size_t branch, std::istream* backing) {
    Rows rows{};
    for (std::size_t row = 0; row < 4; ++row) {
        std::array<unsigned char, 8> ordinal_bytes{};
        std::array<unsigned char, 2 * N * 8> record{};
        std::array<unsigned char, 4> tag{};
        const auto ordinal = (coordinate * 2 + branch) * 4 + row;
        if (backing) {
            for (std::size_t k = 0; k < ordinal_bytes.size(); ++k)
                ordinal_bytes[k] = (uint64_t{ordinal} >> (8 * k)) & 255;
            read_exact(record, *backing);
        } else {
            read_exact(ordinal_bytes);
            read_exact(record);
        }
        read_exact(tag);
        if (word(ordinal_bytes.data()) != ordinal)
            throw std::runtime_error("unexpected row ordinal");
        const uint32_t transmitted = uint32_t{tag[0]} | (uint32_t{tag[1]} << 8)
            | (uint32_t{tag[2]} << 16) | (uint32_t{tag[3]} << 24);
        if (transmitted != crc32(record.data(), record.size(), crc32(ordinal_bytes.data(), ordinal_bytes.size())))
            throw std::runtime_error("CRC mismatch at row " + std::to_string(ordinal));
        rows[2 * row] = polynomial(record.data());
        rows[2 * row + 1] = polynomial(record.data() + N * 8);
    }
    return rows;
}

void apply(Pair& acc, const Pair& delta, std::size_t shift) {
    for (std::size_t lane = 0; lane < 2; ++lane) {
        for (std::size_t k = 0; k < N; ++k) {
            const auto source = (k + Width - shift) % Width;
            const auto value = delta[lane][source % N];
            const auto moved = source >= N ? Q - value : value;
            acc[lane][k] = (acc[lane][k] + moved + Q - delta[lane][k]) % Q;
        }
    }
}

void append(std::vector<char>& transcript, uint64_t value) {
    for (std::size_t k = 0; k < 8; ++k)
        transcript.push_back(static_cast<char>((value >> (8 * k)) & 255));
}

std::vector<char> compare(std::istream* backing) {
    std::array<unsigned char, 32> header{};
    read_exact(header);
    const std::array<unsigned char, 8> dense_magic{'R', 'C', 'R', 'T', '3', '2', 1, 0};
    const std::array<unsigned char, 8> full_magic{'R', 'C', 'R', 'T', 'F', 'W', 1, 0};
    const std::array<unsigned char, 8> backing_magic{'R', 'C', 'R', 'T', 'B', 'K', 1, 0};
    const auto matches = [&](const auto& magic) {
        return std::equal(magic.begin(), magic.end(), header.begin());
    };
    const bool full = backing || matches(full_magic);
    if (backing ? !matches(backing_magic) : (!full && !matches(dense_magic)))
        throw std::runtime_error("invalid request version");
    const auto coordinates = full ? FullCoordinates : Coordinates;
    if (word(header.data() + 8) != N || word(header.data() + 16) != Q
        || word(header.data() + 24) != coordinates)
        throw std::runtime_error("wrong geometry");
    std::array<uint64_t, FullCoordinates> shifts{};
    for (std::size_t k = 0; k < coordinates; ++k) {
        std::array<unsigned char, 8> encoded{};
        read_exact(encoded);
        shifts[k] = word(encoded.data());
        if (shifts[k] >= Width)
            throw std::runtime_error("noncanonical shift");
    }
    Pair acc{};
    for (auto& poly : acc) {
        std::array<unsigned char, N * 8> encoded{};
        read_exact(encoded);
        poly = polynomial(encoded.data());
    }

    Convolution<P0, 63912897> conv0;
    Convolution<P1, 295244910> conv1;
    Convolution<P2, 244412522> conv2;
    const Recombine recombine;
    std::vector<char> transcript;
    transcript.reserve(((full ? 3 : Coordinates) * 2 * N + N + 1) * 8);
    const auto append_state = [&] {
        for (const auto& poly : acc)
            for (const auto value : poly)
                append(transcript, value);
    };
    for (std::size_t i = 0; i < coordinates; ++i) {
        if (full && i + 1 == coordinates)
            append_state();  // Last checkpoint input.
        const auto digits = decompose(acc);
        conv0.prepare(digits);
        conv1.prepare(digits);
        conv2.prepare(digits);
        const auto shift = shifts[i];
        for (std::size_t branch = 0; branch < 2; ++branch) {
            const auto rows = read_rows(i, branch, backing);
            const auto r0 = conv0.multiply(rows), r1 = conv1.multiply(rows), r2 = conv2.multiply(rows);
            Pair delta{};
            for (std::size_t lane = 0; lane < 2; ++lane)
                for (std::size_t k = 0; k < N; ++k)
                    delta[lane][k] = recombine(r0[lane][k], r1[lane][k], r2[lane][k]);
            apply(acc, delta, branch ? (Width - shift) % Width : shift);
        }
        if (!full || i == 0 || i + 1 == coordinates)
            append_state();
    }
    exact_eof(std::cin);
    if (backing)
        exact_eof(*backing);
    append(transcript, acc[0][0]);
    for (std::size_t k = N - 1; k > 0; --k)
        append(transcript, (Q - acc[0][k]) % Q);
    append(transcript, acc[1][0]);
    return transcript;
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        std::ifstream backing;
        if (argc != 1) {
            if (argc != 3 || std::string(argv[1]) != "--backing")
                throw std::runtime_error("expected --backing PATH");
            backing.open(argv[2], std::ios::binary);
            if (!backing)
                throw std::runtime_error("cannot open rotation backing");
        }
        const auto transcript = compare(argc == 1 ? nullptr : &backing);
        std::cout.write(transcript.data(), transcript.size());
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
