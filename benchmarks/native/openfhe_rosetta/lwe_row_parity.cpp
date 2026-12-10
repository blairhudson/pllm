#include "lwe-pke.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace lbcrypto;
using Word = uint64_t;
using Wide = __uint128_t;
constexpr unsigned kInput = 3;
constexpr unsigned kOutput = 2;
constexpr unsigned kDigitBits = 5;
constexpr unsigned kBits = 35;
constexpr unsigned kBase = 1U << kDigitBits;
constexpr unsigned kDigits = kBits / kDigitBits;
constexpr Word kSwitch = Word{1} << kBits;
constexpr Word kSource = 18014398509404161;  // LastPrime(54, 4096) in the pinned CGGI profile.
constexpr Word kTarget = 4096;
using Input = std::array<Word, kInput + 1>;
using Output = std::array<Word, kOutput + 1>;
constexpr size_t kRowBytes = (Output{}.size() * kBits + 7) / 8;
static_assert(sizeof(NativeInteger::Integer) == sizeof(Word));

void require(bool valid, const char* message) {
    if (!valid)
        throw std::runtime_error(message);
}

Word round_modulus(Word value, Word from, Word to) {
    return static_cast<Word>((2 * Wide{value} * to + from) / (2 * Wide{from}) % to);
}

Word place(unsigned position) {
    return Word{1} << (kDigitBits * position);
}

Output fixture_row(unsigned i, unsigned digit, unsigned position) {
    // Public arithmetic fixture; none of these rows are LWE encryptions.
    const Word index = (i * kBase + digit) * kDigits + position;
    return {kSwitch - 1 - index * 69621, (index * 470397257) % kSwitch,
            (kSwitch / 2 + index * 128911231) % kSwitch};
}

using Bytes = std::vector<uint8_t>;

void append(Bytes& bytes, const Output& words) {
    const size_t offset = bytes.size();
    bytes.resize(offset + kRowBytes);
    for (unsigned lane = 0; lane < words.size(); ++lane) {
        for (unsigned bit = 0; bit < kBits; ++bit) {
            const unsigned index = lane * kBits + bit;
            bytes[offset + index / 8] |= ((words[lane] >> bit) & 1) << (index % 8);
        }
    }
}

Output read_row(const Bytes& bytes, unsigned i, unsigned digit, unsigned position) {
    const size_t offset = ((i * (kBase - 1) + digit - 1) * kDigits + position) * kRowBytes;
    require(offset + kRowBytes <= bytes.size(), "short packed row read");
    Output words{};
    for (unsigned lane = 0; lane < words.size(); ++lane) {
        for (unsigned bit = 0; bit < kBits; ++bit) {
            const unsigned index = lane * kBits + bit;
            words[lane] |= Word{(bytes[offset + index / 8] >> (index % 8)) & 1U} << bit;
        }
    }
    return words;
}

Output packed_switch(const Bytes& bytes, const Input& input) {
    Output output{0, 0, input.back()};
    for (unsigned i = 0; i < kInput; ++i) {
        Word mask = input[i];
        for (unsigned position = 0; position < kDigits; ++position) {
            const unsigned digit = mask % kBase;
            mask /= kBase;
            if (digit == 0)
                continue;
            const auto row = read_row(bytes, i, digit, position);
            for (unsigned lane = 0; lane < output.size(); ++lane)
                output[lane] = (output[lane] + kSwitch - row[lane]) % kSwitch;
        }
    }
    return output;
}

Output exact_switch(const Input& input) {
    Output output{};
    for (unsigned lane = 0; lane < output.size(); ++lane) {
        Word sum = 0;
        for (unsigned i = 0; i < kInput; ++i) {
            for (unsigned position = 0; position < kDigits; ++position) {
                const unsigned digit = (input[i] / place(position)) % kBase;
                if (digit != 0)
                    sum += fixture_row(i, digit, position)[lane];
            }
        }
        const Word start = lane == kOutput ? input.back() : 0;
        output[lane] = (start + kSwitch - sum % kSwitch) % kSwitch;
    }
    return output;
}

template <size_t Size>
std::array<Word, Size> words_at(ConstLWECiphertext ciphertext, Word modulus) {
    require(ciphertext->GetLength() == Size - 1 && ciphertext->GetModulus() == NativeInteger(modulus),
            "native ciphertext geometry mismatch");
    std::array<Word, Size> words{};
    for (unsigned i = 0; i < Size - 1; ++i)
        words[i] = ciphertext->GetA()[i].ConvertToInt<Word>();
    words.back() = ciphertext->GetB().ConvertToInt<Word>();
    return words;
}

ConstLWECiphertext source_ciphertext(const Input& input) {
    NativeVector mask(kInput, NativeInteger(kSource));
    for (unsigned i = 0; i < kInput; ++i)
        mask[i] = NativeInteger(input[i]);
    return std::make_shared<LWECiphertextImpl>(std::move(mask), NativeInteger(input.back()));
}

int run(bool short_row) {
    const auto params = std::make_shared<LWECryptoParams>(
        kOutput, kInput, NativeInteger(kTarget), NativeInteger(kSource), NativeInteger(kSwitch), 3.19, kBase);
    require(params->GetqKS() == NativeInteger(kSwitch) && params->GetDigitCountKS() == kDigits &&
            params->GetDigitExtentKS(kDigits - 1) == kBase && !LWESwitchingKey32Impl::Fits(*params),
            "expected seven full 35-bit base-32 digits and dense 64-bit key");

    Bytes packed;
    std::vector<std::vector<std::vector<NativeVector>>> a(kInput);
    std::vector<std::vector<std::vector<NativeInteger>>> b(kInput);
    for (unsigned i = 0; i < kInput; ++i) {
        a[i].resize(kBase - 1);
        b[i].resize(kBase - 1);
        for (unsigned digit = 1; digit < kBase; ++digit) {
            for (unsigned position = 0; position < kDigits; ++position) {
                const auto row = fixture_row(i, digit, position);
                append(packed, row);
                NativeVector mask(kOutput, NativeInteger(kSwitch));
                for (unsigned lane = 0; lane < kOutput; ++lane)
                    mask[lane] = NativeInteger(row[lane]);
                a[i][digit - 1].push_back(std::move(mask));
                b[i][digit - 1].emplace_back(row.back());
            }
        }
    }
    const ConstLWESwitchingKey dense = std::make_shared<LWESwitchingKeyImpl>(std::move(a), std::move(b));
    const LWEEncryptionScheme scheme;
    bool observed_high_word = false;
    unsigned cases = 0;

    auto check = [&](const Input& input) {
        Input intermediate{};
        for (unsigned i = 0; i < input.size(); ++i)
            intermediate[i] = round_modulus(input[i], kSource, kSwitch);
        const auto source = source_ciphertext(input);
        const ConstLWECiphertext native_input = scheme.ModSwitch(NativeInteger(kSwitch), source);
        require(words_at<Input{}.size()>(native_input, kSwitch) == intermediate, "first modulus switch mismatch");
        const auto exact = exact_switch(intermediate);
        const auto streamed = packed_switch(packed, intermediate);
        require(streamed == exact, "packed switch mismatch");
        const auto native = words_at<Output{}.size()>(scheme.KeySwitch(params, dense, native_input), kSwitch);
        require(native == exact, "pinned dense switch mismatch");
        observed_high_word |= native[0] > UINT32_MAX || native[1] > UINT32_MAX || native.back() > UINT32_MAX;
        Output expected{};
        Output packed_terminal{};
        for (unsigned lane = 0; lane < exact.size(); ++lane) {
            expected[lane] = round_modulus(exact[lane], kSwitch, kTarget);
            packed_terminal[lane] = round_modulus(streamed[lane], kSwitch, kTarget);
        }
        require(words_at<Output{}.size()>(scheme.SwitchCTtoqn(params, dense, source), kTarget) == expected &&
                    packed_terminal == expected,
                "full modulus/key/modulus switch mismatch");
        ++cases;
    };

    auto lift = [](Word word) { return round_modulus(word, kSwitch, kSource); };
    if (short_row) {
        packed.pop_back();
        // First coordinate contributes before the truncated final row is read.
        check({lift(1), 0, lift((kBase - 1) * place(kDigits - 1)), lift(7)});
        throw std::runtime_error("truncated row unexpectedly produced output");
    }
    const Word tie = kSwitch / (2 * kTarget);
    for (Word body : {Word{0}, tie - 1, tie, tie + 1, kSwitch - tie, kSwitch - 1})
        check({0, 0, 0, lift(body)});
    for (unsigned i = 0; i < kInput; ++i) {
        for (unsigned position = 0; position < kDigits; ++position) {
            for (unsigned digit = 1; digit < kBase; ++digit) {
                Input input{0, 0, 0, lift(kSwitch - 1 - i - position - digit)};
                input[i] = lift(digit * place(position));
                check(input);
            }
        }
    }
    check({lift(kSwitch - 1), lift(1), lift(kSwitch - 1), lift(kSwitch / 2)});
    check({kSource - 1, lift(kSwitch - 1), lift(kSwitch / 2), kSource - 1});
    require(observed_high_word, "no native intermediate word exercised bits above 32");

    // Pinned ModSwitch uses double; document a counterexample separately
    // rather than treating parity on the main cohort as universal parity.
    constexpr Word boundary = 9007199254964224;
    const auto boundary_input = source_ciphertext({boundary, 0, 0, 0});
    const auto rounded = words_at<Input{}.size()>(scheme.ModSwitch(NativeInteger(kSwitch), boundary_input), kSwitch);
    const Word exact_boundary = round_modulus(boundary, kSource, kSwitch);
    require(exact_boundary == kSwitch / 2 && rounded[0] == kSwitch / 2 + 1,
            "expected pinned binary64 boundary discrepancy changed");
    auto exact_terminal = exact_switch({exact_boundary, 0, 0, 0});
    for (auto& word : exact_terminal)
        word = round_modulus(word, kSwitch, kTarget);
    const auto native_terminal =
        words_at<Output{}.size()>(scheme.SwitchCTtoqn(params, dense, boundary_input), kTarget);
    require(exact_terminal == Output{1, 1575, 235} && native_terminal == Output{1, 1183, 2175},
            "expected full-switch boundary discrepancy changed");
    std::cout << cases << " exact full-switch cases; pinned dense qKS=2^35; high words observed\n"
              << "binary64 boundary witness: exact=" << exact_boundary << " pinned=" << rounded[0]
              << "; full switch exact=[1,1575,235] pinned=[1,1183,2175]\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1)
            return run(false);
        if (argc == 2 && std::string_view(argv[1]) == "--short-row")
            return run(true);
        throw std::runtime_error("usage: pllm_openfhe_row_parity [--short-row]");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
