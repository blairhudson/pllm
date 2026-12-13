#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace pllm::openfhe::odd_root_bound {

inline constexpr std::size_t max_degree = 131072;
inline constexpr int64_t scale = int64_t{1} << 46;
inline constexpr int64_t cutoff = 500 * scale;
inline constexpr std::size_t payload_bytes = 2 * max_degree * sizeof(int64_t);
// Logical budget for everything outside the two payload arrays: tables,
// control state, and checker call frames. This is not a measured stack/RSS bound.
inline constexpr std::size_t overhead_budget = 16 * 1024;

enum class Layout { BitReversedOddEvaluation, Other };

struct Limb {
    std::size_t degree;
    uint64_t modulus, root;
    Layout layout;
};

enum class Verdict { Fit, DefiniteRejection, AmbiguousRefusal };

struct Bounds {
    uint64_t lower, upper;

    Verdict verdict() const noexcept {
        if (upper <= cutoff)
            return Verdict::Fit;
        return lower > cutoff ? Verdict::DefiniteRejection : Verdict::AmbiguousRefusal;
    }
};

namespace detail {

using Wide = __int128;
using UWide = unsigned __int128;
inline constexpr int64_t twiddle_scale = int64_t{1} << 60;
inline constexpr int64_t twiddle_error = 80;
inline constexpr int64_t coordinate_limit = (max_degree / 2 + 1) * Wide{scale};
static_assert(coordinate_limit < (Wide{1} << 63));

struct Complex {
    int64_t real, imag;
};

// floor(2^60 * (cos, sin)(pi / 2^k)), k=2..17. Each cell is
// independently enclosed by integer Q80 half-angle intervals in pytest.
inline constexpr std::array<Complex, 16> dyadic{{
    {815238614083298888LL, 815238614083298888LL},
    {1065160580698383124LL, 441203958630471860LL},
    {1130768441178740757LL, 224923827593068886LL},
    {1147369872436662991LL, 113006068906017470LL},
    {1151532760162549489LL, 56571176913125535LL},
    {1152574266204915293LL, 28294110113536503LL},
    {1152834691737939371LL, 14148120384212744LL},
    {1152899801185339686LL, 7074193361797233LL},
    {1152916078738702569LL, 3537113327227485LL},
    {1152920148139012899LL, 1768558744408523LL},
    {1152921165489838583LL, 884279632303724LL},
    {1152921419827591760LL, 442139848664298LL},
    {1152921483412032977LL, 221069928396203LL},
    {1152921499308143464LL, 110534964706108LL},
    {1152921503282171097LL, 55267482416555LL},
    {1152921504275678006LL, 27633741216215LL},
}};

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t q) noexcept {
    return UWide{a} * b % q;
}

inline uint64_t power_mod(uint64_t base, uint64_t exponent, uint64_t q) noexcept {
    uint64_t result = 1;
    for (; exponent; exponent >>= 1) {
        if (exponent & 1)
            result = mul_mod(result, base, q);
        base = mul_mod(base, base, q);
    }
    return result;
}

inline void validate_limb(Limb observed, Limb expected, uint64_t multiplier) {
    const auto [n, q, root, layout] = expected;
    if (observed.degree != n || observed.modulus != q || observed.root != root ||
        observed.layout != layout || layout != Layout::BitReversedOddEvaluation ||
        n < 2 || n > max_degree || (n & (n - 1)) || q <= 2 * n || q >= (uint64_t{1} << 63) ||
        (q - 1) % (2 * n) != 0 || root == 0 || root >= q || power_mod(root, n, q) != q - 1)
        throw std::invalid_argument("wrong odd-root limb shape, modulus, root or layout");
    if (multiplier == 0)
        throw std::invalid_argument("odd-root multiplier must be positive");
}

// Radix-2 inverse with OpenFHE's bit-reversed input; no bit reversal here.
// Each modular product is < 2^126 and each unsigned sum is < 2^64.
inline void inverse_odd_ntt(int64_t* words, Limb limb) noexcept {
    const auto n = limb.degree;
    const auto q = limb.modulus;
    const auto inverse_root = q - power_mod(limb.root, n - 1, q);
    for (std::size_t width = 1; width < n; width *= 2) {
        const auto step = power_mod(inverse_root, n / width, q);
        uint64_t twiddle = 1;
        for (std::size_t j = 0; j < width; ++j) {
            for (std::size_t a = j; a < n; a += 2 * width) {
                const auto b = a + width;
                const auto left = static_cast<uint64_t>(words[a]);
                const auto right = mul_mod(words[b], twiddle, q);
                const auto sum = left + right;
                words[a] = sum >= q ? sum - q : sum;
                words[b] = left >= right ? left - right : left + q - right;
            }
            twiddle = mul_mod(twiddle, step, q);
        }
    }
    // q == 1 mod n; n * (q - (q-1)/n) == 1 mod q.
    auto factor = q - (q - 1) / n;
    for (std::size_t i = 0; i < n; ++i) {
        words[i] = mul_mod(words[i], factor, q);
        factor = mul_mod(factor, inverse_root, q);
    }
}

inline Wide floor_div(Wide numerator, int64_t denominator) noexcept {
    return numerator / denominator - (numerator % denominator < 0);
}

inline int64_t center_scale(uint64_t word, uint64_t q, uint64_t multiplier) noexcept {
    const auto residue = mul_mod(word, multiplier % q, q);
    const auto centered = residue > q / 2 ? Wide{residue} - q : Wide{residue};
    return static_cast<int64_t>(floor_div(centered * scale, static_cast<int64_t>(q)));
}

inline int64_t checked_coordinate(Wide value, int64_t limit) {
    if (value < -Wide{limit} || value > limit)
        throw std::overflow_error("odd-root coordinate exceeds bound");
    return static_cast<int64_t>(value);
}

inline Complex multiply(Complex a, Complex b) {
    // Checked inputs: |a| componentwise <= 2^61, |b| <= coordinate_limit
    // (<2^63). The sums of two signed products then fit in i128 (<2^125).
    constexpr int64_t twiddle_limit = 2 * twiddle_scale;
    checked_coordinate(a.real, twiddle_limit);
    checked_coordinate(a.imag, twiddle_limit);
    checked_coordinate(b.real, coordinate_limit);
    checked_coordinate(b.imag, coordinate_limit);
    return {checked_coordinate(floor_div(Wide{a.real} * b.real - Wide{a.imag} * b.imag, twiddle_scale),
                               coordinate_limit),
            checked_coordinate(floor_div(Wide{a.imag} * b.real + Wide{a.real} * b.imag, twiddle_scale),
                               coordinate_limit)};
}

inline Complex odd_twiddle(unsigned log_width, std::size_t j) {
    // exp(i*pi*(2*j+1)/(2*width)). At most 16 approximate factors and an
    // exact quarter turn. Each Q60 factor and each floor has complex error
    // <2 ulp. D' <= (1+2/T)D + 4, T=2^60, so D after k<=16 is <5k.
    Complex value{twiddle_scale, 0};
    auto bits = 2 * j + 1;
    for (auto k = log_width + 1; k >= 2; --k, bits >>= 1) {
        if (bits & 1)
            value = multiply(dyadic[k - 2], value);
    }
    return bits ? Complex{-value.imag, value.real} : value;
}

constexpr int64_t next_error(int64_t error, std::size_t width) noexcept {
    const auto numerator = Wide{twiddle_error} * (width / 2 + 1) * scale;
    return 2 * error + 2 + static_cast<int64_t>((numerator + twiddle_scale - 1) / twiddle_scale);
}

inline int64_t positive_odd_transform(int64_t* real, int64_t* imag, std::size_t n) {
    for (std::size_t i = 1, reversed = 0; i < n; ++i) {
        auto bit = n / 2;
        for (; reversed & bit; bit /= 2)
            reversed ^= bit;
        reversed ^= bit;
        if (i < reversed)
            std::swap(real[i], real[reversed]);
    }
    // Initial complex floor error <1 Q46 ulp; use 2. An exact width-w
    // partial sum has norm <= w*S/2. E<S bounds the approximate norm by
    // (w/2+1)*S (width=1 starts with a single floor bounded by S/2).
    // Triangle inequality charges both input errors, twiddle error times
    // approximate norm, and <2 ulp for the complex product floor.
    int64_t error = 2;
    unsigned log_width = 0;
    for (std::size_t width = 1; width < n; width *= 2, ++log_width) {
        for (std::size_t j = 0; j < width; ++j) {
            const auto twiddle = odd_twiddle(log_width, j);
            for (std::size_t a = j; a < n; a += 2 * width) {
                const auto b = a + width;
                const auto product = multiply(twiddle, {real[b], imag[b]});
                const Wide ar = real[a], ai = imag[a];
                real[a] = checked_coordinate(ar + product.real, coordinate_limit);
                real[b] = checked_coordinate(ar - product.real, coordinate_limit);
                imag[a] = checked_coordinate(ai + product.imag, coordinate_limit);
                imag[b] = checked_coordinate(ai - product.imag, coordinate_limit);
            }
        }
        error = next_error(error, width);
        if (error >= scale)
            throw std::overflow_error("odd-root error exceeds one scaled unit");
    }
    return error;
}

inline UWide square_norm(int64_t real, int64_t imag) noexcept {
    // Two squares of signed words sum to at most 2^127; add as unsigned.
    return UWide(Wide{real} * real) + UWide(Wide{imag} * imag);
}

inline uint64_t floor_sqrt(UWide square, uint64_t high) noexcept {
    uint64_t low = 0;
    while (low < high) {
        const auto middle = low + (high - low) / 2 + 1;
        if (UWide{middle} * middle <= square)
            low = middle;
        else
            high = middle - 1;
    }
    return low;
}

inline Bounds enclose(UWide square, uint64_t error) {
    // Norm is at most twice the coordinate bound, and the resulting upper
    // endpoint is < 2^64 even after adding E and rounding up.
    constexpr uint64_t high = 2 * uint64_t{coordinate_limit};
    if (square > UWide{high} * high || error >= scale)
        throw std::overflow_error("odd-root norm or error exceeds bound");
    const auto floor = floor_sqrt(square, high);
    return {floor > error ? floor - error : 0,
            floor + (UWide{floor} * floor != square) + error};
}

}  // namespace detail

// One arena, exclusively leased for the full read/transform/wipe interval.
// Read borrows an already ordered limb and returns canonical u64 words; this
// cannot detect arbitrary permutations falsely labeled with the right layout.
class Arena {
public:
    template <class Read>
    Bounds check_centered(Limb observed, Limb expected, uint64_t multiplier, Read&& read) {
        const Lease lease(*this);
        detail::validate_limb(observed, expected, multiplier);
        for (std::size_t i = 0; i < observed.degree; ++i) {
            const uint64_t word = read(i);
            if (word >= observed.modulus)
                throw std::invalid_argument("noncanonical odd-root residue");
            real_[i] = static_cast<int64_t>(word);
        }
        detail::inverse_odd_ntt(real_.data(), observed);
        for (std::size_t i = 0; i < observed.degree; ++i)
            real_[i] = detail::center_scale(real_[i], observed.modulus, multiplier);
        const auto error = detail::positive_odd_transform(real_.data(), imag_.data(), observed.degree);
        detail::UWide maximum = 0;
        for (std::size_t i = 0; i < observed.degree; ++i) {
            const auto square = detail::square_norm(real_[i], imag_[i]);
            if (square > maximum)
                maximum = square;
        }
        return detail::enclose(maximum, error);
    }

    bool cleared() {
        const Lease lease(*this);
        for (std::size_t i = 0; i < max_degree; ++i) {
            if (real_[i] != 0 || imag_[i] != 0)
                return false;
        }
        return true;
    }

private:
    class Lease {
    public:
        explicit Lease(Arena& arena) : arena_(arena) {
            if (arena_.busy_.test_and_set(std::memory_order_acquire))
                throw std::logic_error("odd-root arena already in use");
        }
        ~Lease() {
            wipe(arena_.real_.data());
            wipe(arena_.imag_.data());
            arena_.busy_.clear(std::memory_order_release);
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

    private:
        static void wipe(volatile int64_t* words) noexcept {
            for (std::size_t i = 0; i < max_degree; ++i)
                words[i] = 0;
        }
        Arena& arena_;
    };

    alignas(64) std::array<int64_t, max_degree> real_{};
    alignas(64) std::array<int64_t, max_degree> imag_{};
    std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
};

static_assert(payload_bytes == 2 * 1024 * 1024);
// Leave room for checker call frames in the modeled overhead; no dynamic
// scratch, permutation table, twiddle table by degree, or borrowed limb copy.
static_assert(sizeof(Arena) - payload_bytes + sizeof(detail::dyadic) < overhead_budget);

}  // namespace pllm::openfhe::odd_root_bound
