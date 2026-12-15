#pragma once

#include "odd_root_bound.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

namespace pllm::openfhe::q54_mask {

// Test-only certificate for the supplied signed stock polynomial and ideal
// period. The caller binds them to the actual encoder output, scale and route.
inline uint64_t check(const std::vector<int64_t>& coefficients, const std::vector<double>& mask) {
    namespace odd = odd_root_bound;
    using odd::detail::UWide;
    using odd::detail::Wide;

    constexpr std::size_t degree = 131072, stride = 16;
    constexpr std::size_t subring_degree = degree / stride, period = subring_degree / 2;
    constexpr std::size_t root_modulus = 2 * subring_degree;
    constexpr int64_t a25_numerator = 2251842334621059;
    constexpr int64_t a25_denominator = 512;
    constexpr double correction = 0x1.000076c62d99ap+0;
    constexpr int64_t correction_significand = 0x1000076c62d99a;
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    static_assert(correction == correction_significand * 0x1p-52 && odd::scale == (int64_t{1} << 46));
    constexpr int64_t correction_q46 = correction_significand / 64;

    if (coefficients.size() != degree || mask.size() != period)
        throw std::invalid_argument("wrong Q54 source mask extent");

    std::array<int64_t, subring_degree> real{};
    std::array<int64_t, subring_degree> imag{};
    for (std::size_t i = 0; i < degree; ++i) {
        const auto coefficient = coefficients[i];
        if (i % stride != 0) {
            if (coefficient != 0)
                throw std::invalid_argument("Q54 source mask coefficient outside period subring");
            continue;
        }
        // Check |coefficient / A25| <= 1/2 before flooring. Widen first,
        // avoiding abs(INT64_MIN); even an arbitrary int64_t times 1024 fits.
        const auto numerator = Wide{coefficient} * a25_denominator;
        if (2 * numerator < -Wide{a25_numerator} || 2 * numerator > a25_numerator)
            throw std::invalid_argument("Q54 source mask normalized coefficient exceeds one half");
        // The check bounds the scaled numerator to < 2^97 and the
        // directed floor to [-Q46/2, Q46/2], as required by the transform.
        real[i / stride] = static_cast<int64_t>(
            odd::detail::floor_div(numerator * odd::scale, a25_numerator));
    }

    // Y = X^16 embeds Y^8192 = -1. Restricting the full orbit to Y
    // reduces its exponents modulo 16384; 5 has order 4096 there.
    // Its powers and their negatives partition the odd roots (1 and 3 mod 4).
    // This checks every physical replica and both conjugates as in the
    // support proof, without assuming the stock encoder rounds to nearest.
    const auto transform_error = odd::detail::positive_odd_transform(real.data(), imag.data(), subring_degree);
    UWide maximum = 0;
    std::size_t exponent = 1;
    constexpr double zero = 0.0, negative_zero = -0.0;
    for (const double& value : mask) {
        // Compare binary64 representations without evaluating an untrusted
        // floating-point operand, including a signaling NaN.
        const bool is_zero = std::memcmp(&value, &zero, sizeof(value)) == 0 ||
                             std::memcmp(&value, &negative_zero, sizeof(value)) == 0;
        if (!is_zero && std::memcmp(&value, &correction, sizeof(value)) != 0)
            throw std::invalid_argument("wrong Q54 ideal source mask value");
        const auto ideal = is_zero ? 0 : correction_q46;
        for (const auto root : {exponent / 2, (root_modulus - exponent) / 2}) {
            const auto residual = odd::detail::checked_coordinate(
                Wide{real[root]} - ideal, odd::detail::coordinate_limit);
            maximum = std::max(maximum, odd::detail::square_norm(residual, imag[root]));
        }
        exponent = (5 * exponent) % root_modulus;
    }

    // Charge one more ulp for flooring the real ideal value. The triangle
    // inequality gives the upper radius; compare it to 4096/A25 exactly.
    // enclose bounds upper to < 2^64, and A25's numerator is < 2^52.
    const auto upper = odd::detail::enclose(maximum, transform_error + 1).upper;
    if (UWide{upper} * a25_numerator > UWide{period} * a25_denominator * odd::scale)
        throw std::runtime_error("Q54 source mask encoding error exceeds 4096/A25");
    return upper;
}

}  // namespace pllm::openfhe::q54_mask
