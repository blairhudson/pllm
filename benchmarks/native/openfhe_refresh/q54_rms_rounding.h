#pragma once

#include "odd_root_bound.h"
#include "openfhe.h"
#include "utils/prng/blake2.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace pllm::openfhe::q54_rms_rounding {

enum class Edge { Output, Left, Right };
enum class Profile { LegacyDelayed, GeneratedK4, TrainedK4, GeneratedK4Compact48 };

namespace detail {

namespace odd = odd_root_bound;
using namespace lbcrypto;

inline constexpr unsigned degree = odd::max_degree, orbit = degree / 2;
inline constexpr unsigned period = 4096, width = 1024, features = 64, hidden = 896, stride = 4;
inline constexpr unsigned towers = 54;
inline constexpr uint64_t retained_prime = 1152921504606584833ULL;
inline constexpr unsigned weight_units = 1 << 17;
inline constexpr unsigned magnitude_units = 1 << 20;
inline constexpr unsigned weighted_cap = 36;
static_assert(odd::cutoff == 500 * odd::scale);

struct Site {
    unsigned ssa, left, right, source, target;
    uint64_t scalar;  // zero for an output drop; otherwise the stock alignment multiplier
    Edge edge = scalar ? Edge::Left : Edge::Output;  // legacy schedule has no right alignment

    unsigned owner() const noexcept {
        if (edge == Edge::Right)
            return right;
        return edge == Edge::Left ? left : ssa;
    }

    unsigned drop_input() const noexcept { return target + 1; }
};

inline constexpr std::array<Site, 34> sites{{
    {33, 31, 32, 54, 53, 0},
    {34, 33, 0, 53, 52, 0},
    {36, 35, 0, 52, 51, 0},
    {37, 35, 35, 52, 51, 0},
    {38, 37, 0, 51, 50, 0},
    {39, 36, 38, 51, 50, 4398054375459},
    {40, 35, 37, 52, 51, 4398060142606},
    {40, 35, 37, 51, 50, 0},
    {41, 40, 0, 50, 49, 0},
    {42, 37, 37, 51, 50, 0},
    {43, 42, 0, 50, 49, 0},
    {44, 37, 40, 51, 50, 4398054375459},
    {44, 37, 40, 50, 49, 0},
    {45, 44, 0, 49, 48, 0},
    {46, 40, 40, 50, 49, 0},
    {47, 46, 0, 49, 48, 0},
    {48, 40, 42, 50, 49, 0},
    {49, 48, 0, 49, 48, 0},
    {50, 42, 42, 50, 49, 0},
    {51, 50, 0, 49, 48, 0},
    {52, 42, 44, 50, 49, 4398055161925},
    {52, 42, 44, 49, 48, 0},
    {53, 52, 0, 48, 47, 0},
    {54, 44, 44, 49, 48, 0},
    {55, 54, 0, 48, 47, 0},
    {56, 44, 46, 49, 48, 0},
    {57, 56, 0, 48, 47, 0},
    {58, 46, 46, 49, 48, 0},
    {59, 58, 0, 48, 47, 0},
    {60, 39, 41, 50, 49, 4398055161925},
    {62, 61, 45, 49, 48, 4398052278411},
    {66, 65, 53, 48, 47, 4398082687462},
    {71, 6, 70, 54, 47, 4398112834714},
    {71, 6, 70, 47, 46, 0},
}};

// Generated K4 input_norm drops, ending at pre-gamma SSA101. Raw gamma
// (SSA102) does not drop here.
inline constexpr std::array<Site, 55> generated_k4_sites{{
    {33, 31, 32, 54, 53, 0, Edge::Output},
    {34, 33, 0, 53, 52, 0, Edge::Output},
    {37, 35, 0, 52, 51, 0, Edge::Output},
    {38, 35, 35, 52, 51, 0, Edge::Output},
    {41, 40, 0, 51, 50, 0, Edge::Output},
    {42, 37, 41, 51, 50, 4398054375459, Edge::Left},
    {43, 35, 40, 52, 51, 4398060142606, Edge::Left},
    {43, 35, 40, 51, 50, 0, Edge::Output},
    {45, 44, 36, 52, 50, 4398048608319, Edge::Right},
    {46, 45, 0, 50, 49, 0, Edge::Output},
    {47, 42, 46, 50, 49, 4398055161925, Edge::Left},
    {50, 35, 0, 52, 51, 0, Edge::Output},
    {51, 40, 0, 51, 50, 0, Edge::Output},
    {52, 50, 51, 51, 50, 4398054375459, Edge::Left},
    {53, 45, 0, 50, 49, 0, Edge::Output},
    {54, 52, 53, 50, 49, 4398055161925, Edge::Left},
    {56, 40, 40, 51, 50, 0, Edge::Output},
    {59, 58, 55, 50, 49, 4398055161925, Edge::Left},
    {59, 58, 55, 49, 48, 0, Edge::Output},
    {60, 49, 59, 49, 48, 4398052278411, Edge::Left},
    {61, 35, 0, 52, 51, 0, Edge::Output},
    {62, 40, 0, 51, 50, 0, Edge::Output},
    {63, 61, 62, 51, 50, 4398054375459, Edge::Left},
    {64, 45, 0, 50, 49, 0, Edge::Output},
    {65, 63, 64, 50, 49, 4398055161925, Edge::Left},
    {67, 35, 0, 52, 51, 0, Edge::Output},
    {68, 40, 0, 51, 50, 0, Edge::Output},
    {69, 67, 68, 51, 50, 4398054375459, Edge::Left},
    {70, 45, 0, 50, 49, 0, Edge::Output},
    {71, 69, 70, 50, 49, 4398055161925, Edge::Left},
    {73, 58, 72, 50, 49, 4398055161925, Edge::Left},
    {73, 58, 72, 49, 48, 0, Edge::Output},
    {74, 66, 73, 49, 48, 4398052278411, Edge::Left},
    {75, 58, 58, 50, 49, 0, Edge::Output},
    {78, 77, 74, 49, 48, 4398052278411, Edge::Left},
    {78, 77, 74, 48, 47, 0, Edge::Output},
    {79, 60, 78, 48, 47, 4398082687462, Edge::Left},
    {80, 35, 0, 52, 51, 0, Edge::Output},
    {81, 40, 0, 51, 50, 0, Edge::Output},
    {82, 80, 81, 51, 50, 4398054375459, Edge::Left},
    {83, 45, 0, 50, 49, 0, Edge::Output},
    {84, 82, 83, 50, 49, 4398055161925, Edge::Left},
    {86, 35, 0, 52, 51, 0, Edge::Output},
    {87, 40, 0, 51, 50, 0, Edge::Output},
    {88, 86, 87, 51, 50, 4398054375459, Edge::Left},
    {89, 45, 0, 50, 49, 0, Edge::Output},
    {90, 88, 89, 50, 49, 4398055161925, Edge::Left},
    {92, 58, 91, 50, 49, 4398055161925, Edge::Left},
    {92, 58, 91, 49, 48, 0, Edge::Output},
    {93, 85, 92, 49, 48, 4398052278411, Edge::Left},
    {94, 77, 0, 49, 48, 0, Edge::Output},
    {96, 77, 77, 49, 48, 0, Edge::Output},
    {99, 98, 95, 48, 47, 0, Edge::Output},
    {101, 4, 100, 54, 47, 4398112834714, Edge::Left},
    {101, 4, 100, 47, 46, 0, Edge::Output},
}};

// Same sealed SSA graph, different FLEXIBLEAUTO alignment words. Pin by
// source/target pair, including the two non-adjacent drops at SSA45 and 101.
inline constexpr auto compact_k4_sites = [] {
    auto result = generated_k4_sites;
    for (auto& site : result) {
        if (site.edge == Edge::Output)
            continue;
        switch (site.source * 100 + site.target) {
            case 5150: site.scalar = 281474980904961; break;
            case 5251: site.scalar = 281474985099265; break;
            case 5250: site.scalar = 281474976710657; break;
            case 5049: site.scalar = 281474999255043; break;
            case 4948: site.scalar = 281474996895748; break;
            case 4847: site.scalar = 281474998992903; break;
            case 5447: site.scalar = 281475017605135; break;
            default: throw std::invalid_argument("unpinned compact K4 alignment");
        }
    }
    return result;
}();

struct Schedule {
    const Site* sites;
    std::size_t size;
    unsigned terminal, product_source;
    bool weighted_v;

    const Site* begin() const noexcept { return sites; }
    const Site* end() const noexcept { return sites + size; }
};

inline constexpr Schedule schedule_for(Profile profile) {
    switch (profile) {
        case Profile::LegacyDelayed:
            return {sites.data(), sites.size(), 72, 6, true};
        case Profile::GeneratedK4Compact48:
            return {compact_k4_sites.data(), compact_k4_sites.size(), 102, 4, false};
        case Profile::GeneratedK4:
        case Profile::TrainedK4:
            // K4's finite replay uses component suprema, not the delayed RMS
            // joint V theorem. Keep the observer's 500 gate on both components:
            // exact for K4 c1, conservatively stricter than N/2 for K4 c0.
            return {generated_k4_sites.data(), generated_k4_sites.size(), 102, 4, false};
    }
    throw std::invalid_argument("unknown Q54 RMS rounding profile");
}

inline constexpr std::array<double, 9> scales{{
    0x1.00009901eadeep+42, 0x1.00007b00f3cd5p+42, 0x1.00008a0079963p+42,
    0x1.0000160022a30p+42, 0x1.0000210011350p+42, 0x1.00001e0008b60p+42,
    0x1.0000340003890p+42, 0x1.0000170000400p+42, 0x1.0000170000400p+42,
}};

inline constexpr std::array<double, 9> compact_scales{{
    0x1.00000160001a1p+48, 0x1.00000120000d8p+48, 0x1.0000015400074p+48,
    0x1.0000013400042p+48, 0x1.0000015800029p+48, 0x1.0000004000013p+48,
    0x1.0000008000011p+48, 0x1.000000380001p+48, 0x1.000000380001p+48,
}};
inline constexpr std::string_view compact_basis_pin =
    "468e3e01e1fe38076e379cf8583662a69c87209a0421a056035bbab16eb394d9";

inline constexpr std::array<unsigned, 3> phase_rows{{4, 1, 1}};
// Independently pinned from the delayed and generated K4 wires: both carry
// identical gamma payloads and K/V diagonal words in each phase.
inline constexpr std::array<std::string_view, 3> gamma_pins{{
    "030d80de89cff86262a67a43a98fc9f9a3d836b14e0f62ccee6467b29b1e0a53",
    "6f32c24144a2ff87242a58998af991df1abac235e590949613d44a91dad65ddc",
    "6f32c24144a2ff87242a58998af991df1abac235e590949613d44a91dad65ddc",
}};
inline constexpr std::array<std::string_view, 3> diagonal_pins{{
    "fe61880b8cae4c8932f8b112e614f7f8d8366435cd12005880b6ee48471be7f8",
    "1c88160f723c35dfb79f393979b89fa2db94c482c90ebf8bf3614a64ed91225f",
    "a2e28e53d716573f834c8ef18d9658d3cf6c213e40cbec626c35c069a0ddf02b",
}};
inline constexpr std::string_view basis_pin =
    "438c76f70c9e508ebb381138685e6891dc3ec22e41847d5a32445b176d726bd2";

inline void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

inline void wipe(volatile unsigned char* bytes, std::size_t size) noexcept {
    for (std::size_t i = 0; i < size; ++i)
        bytes[i] = 0;
}

using Digest = std::array<unsigned char, 32>;

inline Digest digest(const void* bytes, std::size_t size) {
    Digest result{};
    require(blake2b(result.data(), result.size(), bytes, size, nullptr, 0) == 0,
            "Q54 RMS rounding digest failed");
    return result;
}

inline bool matches(const Digest& actual, std::string_view expected) {
    if (expected.size() != 2 * actual.size())
        return false;
    constexpr char hex[] = "0123456789abcdef";
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (expected[2 * i] != hex[actual[i] >> 4] || expected[2 * i + 1] != hex[actual[i] & 15])
            return false;
    }
    return true;
}

inline bool pinned_gamma(unsigned phase, const std::vector<double>& gamma) {
    return phase < gamma_pins.size() && gamma.size() == period &&
           matches(digest(gamma.data(), gamma.size() * sizeof(double)), gamma_pins[phase]);
}

// Exp(2*pi*i*(2*k+1)/(2N)): physical slot j uses exponent 5**j mod 2N.
inline unsigned slot_exponent(unsigned slot) noexcept {
    unsigned exponent = 1, base = 5;
    for (; slot; slot >>= 1) {
        if (slot & 1)
            exponent = uint64_t{exponent} * base % (2 * degree);
        base = uint64_t{base} * base % (2 * degree);
    }
    return exponent;
}

inline uint64_t centered_in_retained(uint64_t word, uint64_t divisor) noexcept {
    return word <= divisor / 2 ? word : retained_prime - (divisor - word);
}

inline uint64_t quotient_word(uint64_t word, uint64_t remainder, uint64_t inverse) noexcept {
    using odd::detail::mul_mod;
    return mul_mod((word + retained_prime - remainder) % retained_prime, inverse, retained_prime);
}

// An integer upper magnitude in Q20 from the reused piecewise directed Q46
// transform. Root sup is checked at original precision, before this conversion.
inline uint64_t magnitude_upper(odd::detail::UWide square, uint64_t error) noexcept {
    constexpr auto step = odd::scale / magnitude_units;
    const auto floor = odd::detail::floor_sqrt(square / (odd::detail::UWide{step} * step),
                                               2 * uint64_t{odd::detail::coordinate_limit} / step);
    const auto scaled = odd::detail::UWide{floor} * step;
    return (floor * step + (scaled * scaled != square ? step : 0) + error + step - 1) / step;
}

inline bool weighted_fit(const int64_t* magnitudes, unsigned rows, const double* gamma, const double* diagonals) {
    using odd::detail::UWide;
    constexpr auto limit = UWide{weighted_cap} * weighted_cap * weight_units * weight_units *
                           magnitude_units * magnitude_units;
    const auto* v = diagonals + width * width * rows;
    bool fit = true;
    for (unsigned replica = 0; replica < orbit; replica += period) {
        for (unsigned feature = 0; feature < features; ++feature) {
            const auto destination = 8 * feature + 1;
            for (unsigned row = 0; row < rows; ++row) {
                UWide sum = 0;
                auto exponent = slot_exponent(replica + stride * destination + row);
                for (unsigned offset = 0; offset < width; ++offset) {
                    const auto source = (destination + offset) % width;
                    if (source < hidden) {
                        // Undo the dense evaluator's final giant-step rotation
                        // to locate the coefficient in the serialized diagonal.
                        const auto wire = (destination + (offset / 8) * 8) % width;
                        const auto vw = static_cast<int>(v[(offset * width + wire) * rows + row] * 1024);
                        const auto gw = static_cast<int>(gamma[stride * source + row] * 128);
                        const auto term = uint64_t(std::abs(vw * gw)) * magnitudes[exponent / 2];
                        sum += UWide{term} * term;
                    }
                    exponent = (exponent * 625) % (2 * degree);  // 5**stride
                }
                fit &= sum <= limit;
            }
        }
    }
    return fit;
}

struct Workspace {
    std::array<int64_t, degree> real, imag;

    void clear() noexcept {
        wipe(reinterpret_cast<volatile unsigned char*>(real.data()), sizeof(real));
        wipe(reinterpret_cast<volatile unsigned char*>(imag.data()), sizeof(imag));
    }

    template <class Limb>
    static void read_coefficients(const Limb& limb, int64_t* output) {
        const auto q = limb.GetModulus().ConvertToInt();
        for (unsigned i = 0; i < degree; ++i) {
            const auto word = limb[i].ConvertToInt();
            require(word < q, "noncanonical Q54 RMS rounding residue");
            output[i] = static_cast<int64_t>(word);
        }
        odd::detail::inverse_odd_ntt(output, {degree, q, limb.GetRootOfUnity().ConvertToInt(),
                                             odd::Layout::BitReversedOddEvaluation});
    }

    bool bounds(bool weighted, uint64_t divisor, unsigned rows, const double* gamma, const double* diagonals) {
        using odd::detail::UWide;
        for (unsigned i = 0; i < degree; ++i) {
            real[i] = odd::detail::center_scale(real[i], divisor, 1);
            imag[i] = 0;
        }
        const auto error = odd::detail::positive_odd_transform(real.data(), imag.data(), degree);
        UWide maximum = 0;
        for (unsigned root = 0; root < degree; root += 2) {
            const auto mate = degree - 1 - root;
            const auto square = std::max(odd::detail::square_norm(real[root], imag[root]),
                                         odd::detail::square_norm(real[mate], imag[mate]));
            maximum = std::max(maximum, square);
            if (weighted)
                real[root] = static_cast<int64_t>(magnitude_upper(square, error));
        }
        const bool root_fit = odd::detail::enclose(maximum, error).verdict() == odd::Verdict::Fit;
        return weighted ? weighted_fit(real.data(), rows, gamma, diagonals) && root_fit : root_fit;
    }
};

static_assert(sizeof(Workspace) == odd::payload_bytes);

}  // namespace detail

// The caller owns the admitted plan and supplies its immutable gamma
// and QKV diagonals for the current phase. The synchronous provider hook
// borrows the exact in-place operand immediately before and after ModReduce,
// before its final scale reset. No ciphertext/coefficient handle is returned.
class Audit {
public:
    Audit(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context, std::string_view key_tag,
          Profile profile = Profile::LegacyDelayed)
        : context_(context), tag_(key_tag), profile_(profile), schedule_(detail::schedule_for(profile)) {
        using namespace detail;
        static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                      std::numeric_limits<double>::digits == 53 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
#if defined(WITH_REDUCED_NOISE)
        require(false, "Q54 RMS rounding requires the unreduced-noise stock profile");
#endif
        require(context_ && !tag_.empty() && std::fegetround() == FE_TONEAREST,
                "wrong Q54 RMS rounding context, epoch or floating point profile");
        params_ = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context_->GetCryptoParameters());
        require(params_ && params_->GetElementParams() && params_->GetScalingTechnique() == FLEXIBLEAUTO &&
                    params_->GetCompositeDegree() == 1 && context_->GetRingDimension() == degree,
                "wrong Q54 RMS rounding CKKS parameters");
        const auto& basis = params_->GetElementParams()->GetParams();
        require(basis.size() == towers, "wrong Q54 RMS rounding basis extent");
        std::array<std::array<uint64_t, 2>, towers> basis_words{};
        for (unsigned i = 0; i < towers; ++i) {
            require(bool(basis[i]), "missing Q54 RMS rounding basis limb");
            basis_words[i] = {basis[i]->GetModulus().ConvertToInt(), basis[i]->GetRootOfUnity().ConvertToInt()};
        }
        const auto pin = profile_ == Profile::GeneratedK4Compact48 ? compact_basis_pin : basis_pin;
        require(matches(digest(basis_words.data(), sizeof(basis_words)), pin),
                "wrong Q54 RMS rounding ordered basis");
        for (unsigned n = 46; n <= towers; ++n) {
            const auto a = scale(n);
            require(params_->GetScalingFactorReal(towers - n) == a &&
                        params_->GetScalingFactorRealBig(towers - n) == a * a &&
                        params_->GetModReduceFactor(n - 1) == static_cast<double>(basis_words[n - 1][0]),
                    "wrong Q54 RMS rounding scale profile");
        }
        workspace_ = std::make_unique<Workspace>();
    }

    void begin_phase(unsigned phase, const std::vector<double>& gamma, const std::vector<double>& diagonals) {
        using namespace detail;
        require(!failed_ && !gamma_ && !owner_ && phase == phase_ && phase < phase_rows.size(),
                "wrong Q54 RMS rounding phase order");
        require(gamma.size() == period && diagonals.size() == 2 * width * width * phase_rows[phase],
                "wrong Q54 RMS rounding gamma or V route extent");
        // The trained parser binds the actual weights to the supervisor's
        // checked payload. K4 observes root suprema without using those weights.
        if (profile_ != Profile::TrainedK4) {
            require(pinned_gamma(phase, gamma) &&
                        matches(digest(diagonals.data(), diagonals.size() * sizeof(double)), diagonal_pins[phase]),
                    "wrong Q54 RMS rounding gamma or V route");
        }
        gamma_ = gamma.data();
        diagonals_ = diagonals.data();
    }

    ~Audit() { clear_pending(); }

    Profile profile() const noexcept { return profile_; }

    void require_phase(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context, std::string_view tag,
                       unsigned phase, const std::vector<double>& gamma) const {
        detail::require(!failed_ && next_ == 0 && !owner_ && gamma_ && diagonals_ &&
                            context == context_ && tag == tag_ && phase == phase_ && gamma.data() == gamma_,
                        "wrong Q54 RMS rounding bound phase");
    }

    // Legacy left/output callback; callers observing a right alignment use observe.
    void operator()(uint32_t phase, uint32_t ssa, bool left_edge, uint32_t source_ssa, bool before,
                    const lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>& value) {
        observe(phase, ssa, left_edge ? Edge::Left : Edge::Output, source_ssa, before, value);
    }

    void observe(unsigned phase, unsigned ssa, Edge edge, unsigned source_ssa, bool before,
                 const lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>& value) {
        using namespace detail;
        try {
            require(!failed_ && gamma_ && phase == phase_ && next_ < schedule_.size &&
                        (before ? !owner_ : owner_ == &value),
                     "extra, missing or substituted Q54 RMS rounding operand");
            const auto& site = schedule_.sites[next_];
            require(site.ssa == ssa && site.edge == edge && site.owner() == source_ssa,
                    "wrong Q54 RMS rounding site order");
            const auto a = scale(site.source);
            const auto metadata_scale = a * a;
            const auto divisor = params_->GetElementParams()->GetParams()[site.target]->GetModulus().ConvertToInt();
            if (before)
                capture(value, site, divisor, metadata_scale);
            else
                verify(value, site, divisor, metadata_scale);
        } catch (...) {
            failed_ = true;
            clear_pending();
            throw;
        }
    }

    void finish_phase() {
        detail::require(!failed_ && gamma_ && !owner_ && next_ == schedule_.size,
                        "incomplete Q54 RMS rounding phase");
        gamma_ = diagonals_ = nullptr;
        next_ = 0;
        ++phase_;
    }

    void finish() const {
        detail::require(!failed_ && !gamma_ && !owner_ && phase_ == detail::phase_rows.size(),
                        "incomplete Q54 RMS rounding audit");
        detail::require(fits_, schedule_.weighted_v ? "Q54 RMS component rounding exceeded root or weighted V cap"
                                                   : "Q54 RMS component rounding exceeded root cap");
    }

private:
    using Value = lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>;

    double scale(unsigned n) const noexcept {
        return (profile_ == Profile::GeneratedK4Compact48 ? detail::compact_scales : detail::scales)[n - 46];
    }

    void clear_pending() noexcept {
        detail::wipe(reinterpret_cast<volatile unsigned char*>(expected_.data()), sizeof(expected_));
        owner_ = nullptr;
        for (auto& component : retained_)
            component.fill(nullptr);
    }

    void state(const Value& value, unsigned n, unsigned noise_degree, double metadata_scale) const {
        using namespace detail;
        require(value.GetCryptoContext() == context_ && std::string_view(value.GetKeyTag()) == tag_ &&
                    value.GetLevel() == towers - n && value.GetNoiseScaleDeg() == noise_degree &&
                    value.GetScalingFactor() == metadata_scale && value.GetSlots() == period &&
                    value.GetEncodingType() == CKKS_PACKED_ENCODING && value.GetElements().size() == 2,
                "wrong Q54 RMS rounding ciphertext metadata");
        const auto& basis = params_->GetElementParams()->GetParams();
        for (const auto& poly : value.GetElements()) {
            const auto& poly_params = poly.GetParams();
            require(poly_params && poly.GetRingDimension() == degree && poly.GetFormat() == Format::EVALUATION &&
                        poly.GetNumOfElements() == n && poly_params->GetParams().size() == n,
                    "wrong Q54 RMS rounding component layout");
            for (unsigned i = 0; i < n; ++i) {
                const auto& limb = poly.GetElementAtIndex(i);
                const auto& aggregate = poly_params->GetParams()[i];
                require(aggregate && limb.GetParams() && *aggregate == *basis[i] && *limb.GetParams() == *basis[i] &&
                            !limb.IsEmpty() && limb.GetLength() == degree && limb.GetFormat() == Format::EVALUATION &&
                            limb.GetValues().GetModulus() == basis[i]->GetModulus(),
                        "wrong Q54 RMS rounding ordered component basis");
            }
        }
    }

    struct Cleanup {
        detail::Workspace& workspace;
        ~Cleanup() { workspace.clear(); }
    };

    void capture(const Value& value, const detail::Site& site, uint64_t divisor, double metadata_scale) {
        using namespace detail;
        state(value, site.drop_input(), 2, metadata_scale);
        if (site.edge != Edge::Output) {
            const auto a = scale(site.source);
            const auto operand = params_->GetScalingFactorRealBig(towers - site.target - 1) / a / a;
            const volatile double product = operand * a;
            require(static_cast<uint64_t>(product + 0.5) == site.scalar &&
                        static_cast<uint64_t>(std::fma(operand, a, 0.5)) == site.scalar,
                    "wrong Q54 RMS rounding alignment scalar");
        }
        const auto inverse = odd::detail::power_mod(divisor, retained_prime - 2, retained_prime);
        require(odd::detail::mul_mod(divisor, inverse, retained_prime) == 1 && divisor < retained_prime,
                "wrong Q54 RMS rounding divisor inverse");

        auto& work = *workspace_;
        const Cleanup cleanup{work};
        for (unsigned component = 0; component < 2; ++component) {
            const auto& poly = value.GetElements()[component];
            for (unsigned i = 0; i < site.target; ++i)
                retained_[component][i] = backing(poly, i);
            work.read_coefficients(poly.GetElementAtIndex(site.target), work.real.data());
            work.read_coefficients(poly.GetElementAtIndex(0), work.imag.data());
            for (unsigned i = 0; i < degree; ++i)
                work.imag[i] = quotient_word(work.imag[i], centered_in_retained(work.real[i], divisor), inverse);
            expected_[component] = digest(work.imag.data(), sizeof(work.imag));
            fits_ &= work.bounds(schedule_.weighted_v && component == 1, divisor, phase_rows[phase_],
                                 gamma_, diagonals_);
        }
        owner_ = &value;
    }

    void verify(const Value& value, const detail::Site& site, uint64_t divisor, double metadata_scale) {
        using namespace detail;
        const auto divide_scale = metadata_scale / static_cast<double>(divisor);
        require(site.edge != Edge::Output || divide_scale == scale(site.target), "wrong Q54 RMS rounding product scale");
        state(value, site.target, 1, divide_scale);
        auto& work = *workspace_;
        const Cleanup cleanup{work};
        // Bind every retained limb's backing and each Q0 quotient to the
        // original in-place component. Q0 > divisor makes the centered
        // remainder unique. Digests never leave the observer.
        for (unsigned component = 0; component < 2; ++component) {
            const auto& poly = value.GetElements()[component];
            for (unsigned i = 0; i < site.target; ++i)
                require(retained_[component][i] == backing(poly, i), "substituted Q54 RMS rounding limb backing");
            work.read_coefficients(poly.GetElementAtIndex(0), work.real.data());
            require(digest(work.real.data(), sizeof(work.real)) == expected_[component],
                    "wrong Q54 RMS rounding retained component quotient");
        }
        clear_pending();
        ++next_;
    }

    static const void* backing(const lbcrypto::DCRTPoly& poly, unsigned i) {
        return std::addressof(poly.GetElementAtIndex(i).GetValues()[0]);
    }

    lbcrypto::CryptoContext<lbcrypto::DCRTPoly> context_;
    std::string tag_;
    const Profile profile_;
    const detail::Schedule schedule_;
    std::shared_ptr<lbcrypto::CryptoParametersCKKSRNS> params_;
    std::unique_ptr<detail::Workspace> workspace_;
    const double* gamma_ = nullptr;
    const double* diagonals_ = nullptr;
    const Value* owner_ = nullptr;
    std::array<std::array<const void*, detail::towers>, 2> retained_{};
    std::array<detail::Digest, 2> expected_{};
    unsigned phase_ = 0;
    std::size_t next_ = 0;
    bool failed_ = false;
    bool fits_ = true;
};

static_assert(sizeof(Audit) + sizeof(detail::sites) + sizeof(detail::generated_k4_sites) + sizeof(detail::scales) +
                  sizeof(detail::compact_k4_sites) + sizeof(detail::compact_scales) +
                  sizeof(detail::phase_rows) + sizeof(detail::gamma_pins) + sizeof(detail::diagonal_pins) +
                  sizeof(detail::odd::detail::dyadic) <
              detail::odd::overhead_budget);

}  // namespace pllm::openfhe::q54_rms_rounding
