#include "eval_key_ingress.h"
#include "pipe_admission.h"
#include "key_call_cursor.h"
#include "q54_projection.h"
#include "q54_rms_rounding.h"
#include "scheme/ckksrns/ckksrns-fhe.h"
#include "utils/prng/blake2.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach.h>
#include <sys/proc_info.h>
#endif

#if defined(PLLM_OPENFHE_Q54_K4_OPENMP)
#if !defined(PLLM_OPENFHE_Q54_K4_PRE64) || defined(PLLM_OPENFHE_Q54_DELAYED_ATTENTION) || \
    !defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) || !defined(WITH_OPENMP) || \
    !defined(_OPENMP) || !defined(PARALLEL) || defined(WITH_REDUCED_NOISE)
#error "K4 OpenMP requires K4 PRE64 alone with macOS, OpenMP and unreduced noise"
#endif
#elif defined(PLLM_OPENFHE_Q54_DELAYED_ATTENTION) || defined(PLLM_OPENFHE_Q54_K4_PRE64)
#if !defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) || defined(WITH_OPENMP) || \
    defined(_OPENMP) || defined(PARALLEL) || defined(WITH_REDUCED_NOISE)
#error "Private generated Q54 delayed roles require macOS and serial, unreduced-noise OpenFHE"
#endif
#endif

namespace {

using namespace lbcrypto;
using Context = CryptoContextImpl<DCRTPoly>;
using AutomorphismKeys = std::map<uint32_t, EvalKey<DCRTPoly>>;

static_assert(NATIVEINT == 64);
static_assert(PARTIAL_SUM_RADIX == 4);
static_assert(sizeof(double) == sizeof(uint64_t));
constexpr std::size_t residual_slots = 4096;
constexpr std::size_t residual_phases = 2;
constexpr std::size_t two_decode_phases = 3;
constexpr uint32_t refresh_ring = 65536;
constexpr uint32_t refresh_slots = 4096;
constexpr uint32_t refresh_smoke_ring = 4096;
constexpr uint32_t refresh_smoke_slots = 256;
const std::vector<uint32_t> refresh_budget = {3, 3};

struct RefreshProfile {
    ScalingTechnique scaling;
    uint32_t first_modulus;
    uint32_t scale_modulus;
    uint32_t digits;
    std::size_t qp_limbs;
};

constexpr RefreshProfile baseline_refresh{FIXEDMANUAL, 48, 40, 2, 34};
constexpr RefreshProfile precision_refresh{FLEXIBLEAUTO, 58, 57, 5, 30};

const RefreshProfile& refresh_profile(bool precision) {
    return precision ? precision_refresh : baseline_refresh;
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_no_evaluation_keys() {
    require(Context::GetAllEvalAutomorphismKeys().empty() && Context::GetAllEvalMultKeys().empty(),
            "unexpected evaluation-key registry entries");
}

EvalKey<DCRTPoly> generate_automorphism_key(const PrivateKey<DCRTPoly>& secret, uint32_t index) {
    const auto context = secret->GetCryptoContext();
    auto one_key = context->GetScheme()->EvalAutomorphismKeyGen(secret, {index});
    require(one_key->size() == 1, "expected exactly one generated automorphism key");
    return std::move(one_key->at(index));
}

std::string export_key(const EvalKey<DCRTPoly>& key) {
    std::ostringstream record(std::ios::binary);
    pllm::openfhe::write_eval_key(record, key);
    return std::move(record).str();
}

EvalKey<DCRTPoly> import_key(
    std::string bytes, const CryptoContext<DCRTPoly>& context, const std::string& tag) {
    std::istringstream record(std::move(bytes), std::ios::binary);
    return pllm::openfhe::read_eval_key(record, context, tag);
}

void check_refusal(std::string bytes, const CryptoContext<DCRTPoly>& context, const std::string& tag,
                   const char* expected) {
    try {
        import_key(std::move(bytes), context, tag);
    } catch (const std::invalid_argument& error) {
        require(std::string(error.what()) == expected, "wrong import refusal");
        return;
    }
    throw std::runtime_error("malformed evaluation key was accepted");
}

void check_stage_key_faults(const CryptoContext<DCRTPoly>& context, const PrivateKey<DCRTPoly>& secret);

void check_ingress(const double* slots, double* decoded) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(16384);
    params.SetBatchSize(8);
    params.SetMultiplicativeDepth(2);
    params.SetFirstModSize(45);
    params.SetScalingModSize(40);
    params.SetScalingTechnique(FIXEDMANUAL);
    params.SetKeySwitchTechnique(HYBRID);
    params.SetNumLargeDigits(2);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetCKKSDataType(COMPLEX);
    auto context = GenCryptoContext(params);
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    auto keys = context->KeyGen();
    const auto tag = keys.secretKey->GetKeyTag();
    const auto rotation_index = context->FindAutomorphismIndex(1);
    const auto conjugation_index = context->GetCyclotomicOrder() - 1;
    const std::vector<double> input(slots, slots + 8);
    auto encrypted = context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(input));
    std::vector<std::complex<double>> complex_input;
    for (const auto slot : input) {
        complex_input.emplace_back(slot, slot / 2);
    }
    auto encrypted_complex = context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(complex_input));
    const auto stage_key = [&](uint32_t index, ConstCiphertext<DCRTPoly> ciphertext,
                               Ciphertext<DCRTPoly>& control) {
        AutomorphismKeys single_key{{index, generate_automorphism_key(keys.secretKey, index)}};
        require_no_evaluation_keys();
        control = context->EvalAutomorphism(ciphertext, index, single_key);
        return export_key(single_key.at(index));
    };
    Ciphertext<DCRTPoly> control_rotated, control_conjugated;
    auto rotation_bytes = stage_key(rotation_index, encrypted, control_rotated);
    auto conjugation_bytes = stage_key(conjugation_index, encrypted_complex, control_conjugated);
    context->EvalMultKeyGen(keys.secretKey);
    auto control_squared = context->Rescale(context->EvalMult(control_rotated, control_rotated));
    auto mult_bytes = export_key(Context::GetEvalMultKeyVector(tag).at(0));
    const auto coefficient = Context::GetEvalMultKeyVector(tag).at(0)->GetBVector().back()
                                 .GetAllElements().back().GetValues().GetLength() - 1;
    const auto final_word = Context::GetEvalMultKeyVector(tag).at(0)->GetBVector().back()
                                .GetAllElements().back()[coefficient];
    Context::ClearEvalMultKeys(tag);

    auto malformed = mult_bytes;
    malformed.pop_back();
    check_refusal(std::move(malformed), context, tag, "short evaluation key record");
    malformed = mult_bytes + '\0';
    check_refusal(std::move(malformed), context, tag,
                  "evaluation key record did not end at the expected length");
    malformed = mult_bytes;
    malformed.replace(malformed.size() - 8, 8, 8, static_cast<char>(0xff));
    check_refusal(std::move(malformed), context, tag, "noncanonical evaluation key coefficient");
    require(Context::GetExistingEvalAutomorphismKeyIndices(tag).empty() &&
                Context::GetAllEvalMultKeys().count(tag) == 0,
            "rejected import published evaluation keys");

    auto mult = import_key(std::move(mult_bytes), context, tag);
    std::istringstream automorphisms(rotation_bytes + conjugation_bytes, std::ios::binary);
    auto rotation = pllm::openfhe::read_eval_key_record(automorphisms, context, tag);
    auto conjugation = pllm::openfhe::read_eval_key_record(automorphisms, context, tag);
    pllm::openfhe::require_end_of_key_stream(automorphisms);
    require(mult->GetBVector().back().GetAllElements().back()[coefficient] == final_word,
            "last key coefficient changed");
    auto map = std::make_shared<AutomorphismKeys>();
    map->emplace(rotation_index, std::move(rotation));
    map->emplace(conjugation_index, std::move(conjugation));
    Context::InsertEvalAutomorphismKey(std::move(map), tag);
    Context::InsertEvalMultKey({std::move(mult)}, tag);

    auto rotated = context->EvalRotate(encrypted, 1);
    auto squared = context->Rescale(context->EvalMult(rotated, rotated));
    require(squared->GetElements() == control_squared->GetElements() &&
                squared->GetLevel() == control_squared->GetLevel() &&
                squared->GetScalingFactor() == control_squared->GetScalingFactor(),
            "import changed the ciphertext");
    Plaintext output;
    require(context->Decrypt(keys.secretKey, squared, &output).isValid, "terminal decryption failed");
    const auto& actual = output->GetRealPackedValue();
    require(actual.size() == input.size(), "wrong output layout");

    auto conjugated = context->EvalAutomorphism(encrypted_complex, conjugation_index,
                                                Context::GetEvalAutomorphismKeyMap(tag));
    require(conjugated->GetElements() == control_conjugated->GetElements(),
            "import changed the conjugate ciphertext");
    require(context->Decrypt(keys.secretKey, conjugated, &output).isValid, "conjugate decryption failed");
    const auto& complex_output = output->GetCKKSPackedValue();
    require(complex_output.size() == complex_input.size(), "wrong complex output layout");
    for (std::size_t index = 0; index < complex_output.size(); ++index) {
        require(std::abs(complex_output[index] - std::conj(complex_input[index])) <= 1e-5,
                "conjugate differs from the complex slot oracle");
    }
    Context::ClearEvalMultKeys(tag);
    Context::ClearEvalAutomorphismKeys(tag);
    std::copy(actual.begin(), actual.end(), decoded);
    check_stage_key_faults(context, keys.secretKey);
}

CryptoContext<DCRTPoly> refresh_context(const RefreshProfile& profile, uint32_t ring = refresh_ring,
                                        uint32_t slots = refresh_slots,
                                        SecurityLevel security = HEStd_128_classic, uint32_t towers = 25) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(ring);
    params.SetBatchSize(slots);
    params.SetMultiplicativeDepth(towers - 1);
    params.SetFirstModSize(profile.first_modulus);
    params.SetScalingModSize(profile.scale_modulus);
    params.SetScalingTechnique(profile.scaling);
    params.SetKeySwitchTechnique(HYBRID);
    params.SetNumLargeDigits(profile.digits);
    params.SetSecurityLevel(security);
    params.SetSecretKeyDist(UNIFORM_TERNARY);
    auto context = GenCryptoContext(params);
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    require(context->GetRingDimension() == ring && crypto->GetNumPartQ() == profile.digits &&
                crypto->GetElementParams()->GetParams().size() == towers &&
                crypto->GetParamsQP()->GetParams().size() == profile.qp_limbs,
            "unexpected refresh basis shape");
    return context;
}

uint32_t copy_public_basis(const CryptoContext<DCRTPoly>& context, uint64_t* limbs) {
    require_no_evaluation_keys();
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& qp = crypto->GetParamsQP();
    size_t index = 0;
    for (const auto& limb : qp->GetParams()) {
        limbs[index++] = limb->GetModulus().ConvertToInt();
        limbs[index++] = limb->GetRootOfUnity().ConvertToInt();
    }
    return qp->GetModulus().GetMSB();
}

constexpr uint32_t composed_ring = 131072;
constexpr uint32_t composed_towers = 36;
constexpr RefreshProfile composed_profile{FLEXIBLEAUTO, 60, 57, 2, 54};
constexpr RefreshProfile continuation_profile{FLEXIBLEAUTO, 60, 43, 2, 73};
constexpr RefreshProfile continuation_extra_tower_profile{FLEXIBLEAUTO, 60, 42, 2, 74};
constexpr RefreshProfile q54_precision48_profile{FLEXIBLEAUTO, 60, 48, 3, 69};

CryptoContext<DCRTPoly> prepare_refresh_context(bool precision, bool reduced = false, bool bootstrap = true,
                                                bool composed = false, bool continuation = false,
                                                bool post_mlp = false,
                                                const RefreshProfile& tail_profile = continuation_extra_tower_profile) {
    auto context = post_mlp
        ? refresh_context(tail_profile, composed_ring, refresh_slots, HEStd_128_classic, 54)
        : continuation
        ? refresh_context(continuation_profile, composed_ring, refresh_slots, HEStd_128_classic, 53)
        : composed
        ? refresh_context(composed_profile, composed_ring, refresh_slots, HEStd_128_classic, composed_towers)
        : (reduced ? refresh_context(refresh_profile(precision), refresh_smoke_ring, refresh_smoke_slots, HEStd_NotSet)
                   : refresh_context(refresh_profile(precision)));
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    if (bootstrap) {
        require(FHECKKSRNS::GetBootstrapDepth(refresh_budget, UNIFORM_TERNARY) == 20, "unexpected bootstrap depth");
        context->Enable(FHE);
        context->EvalBootstrapSetup(refresh_budget, {4, 4}, reduced ? refresh_smoke_slots : refresh_slots, 0, false);
    }
    require_no_evaluation_keys();
    return context;
}

std::vector<uint32_t> refresh_key_indices(const CryptoContext<DCRTPoly>& context, std::size_t count) {
    const auto plan = context->GetScheme()->EvalBootstrapKeyMapIndices(context, refresh_slots);
    require(plan.size() == count, "unexpected refresh key map size");
    return plan;
}

void inspect_refresh_plan(uint32_t* indices, std::size_t count, bool precision) {
    const auto plan = refresh_key_indices(prepare_refresh_context(precision), count);
    std::copy(plan.begin(), plan.end(), indices);
}

void check_refresh_public_setup(bool precision) {
    const auto context = prepare_refresh_context(precision);
    context->EvalBootstrapPrecompute(refresh_slots);
    require_no_evaluation_keys();
}

void write_refresh_keys(std::ostream& sink, const PrivateKey<DCRTPoly>& secret,
                        const std::vector<uint32_t>& indices, bool staged = false) {
    const auto write = [&](const EvalKey<DCRTPoly>& key, uint32_t id) {
        if (staged) {
            pllm::openfhe::KeySpool::write(sink, key, id, secret->GetKeyTag());
        } else {
            pllm::openfhe::write_eval_key(sink, key);
        }
    };
    for (const auto index : indices) {
        write(generate_automorphism_key(secret, index), index);
        require_no_evaluation_keys();
    }
    write(secret->GetCryptoContext()->GetScheme()->EvalMultKeyGen(secret), 0);
    require_no_evaluation_keys();
}

void stream_refresh_keys(std::ostream& sink, std::size_t expected_automorphisms, bool precision) {
    const auto context = prepare_refresh_context(precision);
    write_refresh_keys(sink, context->KeyGen().secretKey, refresh_key_indices(context, expected_automorphisms));
}

struct RefreshKeys {
    std::shared_ptr<AutomorphismKeys> rotations = std::make_shared<AutomorphismKeys>();
    EvalKey<DCRTPoly> mult;
};

RefreshKeys read_refresh_keys(std::istream& stream, const CryptoContext<DCRTPoly>& context,
                             const std::vector<uint32_t>& indices, const std::string& tag) {
    RefreshKeys keys;
    for (const auto index : indices) {
        keys.rotations->emplace(index, pllm::openfhe::read_eval_key_record(stream, context, tag));
    }
    keys.mult = pllm::openfhe::read_eval_key_record(stream, context, tag);
    return keys;
}

void check_refresh_key_import(std::istream& stream, std::size_t expected_automorphisms, bool precision) {
    const auto context = prepare_refresh_context(precision);
    const auto indices = refresh_key_indices(context, expected_automorphisms);
    context->EvalBootstrapPrecompute(refresh_slots);
    const auto keys = read_refresh_keys(stream, context, indices, "pllm-openfhe-refresh-import-v1");
    pllm::openfhe::require_end_of_key_stream(stream);
    require(keys.rotations->size() == expected_automorphisms && keys.mult, "incomplete refresh key import");
    require_no_evaluation_keys();
}

uint32_t ciphertext_towers(ConstCiphertext<DCRTPoly> ciphertext) {
    return ciphertext->GetElements().front().GetNumOfElements();
}

Ciphertext<DCRTPoly> refresh_ciphertext(const CryptoContext<DCRTPoly>& context,
                                       ConstCiphertext<DCRTPoly> depleted, bool correct_error) {
    require(ciphertext_towers(depleted) == 2 && depleted->GetNoiseScaleDeg() == 1,
            "refresh requires a two-tower input with nominal scale degree");
    // Use six correction bits conservatively for the full-size precision arm.
    // The correction evaluates the encrypted error without client readout.
    auto refreshed = correct_error ? context->EvalBootstrap(depleted, 2, 6) : context->EvalBootstrap(depleted);
    require(ciphertext_towers(refreshed) > ciphertext_towers(depleted), "refresh did not restore depth");
    if (refreshed->GetNoiseScaleDeg() == 2) {
        context->GetScheme()->ModReduceInternalInPlace(refreshed, 1);
    }
    require(ciphertext_towers(refreshed) >= 3 && refreshed->GetNoiseScaleDeg() == 1,
            "refreshed ciphertext cannot support the continuation");
    return refreshed;
}

Ciphertext<DCRTPoly> square_rescaled(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> refreshed) {
    auto squared = context->EvalSquare(refreshed);
    context->GetScheme()->ModReduceInternalInPlace(squared, 1);
    require(ciphertext_towers(squared) >= 2 && squared->GetNoiseScaleDeg() == 1,
            "square and rescale did not preserve another level");
    return squared;
}

Ciphertext<DCRTPoly> refresh_then_square(const CryptoContext<DCRTPoly>& context,
                                         ConstCiphertext<DCRTPoly> depleted, bool correct_error = false) {
    return square_rescaled(context, refresh_ciphertext(context, depleted, correct_error));
}

uint32_t check_refresh_smoke(const double* slots, double* decoded, bool precision) {
    // Synthetic arithmetic-only control. This reduced ring is not secure
    // for the pinned chain. It cannot be selected for Qwen.
    const auto context =
        refresh_context(refresh_profile(precision), refresh_smoke_ring, refresh_smoke_slots, HEStd_NotSet);
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(FHE);
    require_no_evaluation_keys();
    context->EvalBootstrapSetup(refresh_budget, {4, 4}, refresh_smoke_slots);
    const auto keys = context->KeyGen();
    const auto tag = keys.secretKey->GetKeyTag();
    context->EvalBootstrapKeyGen(keys.secretKey, refresh_smoke_slots);
    context->EvalMultKeyGen(keys.secretKey);
    const std::vector<double> input(slots, slots + refresh_smoke_slots);
    const auto two_tower_level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - 2;
    const auto encrypted = context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(input, 1, two_tower_level));
    Plaintext output;
    const auto squared = refresh_then_square(context, encrypted);
    require(context->Decrypt(keys.secretKey, squared, &output).isValid, "refresh smoke terminal decryption failed");
    const auto actual = output->GetRealPackedValue();
    require(actual.size() == input.size(), "refresh smoke returned the wrong slot count");
    Context::ClearEvalMultKeys(tag);
    Context::ClearEvalAutomorphismKeys(tag);
    std::copy(actual.begin(), actual.end(), decoded);
    return ciphertext_towers(squared);
}

void require_refresh_memory_limit(bool evaluator, bool reduced) {
    if (reduced) {
        return;
    }
#if defined(__linux__)
    const rlim_t cap = (evaluator ? 7ULL : 1ULL) << 30;
    rlimit memory{};
    require(getrlimit(RLIMIT_AS, &memory) == 0 && memory.rlim_cur <= cap && memory.rlim_max <= cap,
            "Qwen refresh requires an inherited hard address-space limit (client 1 GiB, evaluator 7 GiB)");
#elif defined(__APPLE__)
    // The native macOS driver uses sampled host and RSS admission.
    (void)evaluator;
#else
    throw std::runtime_error("full-size refresh requires the macOS or Linux driver");
#endif
}

const std::string refresh_pipe_tag("pllm-openfhe-local-refresh-v1");

std::vector<uint32_t> refresh_role_indices(const CryptoContext<DCRTPoly>& context, uint32_t slots, bool reduced,
                                           int32_t projection_rotation) {
    auto indices = context->GetScheme()->EvalBootstrapKeyMapIndices(context, slots);
    require(!indices.empty() && (reduced || indices.size() == 18), "unexpected refresh role key map");
    if (projection_rotation != 0) {
        require(projection_rotation > 0 && static_cast<uint32_t>(projection_rotation) < slots,
                "projection rotation is outside the packed slots");
        const auto index = context->FindAutomorphismIndex(projection_rotation);
        require(std::find(indices.begin(), indices.end(), index) != indices.end(),
                "projection rotation requires a key outside the admitted refresh plan");
    }
    return indices;
}

std::shared_ptr<DCRTPoly::Params> ciphertext_basis(const CryptoContext<DCRTPoly>& context, uint32_t towers) {
    const auto& q = context->GetCryptoParameters()->GetElementParams();
    return std::make_shared<DCRTPoly::Params>(q->GetCyclotomicOrder(), q->GetParamPartition(0, towers - 1));
}

void write_f64(std::ostream& wire, double value) {
    uint64_t word;
    std::memcpy(&word, &value, sizeof(word));
    for (unsigned byte = 0; byte < 8; ++byte) {
        wire.put(static_cast<char>(word >> (8 * byte)));
    }
}

double read_f64(std::istream& wire, const char* short_record) {
    uint64_t word = 0;
    for (unsigned byte = 0; byte < 8; ++byte) {
        const auto value = wire.get();
        require(value != std::char_traits<char>::eof(), short_record);
        word |= uint64_t{static_cast<unsigned char>(value)} << (8 * byte);
    }
    double value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

constexpr uint32_t entry_towers = 2;

// The trusted local pipes have fixed request count, bases and shapes.
// Encode only scale and RNS coefficients: no deserialized context or length.
double nominal_scale(const CryptoContext<DCRTPoly>& context, uint32_t level) {
    return std::static_pointer_cast<CryptoParametersCKKSRNS>(
        context->GetCryptoParameters())->GetScalingFactorReal(level);
}

void check_continuation_scales(const CryptoContext<DCRTPoly>& context, uint32_t bits) {
    const auto params = context->GetCryptoParameters()->GetElementParams();
    const auto& basis = params->GetParams();
    const auto scale_limit = std::ldexp(1.0, bits);
    for (uint32_t level = 0; level + 1 < basis.size(); ++level) {
        const auto nominal = nominal_scale(context, level);
        require(std::abs(nominal / scale_limit - 1) < 1e-4, "unexpected continuation scale schedule");
        if (level + 2 < basis.size()) {
            const auto modulus = basis[basis.size() - 1 - level]->GetModulus().ConvertToInt();
            const auto rescaled = nominal * nominal / static_cast<double>(modulus);
            require(std::abs(rescaled / nominal_scale(context, level + 1) - 1) < 1e-12,
                    "continuation scale schedule disagrees with the dropped prime");
        }
    }
}

void report_continuation_peak(const char* phase) {
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read continuation role peak RSS");
#if defined(__APPLE__)
    const auto bytes = uint64_t{1} * usage.ru_maxrss;
#else
    const auto bytes = uint64_t{1024} * usage.ru_maxrss;
#endif
    std::cerr << "CKKS continuation: " << phase << " peak_rss_bytes=" << bytes << '\n';
}

void report_key_transition_memory(const char* point) {
    report_continuation_peak(point);
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count)
            == KERN_SUCCESS) {
        std::cerr << "CKKS continuation: point=" << point << " resident_bytes=" << info.resident_size << '\n';
    }
#endif
}

enum class KeyStage : unsigned { Norm, Qkv, Repack, Attention, Mlp, Count };
enum class RotationBasis { Standard, Composed, Compact };

constexpr const RefreshProfile& q54_profile(RotationBasis basis) {
    return basis == RotationBasis::Compact ? q54_precision48_profile : continuation_extra_tower_profile;
}

constexpr unsigned physical_rotation_count(unsigned rotation, bool continuation,
                                           RotationBasis basis = RotationBasis::Standard) {
    if (!continuation) return 1;
    if (rotation == 16) return 4;
    if (basis != RotationBasis::Standard) {
        if (rotation == 64 || rotation == 512) return 2;
        if (rotation == 1024) return 4;
        if (rotation == 2048 && basis == RotationBasis::Compact) return 8;
    }
    return rotation == 1024 ? 2 : 1;
}

constexpr int32_t physical_shift(int32_t rotation, RotationBasis basis) {
    return rotation <= 0 ? rotation : rotation / static_cast<int32_t>(physical_rotation_count(rotation, true, basis));
}

constexpr uint32_t q54_attention_index = 625;
constexpr std::array<int32_t, 5> q54_attention_shifts{4, 32, 64, 256, 512};

std::set<uint32_t> continuation_stage_keys(const CryptoContext<DCRTPoly>& context, KeyStage stage,
                                           RotationBasis basis) {
    std::set<uint32_t> desired;
    const auto add = [&](const auto& rotations) {
        for (const auto rotation : rotations) {
            desired.insert(context->FindAutomorphismIndex(physical_shift(rotation, basis)));
        }
    };
    switch (stage) {
        case KeyStage::Norm: add(std::array{4, 32, 64, 256, 512, 2048}); break;
        case KeyStage::Qkv: add(pllm::openfhe::q54_projection::dense_rotations); break;
        case KeyStage::Repack: add(pllm::openfhe::q54_projection::repack_rotations); break;
        case KeyStage::Attention: add(q54_attention_shifts); break;
        case KeyStage::Mlp: add(std::array{32, 64, 256, 512, 2048}); break;
        default: throw std::invalid_argument("invalid continuation evaluation key stage");
    }
    if (stage == KeyStage::Norm || stage == KeyStage::Attention || stage == KeyStage::Mlp) {
        desired.insert(0);
    }
    return desired;
}

class GeneratedQ54Evaluator;
class Q54ModeledAttention;
class OwnedProbeFd {
public:
    explicit OwnedProbeFd(int fd) noexcept : fd_(fd) {}
    OwnedProbeFd(const OwnedProbeFd&) = delete;
    OwnedProbeFd& operator=(const OwnedProbeFd&) = delete;
    ~OwnedProbeFd() noexcept {
        if (fd_ >= 0) {
            close(fd_);
        }
    }

    int get() const { return fd_; }
    void close_checked(const char* error) {
        require(close(std::exchange(fd_, -1)) == 0, error);
    }

private:
    int fd_;
};

// Keep only the address and weak owner identity. Checking either alone
// would admit an alias or a replacement at the same address.
template <typename T>
class WeakOwnerWitness {
public:
    void record(const std::shared_ptr<T>& owner) {
        address_ = owner.get();
        owner_ = owner;
    }

    bool matches(const std::shared_ptr<T>& owner, long expected_owners) const {
        return owner && owner.get() == address_ && owner.use_count() == expected_owners &&
               !owner_.owner_before(owner) && !owner.owner_before(owner_);
    }

    void clear() noexcept {
        address_ = nullptr;
        owner_.reset();
    }

private:
    const T* address_ = nullptr;
    std::weak_ptr<T> owner_;
};

using AttentionRotationWitnesses = std::map<uint32_t, WeakOwnerWitness<EvalKey<DCRTPoly>::element_type>>;

void require_spooled_attention_rotation(const AutomorphismKeys& registered, const AttentionRotationWitnesses& loaded,
                                        const CryptoContext<DCRTPoly>& context, const std::string& tag, uint32_t index) {
    const auto rotation = registered.find(index);
    const auto witness = loaded.find(index);
    require(rotation != registered.end() && witness != loaded.end() && witness->second.matches(rotation->second, 1) &&
                rotation->second->GetCryptoContext() == context && rotation->second->GetKeyTag() == tag,
            "wrong continuation Attention key identity");
}

class ContinuationKeys {
public:
    ContinuationKeys(std::istream& request, const CryptoContext<DCRTPoly>& context,
                     const std::vector<uint32_t>& indices, unsigned post_mlp_phases = 0,
                     const std::string& expected_epoch = {},
                     std::optional<pllm::openfhe::KeyCallCursor> calls = {},
                     RotationBasis basis = RotationBasis::Standard)
        : post_mlp_phases_(post_mlp_phases), basis_(basis), calls_(std::move(calls)), context_(context),
          spool_(request, context, indices, checked_epoch(calls_.has_value(), expected_epoch)) {
        require_no_evaluation_keys();
        std::cerr << "CKKS continuation: eval_key_spool_written_bytes=" << spool_.written_bytes()
                  << " spool_seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - opened_).count() << '\n';
    }

    ~ContinuationKeys() {
        Context::ClearEvalAutomorphismKeys(tag());
        Context::ClearEvalMultKeys(tag());
    }

    const std::string& tag() const { return spool_.epoch(); }
    RotationBasis rotation_basis() const { return basis_; }

    const EvalKey<DCRTPoly>& borrow_attention_relin(const CryptoContext<DCRTPoly>& context, unsigned phase) const {
        require_loaded_attention_keys(context, phase);
        return Context::GetEvalMultKeyVector(tag()).front();
    }

    const EvalKey<DCRTPoly>& borrow_attention_rotation(const CryptoContext<DCRTPoly>& context,
                                                       unsigned phase, int32_t shift) const {
        require(physical_shift(shift, basis_) == shift &&
                    std::find(q54_attention_shifts.begin(), q54_attention_shifts.end(), shift) !=
                    q54_attention_shifts.end(), "wrong Q54 modeled attention physical shift");
        require_loaded_attention_keys(context, phase);
        return rotations_->at(context->FindAutomorphismIndex(shift));
    }

    template <std::size_t Count>
    void require_projection_keys(const CryptoContext<DCRTPoly>& context, uint32_t phase, KeyStage stage,
                                 const std::array<int32_t, Count>& expected) const {
        constexpr auto stages = static_cast<unsigned>(KeyStage::Count);
        require(!post_mlp_phases_ && !calls_ && !replacement_failed_ && context == context_ &&
                    phase < two_decode_phases && (stage == KeyStage::Qkv || stage == KeyStage::Repack) &&
                    next_ == phase * stages + static_cast<unsigned>(stage) + 1,
                "wrong Q54 projection key stage");
        const auto& registry = Context::GetAllEvalAutomorphismKeys();
        const auto registered = registry.find(tag());
        require(Context::GetAllEvalMultKeys().empty() && registry.size() == 1 && registered != registry.end() &&
                    registered->second == rotations_ && rotations_->size() == Count && installed_.size() == Count,
                "wrong Q54 projection rotation registry");
        for (const auto rotation : expected) {
            const auto index = context->FindAutomorphismIndex(physical_shift(rotation, basis_));
            const auto key = rotations_->find(index);
            require(installed_.count(index) && key != rotations_->end() && key->second &&
                        key->second->GetCryptoContext() == context && key->second->GetKeyTag() == tag(),
                    "wrong Q54 projection rotation key");
        }
    }

    void require_prefill_attention_rotation(const CryptoContext<DCRTPoly>& context, uint32_t index) const {
        require(!post_mlp_phases_ && next_ == static_cast<unsigned>(KeyStage::Attention) + 1 &&
                    context == context_ && installed_.count(index) &&
                    Context::GetEvalAutomorphismKeyMapPtr(tag()) == rotations_,
                "wrong Q54 parity Attention key owner");
        const auto& key = rotations_->at(index);
        require(key && key->GetCryptoContext() == context && key->GetKeyTag() == tag(),
                "wrong Q54 parity rotation key");
    }


    void consume(uint16_t phase, uint16_t op, uint16_t record, uint16_t substep, uint32_t rotation) {
        require(calls_.has_value(), "physical call requires bound profile");
        try {
            calls_->consume({phase, op, record, substep, rotation ? context_->FindAutomorphismIndex(rotation) : 0u},
                           [this](const auto& desired) { replace(desired); });
        } catch (...) {
            abort_bound_keys();
            throw;
        }
    }

    std::size_t consumed() const { return calls_->consumed(); }

    void enter(KeyStage stage) {
        attention_phase_.reset();
        constexpr auto stages = static_cast<unsigned>(KeyStage::Count);
        require(!calls_, "bound profile requires physical key calls");
        require(post_mlp_phases_ ? next_ < post_mlp_phases_ && stage == KeyStage::Mlp
                          : next_ < stages * two_decode_phases && next_ % stages == static_cast<unsigned>(stage),
                "continuation evaluation key stage out of order");
        const auto started = std::chrono::steady_clock::now();
        const auto desired = continuation_stage_keys(context_, stage, basis_);
        std::cerr << "CKKS continuation: phase=" << (post_mlp_phases_ ? next_ : next_ / stages)
                  << " key_stage=" << static_cast<unsigned>(stage) << '\n';
        replace(desired);
        if (!post_mlp_phases_ && stage == KeyStage::Attention) {
            attention_phase_ = next_ / stages;
        }
        ++next_;
    }

    void finish() {
        attention_phase_.reset();
        require(!replacement_failed_, "failed key replacement cannot publish");
        if (calls_) {
            calls_->finish();
        } else {
            require(next_ == (post_mlp_phases_ ? post_mlp_phases_ : static_cast<unsigned>(KeyStage::Count) * two_decode_phases),
                    "unfinished continuation key stages");
        }
        retire_except({});
        require_no_evaluation_keys();
        spool_.close();
        std::cerr << "CKKS continuation: eval_key_spool_read_bytes=" << spool_.read_bytes()
                  << " eval_key_spool_reload_bytes=" << spool_.reload_bytes() << '\n';
    }

private:
    static const std::string& checked_epoch(bool bound, const std::string& epoch) {
        require(!bound || (epoch.size() == 32 && epoch.find_first_not_of("0123456789abcdef") == std::string::npos),
                "missing or invalid request key epoch");
        return epoch;
    }

    const unsigned post_mlp_phases_;
    const RotationBasis basis_;
    std::optional<pllm::openfhe::KeyCallCursor> calls_;
    bool replacement_failed_ = false;
    friend void check_stage_key_faults(const CryptoContext<DCRTPoly>&, const PrivateKey<DCRTPoly>&);
    friend class GeneratedQ54Evaluator;
    friend class Q54ModeledAttention;
#if defined(PLLM_OPENFHE_Q54_PARSER_TEST) && defined(PLLM_OPENFHE_Q54_ALLOCATIONS)
    friend struct Q54RegistryAllocationProbe;
#endif

    void require_attention_phase(const CryptoContext<DCRTPoly>& context, unsigned phase) const {
        constexpr auto stages = static_cast<unsigned>(KeyStage::Count);
        require(attention_phase_ == phase && phase < two_decode_phases &&
                    next_ == phase * stages + static_cast<unsigned>(KeyStage::Attention) + 1 && context == context_,
                "wrong continuation Attention key stage");
    }

    // These witnesses originate at spool load, never from the registry at use.
    void require_loaded_attention_keys(const CryptoContext<DCRTPoly>& context, unsigned phase) const {
        require_attention_phase(context, phase);
        require(context->FindAutomorphismIndex(4) == q54_attention_index &&
                    installed_.count(0) && installed_.count(q54_attention_index),
                "wrong continuation Attention key stage");
        const auto& mult = Context::GetAllEvalMultKeys();
        const auto& automorphism = Context::GetAllEvalAutomorphismKeys();
        const auto relin = mult.find(tag());
        const auto rotations = automorphism.find(tag());
        require(mult.size() == 1 && relin != mult.end() && relin->second.size() == 1 &&
                    automorphism.size() == 1 && rotations != automorphism.end(),
                "wrong continuation Attention key registry");
        // OpenFHE retains one map owner in its registry; this class retains
        // the other. Borrow the registry entry without incrementing its count.
        const auto& registered = rotations->second;
        require(registered.get() == rotations_.get() && !registered.owner_before(rotations_) &&
                    !rotations_.owner_before(registered) && registered.use_count() == 2,
                "wrong continuation Attention rotation map owner");
        const auto& relin_key = relin->second.front();
        require(loaded_relin_.matches(relin_key, 1) && relin_key->GetCryptoContext() == context &&
                    relin_key->GetKeyTag() == tag(),
                "wrong continuation Attention key identity");
        const auto count = std::count_if(q54_attention_shifts.begin(), q54_attention_shifts.end(),
            [&](int32_t shift) { return physical_shift(shift, basis_) == shift; });
        require(registered->size() == std::size_t(count) &&
                    installed_.size() == std::size_t(count) + 1 &&
                    loaded_attention_rotations_.size() == std::size_t(count),
                "wrong continuation Attention rotation key set");
        for (const auto shift : q54_attention_shifts) {
            if (physical_shift(shift, basis_) != shift) continue;
            const auto index = context->FindAutomorphismIndex(shift);
            require(installed_.count(index), "wrong continuation Attention rotation key set");
            require_spooled_attention_rotation(*registered, loaded_attention_rotations_, context, tag(), index);
        }
    }

    void abort_bound_keys() {
        if (replacement_failed_) {
            return;
        }
        replacement_failed_ = true;
        Context::ClearEvalMultKeys(tag());
        Context::ClearEvalAutomorphismKeys(tag());
        rotations_->clear();
        loaded_attention_rotations_.clear();
        loaded_relin_.clear();
        installed_.clear();
        spool_.close();
    }

    void replace(const std::set<uint32_t>& desired) {
        require(!replacement_failed_, "failed key replacement cannot resume");
        try {
            replace_registry(desired);
        } catch (...) {
            if (calls_) {
                abort_bound_keys();
            }
            throw;
        }
    }

    void replace_registry(const std::set<uint32_t>& desired) {
        report_key_transition_memory("evaluator before stage key retirement");
        const auto started = std::chrono::steady_clock::now();
        retire_except(desired);
        report_key_transition_memory("evaluator after stage key retirement");
        const auto read_before = spool_.read_bytes();
        const auto reload_before = spool_.reload_bytes();
        for (const auto id : desired) {
            if (installed_.count(id)) {
                continue;
            }
            auto key = spool_.load(id);
            if (id == 0) {
                loaded_relin_.record(key);
            } else if (std::any_of(q54_attention_shifts.begin(), q54_attention_shifts.end(), [&](int32_t shift) {
                           return id == context_->FindAutomorphismIndex(shift);
                       })) {
                loaded_attention_rotations_[id].record(key);
            }
            if (id == 0) {
                Context::InsertEvalMultKey({std::move(key)}, tag());
            } else if (rotations_->empty()) {
                rotations_->emplace(id, std::move(key));
                Context::InsertEvalAutomorphismKey(rotations_, tag());
            } else {
                rotations_->emplace(id, std::move(key));
            }
            installed_.insert(id);
        }
        std::set<uint32_t> actual;
        if (!rotations_->empty()) {
            const auto& registered = Context::GetEvalAutomorphismKeyMapPtr(tag());
            require(registered == rotations_ && Context::GetAllEvalAutomorphismKeys().size() == 1,
                    "unexpected continuation rotation registry owner");
            for (const auto& [id, key] : *registered) {
                require(key && key->GetKeyTag() == tag() && key->GetCryptoContext() == context_,
                        "continuation rotation key differs");
                actual.insert(id);
            }
        } else {
            require(Context::GetAllEvalAutomorphismKeys().empty(), "unexpected continuation rotation registry");
        }
        if (desired.count(0)) {
            const auto& mult = Context::GetEvalMultKeyVector(tag());
            require(Context::GetAllEvalMultKeys().size() == 1 && mult.size() == 1 && mult.front() &&
                        mult.front()->GetKeyTag() == tag() && mult.front()->GetCryptoContext() == context_,
                    "unexpected continuation relin registry");
            actual.insert(0);
        } else {
            require(Context::GetAllEvalMultKeys().empty(), "unexpected continuation relin key");
        }
        require(actual == desired && installed_ == desired, "continuation evaluation key set differs");
        std::cerr << "CKKS continuation: installed_keys=" << actual.size()
                  << " imports_bytes=" << spool_.read_bytes() - read_before
                  << " reload_bytes=" << spool_.reload_bytes() - reload_before
                  << " transition_seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
        report_key_transition_memory("evaluator after stage key import");
    }

    void retire_except(const std::set<uint32_t>& desired) {
        for (auto it = installed_.begin(); it != installed_.end();) {
            const auto id = *it;
            if (desired.count(id)) {
                ++it;
                continue;
            }
            std::weak_ptr<EvalKey<DCRTPoly>::element_type> retired;
            if (id == 0) {
                retired = Context::GetEvalMultKeyVector(tag()).at(0);
                Context::ClearEvalMultKeys(tag());
            } else {
                retired = rotations_->at(id);
                rotations_->erase(id);
                if (rotations_->empty()) {
                    Context::ClearEvalAutomorphismKeys(tag());
                }
            }
            require(retired.expired(), "continuation evaluation key owner survived retirement");
            if (id == 0) {
                loaded_relin_.clear();
            } else {
                loaded_attention_rotations_.erase(id);
            }
            it = installed_.erase(it);
        }
    }

    CryptoContext<DCRTPoly> context_;
    const std::chrono::steady_clock::time_point opened_ = std::chrono::steady_clock::now();
    pllm::openfhe::KeySpool spool_;
    std::shared_ptr<AutomorphismKeys> rotations_ = std::make_shared<AutomorphismKeys>();
    WeakOwnerWitness<EvalKey<DCRTPoly>::element_type> loaded_relin_;
    AttentionRotationWitnesses loaded_attention_rotations_;
    std::set<uint32_t> installed_;
    std::optional<unsigned> attention_phase_;
    unsigned next_ = 0;
};

void check_call_cursor_faults() {
    using pllm::openfhe::KeyCall;
    using pllm::openfhe::KeyCallCursor;
    const std::array<KeyCall, 4> calls{{{0, 1, 0, 0, 3}, {0, 1, 1, 0, 3},
                                        {0, 2, 0, 0, 2}, {1, 1, 0, 0, 3}}};
    const auto noop = [](const std::set<uint32_t>&) {};
    const auto refused = [](auto action, const char* reason) {
        try {
            action();
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string(reason), "wrong key cursor refusal");
            return;
        }
        throw std::logic_error("key cursor failed open");
    };
    KeyCallCursor admitted;
    for (auto call : calls) {
        admitted.append(call);
    }
    auto reordered = admitted;
    refused([&] { reordered.consume(calls[1], noop); }, "unexpected physical key call");
    refused([&] { reordered.finish(); }, "unfinished physical key calls");
    auto missing = admitted;
    missing.consume(calls[0], noop);
    refused([&] { missing.finish(); }, "unfinished physical key calls");
    auto failed = admitted;
    refused([&] { failed.consume(calls[0], [](const auto&) { throw std::runtime_error("replacement failed"); }); },
            "replacement failed");
    refused([&] { failed.consume(calls[0], noop); }, "unexpected physical key call");
    for (auto call : calls) {
        admitted.consume(call, noop);
    }
    auto extra = admitted;
    refused([&] { extra.consume(calls.back(), noop); }, "unexpected physical key call");
    admitted.finish();
}

void check_stage_key_faults(const CryptoContext<DCRTPoly>& context, const PrivateKey<DCRTPoly>& secret) {
    check_call_cursor_faults();
    using pllm::openfhe::KeySpool;
    const auto id = context->FindAutomorphismIndex(1);
    const auto wrong = context->FindAutomorphismIndex(2);
    const auto& tag = secret->GetKeyTag();
    std::ostringstream out(std::ios::binary);
    KeySpool::write(out, generate_automorphism_key(secret, id), id, tag);
    const auto rotation = out.str();
    KeySpool::write(out, context->GetScheme()->EvalMultKeyGen(secret), 0, tag);
    const auto good = out.str();
    const auto refuse = [&](const std::string& bytes, const char* reason, bool faulted = false) {
        std::istringstream input(bytes, std::ios::binary);
        if (faulted) {
            input.setstate(std::ios::badbit);
        }
        try {
            ContinuationKeys owner(input, context, {id});
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string(reason), "wrong staged key refusal");
            require_no_evaluation_keys();
            return;
        }
        throw std::runtime_error("malformed stage key stream accepted");
    };
    refuse(good.substr(0, 41), "short evaluation key spool input");
    refuse(good, "wrong, duplicate or truncated evaluation key identity", true);
    refuse(rotation + rotation, "wrong, duplicate or truncated evaluation key identity");
    auto changed = good;
    changed[0] ^= 2;
    refuse(changed, "wrong, duplicate or truncated evaluation key identity");
    changed = good;
    changed.back() ^= 1;
    refuse(changed, "evaluation key ingress digest mismatch");
    changed = good;
    changed[rotation.size() + 8] = tag.front() == '0' ? '1' : '0';
    refuse(changed, "evaluation key epoch changed");

    {
        std::istringstream input(good, std::ios::binary);
        auto current = tag;
        current.front() = current.front() == '1' ? '0' : '1';
        try {
            ContinuationKeys owner(input, context, {id}, 0, current, pllm::openfhe::KeyCallCursor{});
            throw std::logic_error("whole prior stream accepted");
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string("evaluation key epoch changed"), "wrong prior stream refusal");
        }
        require_no_evaluation_keys();
    }

    {
        std::istringstream input(good, std::ios::binary);
        pllm::openfhe::KeyCallCursor calls;
        calls.append({0, 0, 0, 0, 0});
        calls.append({1, 0, 0, 0, 0});
        ContinuationKeys owner(input, context, {id}, 0, tag, std::move(calls));
        owner.consume(0, 0, 0, 0, 0);
        auto retired = std::weak_ptr<EvalKey<DCRTPoly>::element_type>(Context::GetEvalMultKeyVector(tag).at(0));
        try {
            owner.consume(0, 0, 0, 0, 0);  // Expected phase one.
            throw std::logic_error("reordered bound call accepted");
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string("unexpected physical key call") && retired.expired(),
                    "reordered call did not retire installed key");
        }
        require_no_evaluation_keys();
    }

    for (bool retain_old_owner : {false, true}) {
        std::istringstream input(good, std::ios::binary);
        ContinuationKeys owner(input, context, {id}, 0, tag, pllm::openfhe::KeyCallCursor{});
        owner.replace({id});
        auto held = Context::GetEvalAutomorphismKeyMap(tag).at(id);
        if (!retain_old_owner) {
            held.reset();
        }
        const auto reads = owner.spool_.read_bytes();
        try {
            owner.replace({0, wrong});
            throw std::logic_error("invalid bound replacement accepted");
        } catch (const std::out_of_range&) {
            require(!retain_old_owner && owner.spool_.read_bytes() > reads, "partial replacement not reached");
        } catch (const std::runtime_error& error) {
            require(retain_old_owner && owner.spool_.read_bytes() == reads &&
                    error.what() == std::string("continuation evaluation key owner survived retirement"),
                    "old owner did not stop load");
        }
        require_no_evaluation_keys();
        try {
            owner.finish();
            throw std::logic_error("failed bound replacement published");
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string("failed key replacement cannot publish"), "wrong publication refusal");
        }
    }

    std::weak_ptr<EvalKey<DCRTPoly>::element_type> old_rotation, pending_relin;
    {
        std::istringstream input(good, std::ios::binary);
        ContinuationKeys owner(input, context, {id});
        owner.replace({id});
        old_rotation = Context::GetEvalAutomorphismKeyMap(tag).at(id);
        try {
            owner.replace({0, wrong});  // Install relin, then fail the missing replacement.
            throw std::runtime_error("missing replacement key accepted");
        } catch (const std::out_of_range&) {
            require(old_rotation.expired(), "old key survived replacement failure");
            pending_relin = Context::GetEvalMultKeyVector(tag).at(0);
        }
        try {
            owner.finish();
            throw std::logic_error("pending stage released for output");
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string("unfinished continuation key stages"), "wrong final stage refusal");
        }
    }
    require(pending_relin.expired(), "pending replacement key survived owner cleanup");
    require_no_evaluation_keys();
    {
        std::istringstream input(good, std::ios::binary);
        ContinuationKeys owner(input, context, {id});
        owner.replace({id});
        old_rotation = Context::GetEvalAutomorphismKeyMap(tag).at(id);
        owner.spool_.close();
        try {
            owner.replace({0});
            throw std::logic_error("closed spool accepted for replacement");
        } catch (const std::runtime_error& error) {
            require(error.what() == std::string("evaluation key spool seek failed"), "wrong spool read refusal");
            require(old_rotation.expired(), "old key survived spool read failure");
        }
    }
    require_no_evaluation_keys();
    {
        std::istringstream input(good, std::ios::binary);
        ContinuationKeys owner(input, context, {id});
        owner.replace({id, 0});
        old_rotation = Context::GetEvalAutomorphismKeyMap(tag).at(id);
        pending_relin = Context::GetEvalMultKeyVector(tag).at(0);
        // Exercise the final release barrier independently of the large schedule.
        owner.next_ = static_cast<unsigned>(KeyStage::Count) * two_decode_phases;
        owner.finish();
        require(old_rotation.expired() && pending_relin.expired(), "key survived final release");
        require_no_evaluation_keys();
    }
}

int set_continuation_threads(const char* role, int requested) {
    OpenFHEParallelControls.SetNumThreads(requested);
    const auto limit = OpenFHEParallelControls.GetNumThreads();
    int team = 1;
#ifdef PARALLEL
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
#pragma omp parallel num_threads(limit)
    {
#pragma omp single
        team = omp_get_num_threads();
    }
#endif
    std::cerr << "CKKS continuation: " << role << " requested_threads=" << requested
              << " openfhe_thread_limit=" << limit << " observed_probe_team=" << team << '\n';
    require(team <= limit && limit <= requested, "continuation OpenMP team exceeds the memory quote");
    return team;
}

void check_packed_ciphertext_state(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> ciphertext,
                                   uint32_t towers, uint32_t degree, double scale, bool exact,
                                   uint32_t components = 2) {
    require(context && context->GetCryptoParameters() && context->GetCryptoParameters()->GetElementParams(),
            "missing continuation context basis");
    const auto& basis = context->GetCryptoParameters()->GetElementParams()->GetParams();
    require(towers >= entry_towers && towers <= basis.size(), "invalid continuation tower count");
    const auto level = basis.size() - towers;
    require(ciphertext && ciphertext->GetCryptoContext() == context &&
                ciphertext->GetEncodingType() == CKKS_PACKED_ENCODING && ciphertext->GetSlots() == refresh_slots &&
                ciphertext->GetLevel() == level && ciphertext->GetNoiseScaleDeg() == degree &&
                ciphertext->GetElements().size() == components && std::isfinite(scale) && scale > 0 &&
                (exact ? ciphertext->GetScalingFactor() == scale
                       : std::abs(ciphertext->GetScalingFactor() / scale - 1) < 1e-12),
            "continuation ciphertext differs from its scheduled CKKS state");
    for (const auto& poly : ciphertext->GetElements()) {
        const auto& params = poly.GetParams();
        require(params && poly.GetFormat() == Format::EVALUATION && poly.GetNumOfElements() == towers &&
                    params->GetParams().size() == towers && poly.GetRingDimension() == context->GetRingDimension() &&
                    params->GetCyclotomicOrder() == context->GetElementParams()->GetCyclotomicOrder(),
                "continuation polynomial differs from its scheduled basis");
        for (uint32_t limb = 0; limb < towers; ++limb) {
            const auto& expected = basis[limb];
            const auto& aggregate = params->GetParams()[limb];
            const auto& element = poly.GetElementAtIndex(limb);
            require(expected && aggregate && element.GetParams() && *aggregate == *expected &&
                        *element.GetParams() == *expected && !element.IsEmpty() &&
                        element.GetFormat() == Format::EVALUATION && element.GetLength() == context->GetRingDimension() &&
                        element.GetValues().GetModulus() == expected->GetModulus(),
                    "continuation polynomial limb differs from its scheduled modulus or root");
        }
    }
}

void check_continuation_state(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> ciphertext,
                              uint32_t towers, bool exact) {
    require(context && context->GetCryptoParameters() && context->GetCryptoParameters()->GetElementParams(),
            "missing continuation context basis");
    const auto basis_size = context->GetCryptoParameters()->GetElementParams()->GetParams().size();
    require(towers >= entry_towers && towers <= basis_size, "invalid continuation tower count");
    check_packed_ciphertext_state(context, ciphertext, towers, 1, nominal_scale(context, basis_size - towers), exact);
}

void write_refresh_ciphertext_payload(std::ostream& wire, const CryptoContext<DCRTPoly>& context,
                                      const CiphertextImpl<DCRTPoly>& ciphertext, uint32_t towers) {
    write_f64(wire, ciphertext.GetScalingFactor());
    pllm::openfhe::write_polynomials(wire, ciphertext.GetElements(), ciphertext_basis(context, towers), 2);
}

void write_refresh_ciphertext(std::ostream& wire, const CryptoContext<DCRTPoly>& context,
                              ConstCiphertext<DCRTPoly> ciphertext, uint32_t towers, uint32_t slots,
                              bool continuation = false) {
    const auto scale = ciphertext->GetScalingFactor();
    if (continuation) {
        check_continuation_state(context, ciphertext, towers, true);
    } else {
        require(ciphertext_towers(ciphertext) == towers && ciphertext->GetSlots() == slots &&
                ciphertext->GetNoiseScaleDeg() == 1 && scale >= 0x1p54 && scale <= 0x1p60,
                "unexpected refresh ciphertext state");
    }
    write_refresh_ciphertext_payload(wire, context, *ciphertext, towers);
}

Ciphertext<DCRTPoly> read_refresh_ciphertext(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                            const std::string& tag, uint32_t towers, uint32_t slots,
                                            bool continuation = false) {
    const auto scale = read_f64(wire, "short refresh ciphertext scale");
    const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - towers;
    require(continuation ? scale == nominal_scale(context, level) : scale >= 0x1p54 && scale <= 0x1p60,
            "refresh ciphertext scale outside the profile");
    auto ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(context, tag, CKKS_PACKED_ENCODING);
    ciphertext->SetElements(pllm::openfhe::read_polynomials(wire, ciphertext_basis(context, towers), 2));
    ciphertext->SetSlots(slots);
    ciphertext->SetLevel(level);
    ciphertext->SetNoiseScaleDeg(1);
    ciphertext->SetScalingFactor(scale);
    return ciphertext;
}

constexpr uint32_t packed_input_towers = 16;
constexpr uint32_t packed_input_count = 3;
constexpr uint32_t unary_input_towers = 11;
constexpr uint32_t max_packed_operations = 128;
constexpr uint32_t max_live_packed_values = 24;
constexpr uint32_t unary_dense_live_towers = 184;
constexpr uint32_t composed_normalization_live_towers = 540;

enum class UnaryMode : uint8_t { None, Refresh, Dense, ComposedAttention, Continuation, PostMlp42 = 6, IdentityFloor42 = 7 };

bool supported_unary(UnaryMode mode) {
    return mode <= UnaryMode::Continuation || mode == UnaryMode::PostMlp42;
}
constexpr uint32_t post_mlp_input_towers = 20;
constexpr uint32_t post_mlp_norm_towers = 10;
constexpr uint32_t post_mlp_live_tower_cap = 195;

bool composed_attention(UnaryMode mode) {
    return mode == UnaryMode::ComposedAttention || mode == UnaryMode::Continuation;
}

uint32_t unary_towers(UnaryMode mode) {
    if (mode == UnaryMode::PostMlp42) {
        return post_mlp_input_towers;
    }
    if (mode == UnaryMode::Continuation) {
        return 53;
    }
    return mode == UnaryMode::ComposedAttention ? composed_towers : unary_input_towers + (mode == UnaryMode::Dense);
}

struct PackedBlock {
    uint32_t heads;
    uint32_t groups;
    bool evaluator_centered;
    bool continuation = false;
    bool extra_tower = false;
    static constexpr uint32_t width = 64;
    static constexpr uint32_t feature_stride = 32;
    static constexpr uint32_t max_rows = 4;
    static constexpr uint32_t baby_count = 8;
    static constexpr uint32_t context_towers = entry_towers + 1;
    static constexpr uint32_t shift_towers = packed_input_towers - 1;
    static constexpr uint32_t wide_score_towers = 25;
    static constexpr uint32_t wide_value_towers = 6;
    static constexpr uint32_t wide_live_towers = 240;
    static constexpr uint32_t projected_towers = wide_score_towers + 1;

    uint32_t score_towers() const { return continuation ? 42 + extra_tower : (evaluator_centered ? wide_score_towers : packed_input_towers); }
    uint32_t value_towers() const { return continuation ? 23 + extra_tower : (evaluator_centered ? wide_value_towers : packed_input_towers); }
    uint32_t residual_towers() const { return continuation ? 19 + extra_tower : entry_towers; }
    uint32_t head_inputs() const { return evaluator_centered ? 1 : 2; }
    uint32_t anchors() const { return evaluator_centered ? 0 : groups; }
    uint32_t tiles() const { return heads / 2; }
    uint32_t outputs() const { return 2 * tiles(); }
    uint32_t phase_inputs() const { return 2 * groups + head_inputs() * heads + tiles(); }
    uint32_t inputs(std::size_t phases) const { return phases * phase_inputs() + anchors(); }
    bool valid() const {
        return heads >= 2 && heads <= 14 && heads % 2 == 0 && groups > 0 && groups <= 2 && heads % groups == 0;
    }
};
static_assert(2 * PackedBlock::width * PackedBlock::feature_stride == refresh_slots);

enum class PackedOp : uint16_t { Add, Multiply, AddScalar, MultiplySlots, Negate, Rotate, AddSlots };

struct PackedStep {
    PackedOp op;
    uint16_t left;
    uint16_t rhs;
    uint32_t towers;
    std::vector<double> coefficients;
};

struct PackedPlan {
    std::vector<PackedStep> steps;
    std::vector<uint32_t> uses;
    RotationBasis rotation_basis = RotationBasis::Standard;
};

constexpr uint32_t q54_parity_step = 124, q54_parity_towers = 23, q54_parity_level = 31;
constexpr uint32_t q54_parity_rotation = 4, q54_parity_index = q54_attention_index, q54_parity_p_towers = 20;

void require_q54_parity_basis(const CryptoContext<DCRTPoly>& context, const DCRTPoly& poly, bool extended) {
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto& p = params->GetParamsP()->GetParams();
    const auto count = q54_parity_towers + (extended ? q54_parity_p_towers : 0);
    require(static_cast<bool>(poly.GetParams()), "missing Q54 parity polynomial basis");
    const auto& basis = poly.GetParams()->GetParams();
    require(q.size() == 54 && p.size() == q54_parity_p_towers && poly.GetFormat() == Format::EVALUATION &&
                poly.GetRingDimension() == composed_ring && poly.GetNumOfElements() == count && basis.size() == count,
            "wrong Q54 parity polynomial shape");
    for (uint32_t tower = 0; tower < count; ++tower) {
        const auto& expected = tower < q54_parity_towers ? q[tower] : p[tower - q54_parity_towers];
        const auto& limb = poly.GetElementAtIndex(tower);
        require(basis[tower] && limb.GetParams() && *basis[tower] == *expected && *limb.GetParams() == *expected &&
                    limb.GetFormat() == Format::EVALUATION && limb.GetLength() == composed_ring,
                "wrong Q54 parity ordered basis");
    }
}

void require_q54_parity_metadata(ConstCiphertext<DCRTPoly> expected, ConstCiphertext<DCRTPoly> actual) {
    require(static_cast<bool>(actual), "missing Q54 parity ciphertext");
    const double expected_scale = expected->GetScalingFactor(), actual_scale = actual->GetScalingFactor();
    const auto metadata = actual->GetMetadataMap();
    require(actual->GetCryptoContext() == expected->GetCryptoContext() &&
                actual->GetKeyTag() == expected->GetKeyTag() && actual->GetEncodingType() == expected->GetEncodingType() &&
                actual->GetSlots() == expected->GetSlots() && actual->GetLevel() == expected->GetLevel() &&
                actual->GetHopLevel() == expected->GetHopLevel() &&
                actual->GetNoiseScaleDeg() == expected->GetNoiseScaleDeg() &&
                std::memcmp(&actual_scale, &expected_scale, sizeof(double)) == 0 &&
                actual->GetScalingFactorInt() == expected->GetScalingFactorInt() &&
                metadata && metadata->empty() && actual->GetElements().size() == 2,
            "wrong Q54 parity ciphertext metadata");
}

void require_q54_parity_words(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> ordinary,
                             ConstCiphertext<DCRTPoly> down) {
    for (uint32_t component = 0; component < 2; ++component) {
        const auto& expected = ordinary->GetElements()[component];
        const auto& actual = down->GetElements()[component];
        require_q54_parity_basis(context, expected, false);
        require_q54_parity_basis(context, actual, false);
        for (uint32_t tower = 0; tower < q54_parity_towers; ++tower) {
            const auto& a = expected.GetElementAtIndex(tower);
            const auto& b = actual.GetElementAtIndex(tower);
            for (uint32_t i = 0; i < composed_ring; ++i) {
                require(a[i] < a.GetModulus() && b[i] < b.GetModulus() && a[i] == b[i],
                        "Q54 rotation parity word mismatch");
            }
        }
    }
}

struct Q54ParityLineage {
    const PackedPlan* plan;
    const ContinuationKeys* keys;
    pllm::openfhe::RecordDigest session, source;
};

class Q54ParityClaim {
public:
    explicit Q54ParityClaim(Q54ParityLineage expected) : expected_(std::move(expected)) {}
    Q54ParityClaim(const Q54ParityClaim&) = delete;
    Q54ParityClaim& operator=(const Q54ParityClaim&) = delete;

    void enter(const Q54ParityLineage& actual, uint32_t phase, uint32_t group, uint32_t head,
               uint32_t step_index, uint32_t output, uint32_t count) {
        require(!std::exchange(spent_, true), "spent Q54 parity claim");
        require(actual.plan && actual.plan == expected_.plan && actual.keys == expected_.keys &&
                    actual.session == expected_.session && actual.source == expected_.source,
                "wrong Q54 parity frame or owner");
        require(phase == 0 && group == 0 && head == 0 && step_index == q54_parity_step &&
                    output == 127 && count == 1,
                "wrong Q54 parity invocation");
        const auto& step = actual.plan->steps.at(step_index);
        require(step.op == PackedOp::Rotate && step.left == 126 && step.rhs == q54_parity_rotation &&
                    step.towers == q54_parity_towers && step.coefficients.empty(),
                "wrong Q54 parity rotation step");
    }

    Ciphertext<DCRTPoly> rotate(const CryptoContext<DCRTPoly>& context, const Q54ParityLineage& actual,
                               uint32_t phase, uint32_t group, uint32_t head, uint32_t step_index,
                               uint32_t output, uint32_t count, ConstCiphertext<DCRTPoly> left) {
        enter(actual, phase, group, head, step_index, output, count);
        require(context->FindAutomorphismIndex(q54_parity_rotation) == q54_parity_index &&
                    left && left->GetLevel() == q54_parity_level && left->GetKeyTag() == actual.keys->tag(),
                "wrong Q54 parity operand");
        actual.keys->require_prefill_attention_rotation(context, q54_parity_index);
        check_continuation_state(context, left, q54_parity_towers, true);
        require_q54_parity_metadata(left, left);
        for (const auto& poly : left->GetElements()) {
            require_q54_parity_basis(context, poly, false);
        }
        auto ordinary = context->EvalRotate(left, q54_parity_rotation);
        auto digits = context->EvalFastRotationPrecompute(left);
        require(digits && digits->size() == 1, "wrong Q54 parity digit count");
        require_q54_parity_basis(context, digits->front(), true);
        auto extended = context->EvalFastRotationExt(left, q54_parity_rotation, digits, true);
        digits.reset();
        require_q54_parity_metadata(left, extended);
        for (const auto& poly : extended->GetElements()) {
            require_q54_parity_basis(context, poly, true);
        }
        auto down = context->KeySwitchDown(extended);
        extended.reset();
        require_q54_parity_metadata(left, ordinary);
        require_q54_parity_metadata(left, down);
        require_q54_parity_words(context, ordinary, down);
        passed_ = true;
        return ordinary;
    }

    void require_passed() const { require(passed_, "missing Q54 rotation parity"); }

private:
    const Q54ParityLineage expected_;
    bool spent_ = false, passed_ = false;
};

struct Q54ParityRun {
    Q54ParityClaim& claim;
    Q54ParityLineage lineage;
    uint32_t phase, group, head;
};

struct Q54ParityRequest {
    Q54ParityClaim& claim;
    const pllm::openfhe::RecordDigest& session;
    const pllm::openfhe::RecordDigest& source;
};

struct PackedReadLimits {
    uint16_t exact_operations = 0;
    uint32_t unary_live_towers = 0;
    RotationBasis rotation_basis = RotationBasis::Standard;
};

enum class RmsStage : uint8_t { Square = 5, Reduced = 21, PreMask = 113, Masked = 114 };

uint16_t read_u16(std::istream& wire) {
    const auto lo = wire.get();
    const auto hi = wire.get();
    require(lo != std::char_traits<char>::eof() && hi != std::char_traits<char>::eof(), "short packed plan");
    return static_cast<uint16_t>(lo | (hi << 8));
}

bool is_binary(PackedOp op) {
    return op == PackedOp::Add || op == PackedOp::Multiply;
}

constexpr uint32_t continuation_attention_live_tower_cap = 430;

struct PackedPostDrop {
    uint16_t operand = 0;
    bool clone = false;
};

struct PackedAttentionAllocation {
    uint32_t external_towers;
    // Degree-two results are charged at their pre-drop basis. Alignment,
    // rotation carry and HYBRID key switching are scratch, outside this
    // persistent-owner quote.
    const std::vector<uint32_t>& pre_drop_extra;
    const std::vector<PackedPostDrop>* post_drops = nullptr;
};

uint32_t admit_packed_liveness(const PackedPlan& plan, const std::vector<uint32_t>& towers, std::size_t inputs,
                               uint32_t retained_ciphertexts, const PackedBlock& block, UnaryMode unary,
                               uint32_t unary_input, uint32_t held_towers, PackedReadLimits limits,
                               std::initializer_list<uint16_t> held_inputs = {},
                               const PackedAttentionAllocation* allocation = nullptr) {
    require(!allocation || (block.evaluator_centered && unary == UnaryMode::None &&
                 allocation->pre_drop_extra.size() == plan.steps.size() &&
                 (!allocation->post_drops || allocation->post_drops->size() == plan.steps.size())),
            "wrong packed attention allocation layout");
    auto uses = plan.uses;
    require(std::all_of(uses.begin(), uses.end() - 1, [](uint32_t use) { return use > 0; }),
            "unused packed value");
    for (const auto input : held_inputs) {
        require(input < inputs, "invalid retained packed input");
        ++uses[input];
    }
    uint32_t live = inputs + retained_ciphertexts;
    auto live_towers = std::accumulate(towers.begin(), towers.begin() + inputs,
                                       allocation ? allocation->external_towers : 0U);
    auto peak_towers = live_towers;
    auto resident_towers = towers;
    const auto observe = [&](uint32_t allocated) {
        peak_towers = std::max(peak_towers, allocated);
        require(!block.evaluator_centered ||
                    allocated <= (block.continuation ? continuation_attention_live_tower_cap
                                                       : PackedBlock::wide_live_towers),
                "packed plan live RNS tower limit exceeded");
    };
    const auto retire = [&](uint32_t operand) {
        if (--uses[operand] == 0) {
            live_towers -= resident_towers[operand];
            --live;
        }
    };
    for (std::size_t index = 0; index < plan.steps.size(); ++index) {
        const auto& step = plan.steps[index];
        require(++live <= max_live_packed_values, "packed plan live ciphertext limit exceeded");
        live_towers += step.towers;
        const auto allocated = live_towers + (allocation ? allocation->pre_drop_extra.at(index) : 0U);
        observe(allocated);
        require(unary != UnaryMode::Dense || live_towers <= unary_dense_live_towers,
                 "unary dense plan live RNS tower limit exceeded");
        require(unary != UnaryMode::ComposedAttention || live_towers <= composed_normalization_live_towers,
                 "composed normalization live RNS tower limit exceeded");
        require(unary != UnaryMode::Continuation ||
                    live_towers <= (limits.unary_live_towers ? limits.unary_live_towers : (unary_input ? 195 : 671)),
                  "continuation normalization live RNS tower limit exceeded");
        require(unary != UnaryMode::PostMlp42 || (live_towers <= post_mlp_live_tower_cap &&
                    live_towers + held_towers <= post_mlp_live_tower_cap + post_mlp_norm_towers + entry_towers),
                "post-MLP phase live RNS tower limit exceeded");
        retire(step.left);
        if (is_binary(step.op)) {
            retire(step.rhs);
        }
        if (allocation && allocation->post_drops) {
            const auto [operand, clone] = allocation->post_drops->at(index);
            if (operand) {
                require(operand >= inputs && operand <= inputs + index && uses[operand] == 1 &&
                            resident_towers[operand] > entry_towers,
                        "wrong packed attention post-drop owner");
                if (clone) {
                    require(live < max_live_packed_values, "packed attention fork live ciphertext limit exceeded");
                    observe(live_towers + resident_towers[operand]);
                }
                --resident_towers[operand];
                --live_towers;
            }
        }
    }
    return peak_towers;
}

PackedPlan read_packed_plan(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                            const std::vector<uint32_t>& indices, uint32_t slots, uint32_t retained_ciphertexts,
                            const PackedBlock& block, UnaryMode unary,
                            uint32_t unary_input = 0, uint32_t unary_output = 0, uint32_t held_towers = 0,
                            uint16_t post_mlp_rms_records = 114, PackedReadLimits limits = {}) {
    const bool post_mlp = unary == UnaryMode::PostMlp42;
    const auto count = read_u16(wire);
    const auto operation_cap = block.evaluator_centered ? 144 : max_packed_operations;
    require(count > 0 && count <= operation_cap, "packed plan operation limit exceeded");
    require(!limits.exact_operations || count == limits.exact_operations, "generated packed operation count differs");
    require(!post_mlp || count == (unary_input == post_mlp_input_towers ? post_mlp_rms_records : 26),
            "post-MLP packed operation count differs");
    auto towers = unary == UnaryMode::None
        ? std::vector<uint32_t>{block.score_towers(), block.score_towers(), block.value_towers()}
        : std::vector<uint32_t>{unary_input ? unary_input : unary_towers(unary)};
    if (block.heads && !block.evaluator_centered) {
        towers.push_back(PackedBlock::shift_towers);
    }
    const auto inputs = towers.size();
    PackedPlan plan{{}, std::vector<uint32_t>(inputs + count), limits.rotation_basis};
    for (uint32_t step_index = 0; step_index < count; ++step_index) {
        const auto op = read_u16(wire);
        const auto left = read_u16(wire);
        const auto rhs = read_u16(wire);
        require(op <= static_cast<uint16_t>(PackedOp::AddSlots) && left < towers.size(), "invalid packed operation");
        PackedStep step{static_cast<PackedOp>(op), left, rhs, towers[left], {}};
        ++plan.uses[left];
        if (is_binary(step.op)) {
            require(rhs < towers.size(), "invalid packed right operand");
            step.towers = std::min(step.towers, towers[rhs]);
            ++plan.uses[rhs];
        } else if (step.op == PackedOp::Rotate) {
            require(rhs > 0 && rhs < slots, "invalid packed rotation");
            const auto rotation = rhs / physical_rotation_count(rhs, block.continuation, plan.rotation_basis);
            const auto index = context->FindAutomorphismIndex(rotation);
            require(std::find(indices.begin(), indices.end(), index) != indices.end(), "packed rotation needs another key");
        } else {
            require(rhs == 0, "unexpected packed operand");
        }
        if (step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots) {
            require(step.towers > entry_towers, "packed plan exhausts the refresh entry basis");
            --step.towers;
        }
        const bool packed = step.op == PackedOp::MultiplySlots || step.op == PackedOp::AddSlots;
        const auto coefficients = packed ? slots : (step.op == PackedOp::AddScalar ? 1 : 0);
        step.coefficients.reserve(coefficients);
        for (uint32_t i = 0; i < coefficients; ++i) {
            const auto value = read_f64(wire, "short packed coefficient");
            // The fixed generated inverse-root polynomial has coefficients up to 4.684.
            const auto bound = post_mlp && unary_input == post_mlp_input_towers ? 5.0 : 2.0;
            require(value >= -bound && value <= bound, "packed coefficient outside the profile");
            step.coefficients.push_back(value);
        }
        towers.push_back(step.towers);
        plan.steps.push_back(std::move(step));
    }
    const auto output_towers = unary_output ? unary_output
        : (composed_attention(unary) ? unary_towers(unary) - 9
           : (block.continuation ? block.residual_towers() + 1
              : (block.heads || unary == UnaryMode::Dense ? PackedBlock::context_towers : entry_towers)));
    require(towers.back() == output_towers, block.heads ? "packed context differs from its scheduled tower count"
                                                       : "packed output did not reach the refresh entry");
    admit_packed_liveness(plan, towers, inputs, retained_ciphertexts, block, unary, unary_input, held_towers, limits);
    return plan;
}

enum Operator : uint16_t { Norm, Gate, Up, Silu, Product, Down };

struct OperatorKeys {
    ContinuationKeys* owner = nullptr;
    uint16_t phase = 0;
    Operator op = Norm;

    void before(uint16_t record, uint16_t substep, uint32_t rotation) const {
        if (owner) {
            owner->consume(phase, op, record, substep, rotation);
        }
    }
};

class Q54DelayedValueAttention;

namespace q54_rms = pllm::openfhe::q54_rms_rounding;
using Q54RmsDropEdge = q54_rms::Edge;
using Q54RmsAudit = q54_rms::Audit;
using Q54RmsProfile = q54_rms::Profile;
using Q54RmsSite = q54_rms::detail::Site;
using Q54RmsSchedule = q54_rms::detail::Schedule;

struct Q54RmsAlignmentSite {
    uint16_t ssa, source_ssa, source_towers, target_towers;
};

[[maybe_unused]] constexpr std::array<Q54RmsAlignmentSite, 8> q54_delayed_rms_alignments{{
    {39, 36, 51, 50}, {40, 35, 52, 51}, {44, 37, 51, 50}, {52, 42, 50, 49},
    {60, 39, 50, 49}, {62, 61, 49, 48}, {66, 65, 48, 47}, {71, 6, 54, 47},
}};
[[maybe_unused]] constexpr std::array<uint16_t, 26> q54_delayed_rms_outputs{{
    33, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 71,
}};

struct Q54DelayedRms {
    uint32_t phase;
    Q54RmsAudit& audit;

    static constexpr uint32_t square = 7, cut = 33;
    static constexpr uint32_t terminal = q54_rms::detail::schedule_for(Q54RmsProfile::LegacyDelayed).terminal;

    static uint32_t towers(const PackedPlan& plan, uint32_t ssa) { return towers(plan, ssa, terminal); }
    static uint32_t degree(uint32_t ssa) { return degree(ssa, terminal); }

    static uint32_t towers(const PackedPlan& plan, uint32_t ssa, uint32_t end) {
        return ssa == 0 ? 54 : plan.steps.at(ssa - 1).towers + (degree(ssa, end) == 2);
    }

    static uint32_t degree(uint32_t ssa, uint32_t end) {
        return (ssa >= square && ssa < cut) || ssa == end ? 2 : 1;
    }

    static bool raw_energy(uint32_t ssa) { return square <= ssa && ssa <= cut; }

    static bool output_drop(uint32_t ssa, uint32_t end, bool product) {
        return ssa == cut || (ssa != end && !raw_energy(ssa) && product);
    }

    void drop(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& crypto,
              Ciphertext<DCRTPoly>& value, const Q54RmsSite& site, double scale, const std::string& tag) const {
        const auto [ssa, edge, source_ssa, target] = std::tuple{site.ssa, site.edge, site.owner(), site.target};
        require(value && value.use_count() == 1 && value->GetKeyTag() == tag,
                "wrong Q54 input RMS drop owner");
        check_packed_ciphertext_state(context, value, site.drop_input(), 2, scale, true);
        audit.observe(phase, ssa, edge, source_ssa, true, *value);
        context->GetScheme()->ModReduceInternalInPlace(value, 1);
        const auto divided = scale / crypto.GetModReduceFactor(target);
        require(value.use_count() == 1 && value->GetKeyTag() == tag, "wrong Q54 input RMS divided owner");
        check_packed_ciphertext_state(context, value, target, 1, divided, true);
        audit.observe(phase, ssa, edge, source_ssa, false, *value);
        const auto nominal = nominal_scale(context, 54 - target);
        require(edge != Q54RmsDropEdge::Output || divided == nominal, "wrong Q54 input RMS product scale");
        value->SetScalingFactor(nominal);
    }
};

struct Q54AttentionState {
    uint32_t towers = 0, degree = 1;

    bool operator==(const Q54AttentionState& other) const {
        return towers == other.towers && degree == other.degree;
    }
};

struct Q54RmsSites {
    explicit Q54RmsSites(Q54RmsSchedule schedule) : next(schedule.begin()), end(schedule.end()) {}

    const Q54RmsSite& take(unsigned ssa, const PackedStep& step, Q54RmsDropEdge edge, unsigned owner,
                          unsigned source, unsigned target) {
        require(next != end && next->ssa == ssa && next->left == step.left && next->right == step.rhs &&
                    next->edge == edge && next->owner() == owner && next->source == source && next->target == target &&
                    source >= next->drop_input() && (edge != Q54RmsDropEdge::Output || source == next->drop_input()),
                "wrong Q54 input RMS ordered drop site");
        return *next++;
    }

    bool exhausted() const noexcept { return next == end; }

private:
    const Q54RmsSite* next;
    const Q54RmsSite* const end;
};

Q54RmsSchedule check_q54_delayed_rms_plan(const PackedPlan& plan, const CryptoParametersCKKSRNS& crypto,
                                       Q54RmsProfile profile) {
    const auto schedule = q54_rms::detail::schedule_for(profile);
    const auto terminal = schedule.terminal;
    require(plan.steps.size() == terminal && plan.uses.size() == terminal + 1,
            "wrong Q54 input RMS plan shape");
    const auto& final_product = plan.steps.at(terminal - 2);
    require(final_product.op == PackedOp::Multiply && final_product.left == schedule.product_source &&
                final_product.rhs == terminal - 2 && final_product.towers == 46,
            "wrong Q54 input RMS final product");
    const auto& gamma = plan.steps.back();
    require(gamma.op == PackedOp::MultiplySlots && gamma.left == terminal - 1 && gamma.rhs == 0 && gamma.towers == 45,
            "wrong Q54 input RMS gamma operation");
    auto uses = plan.uses;
    const auto consume = [&](unsigned owner, unsigned ssa) {
        require(owner < ssa && uses[owner] > 0, "wrong Q54 input RMS operand use");
        --uses[owner];
        return Q54AttentionState{Q54DelayedRms::towers(plan, owner, terminal), Q54DelayedRms::degree(owner, terminal)};
    };
    Q54RmsSites sites(schedule);
    for (unsigned ssa = 1; ssa <= terminal; ++ssa) {
        const auto& step = plan.steps[ssa - 1];
        auto state = consume(step.left, ssa);
        const bool raw_energy = Q54DelayedRms::raw_energy(ssa);
        const bool product = step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots;
        require(static_cast<unsigned>(step.op) <= static_cast<unsigned>(PackedOp::AddSlots),
                "wrong Q54 input RMS operation");
        const auto coefficients = (step.op == PackedOp::MultiplySlots || step.op == PackedOp::AddSlots)
            ? refresh_slots : (step.op == PackedOp::AddScalar ? 1u : 0u);
        require(step.coefficients.size() == coefficients, "wrong Q54 input RMS coefficient extent");
        if (step.op == PackedOp::Rotate) {
            constexpr std::array<uint16_t, 6> rotations{{4, 32, 64, 256, 512, 2048}};
            require(raw_energy && std::find(rotations.begin(), rotations.end(), step.rhs) != rotations.end(),
                    "wrong Q54 input RMS rotation");
        } else if (!is_binary(step.op)) {
            require(step.rhs == 0, "wrong Q54 input RMS unary operand");
        }
        if (is_binary(step.op)) {
            const auto right = consume(step.rhs, ssa);
            require(state.degree == right.degree && (state.towers == right.towers || state.degree == 1),
                    "wrong Q54 input RMS binary state");
            if (state.towers != right.towers) {
                const bool align_right = state.towers < right.towers;
                require(!align_right || step.op == PackedOp::Add, "wrong Q54 input RMS right alignment operation");
                const auto [target, source] = std::minmax(state.towers, right.towers);
                const auto& site = sites.take(ssa, step, align_right ? Q54RmsDropEdge::Right : Q54RmsDropEdge::Left,
                                              align_right ? step.rhs : step.left, source, target);
                const auto scale = crypto.GetScalingFactorReal(54 - site.source);
                const auto operand = crypto.GetScalingFactorRealBig(54 - site.drop_input()) / scale / scale;
                const volatile double word = operand * scale;
                const bool compact = profile == Q54RmsProfile::GeneratedK4Compact48;
                require(word > (compact ? 0x1p47 : 0x1p41) && word < (compact ? 0x1p49 : 0x1p43) &&
                            static_cast<uint64_t>(word + 0.5) == site.scalar &&
                            static_cast<uint64_t>(std::fma(operand, scale, 0.5)) == site.scalar,
                        "wrong Q54 input RMS alignment scalar");
                state.towers = site.target;
            }
        }
        if (ssa == Q54DelayedRms::square) {
            require(step.op == PackedOp::Multiply && step.left == 6 && step.rhs == 6 && state == Q54AttentionState{54, 1},
                    "wrong Q54 input RMS square");
        } else if (raw_energy) {
            require(state == Q54AttentionState{54, 2} && (step.op == PackedOp::Add || step.op == PackedOp::Rotate),
                    "wrong Q54 input RMS raw energy operation");
        } else {
            require(state.degree == 1, "raw Q54 input RMS operand escaped energy reduction");
        }
        if (product) {
            ++state.degree;
        }
        if (Q54DelayedRms::output_drop(ssa, terminal, product)) {
            require(state.degree == 2 && step.towers == state.towers - 1, "wrong Q54 input RMS output drop state");
            sites.take(ssa, step, Q54RmsDropEdge::Output, ssa, state.towers, step.towers);
            state = {step.towers, 1};
        }
        require(state == Q54AttentionState{Q54DelayedRms::towers(plan, ssa, terminal),
                                           Q54DelayedRms::degree(ssa, terminal)},
                "wrong Q54 input RMS output state");
    }
    require(sites.exhausted(), "unfinished Q54 input RMS ordered drop schedule");
    require(std::all_of(uses.begin(), uses.end(), [](uint32_t count) { return count == 0; }) &&
                std::all_of(plan.uses.begin(), plan.uses.end() - 1, [](uint32_t count) { return count != 0; }),
            "wrong Q54 input RMS use ledger");
    return schedule;
}

void check_q54_k4_rms_payload(const PackedPlan& plan, unsigned phase, bool trained = false) {
    // Packed count and records in wire order, excluding the independently pinned gamma words.
    constexpr std::array<std::string_view, 3> body_pins{{
        "402cf8b2c5ffca58b328eeed871862f55cd302f06051fd670384b294359bab95",
        "b563c37b0977ee5e77ca2a27ac7dad21d5909848fcd3061db8fa5dbc8ef25471",
        "b563c37b0977ee5e77ca2a27ac7dad21d5909848fcd3061db8fa5dbc8ef25471",
    }};
    require(phase < body_pins.size() && !plan.steps.empty() &&
                (trained || q54_rms::detail::pinned_gamma(phase, plan.steps.back().coefficients)),
            "wrong generated K4 input RMS gamma payload");
    blake2b_state hash{};
    q54_rms::detail::Digest digest{};
    require(blake2b_init(&hash, digest.size()) == 0, "K4 input RMS digest init failed");
    const auto update = [&](const void* data, std::size_t size) {
        require(blake2b_update(&hash, data, size) == 0, "K4 input RMS digest update failed");
    };
    const auto count = static_cast<uint16_t>(plan.steps.size());
    update(&count, sizeof(count));
    for (const auto& step : plan.steps) {
        const std::array<uint16_t, 3> fields{{static_cast<uint16_t>(step.op), step.left, step.rhs}};
        update(fields.data(), sizeof(fields));
        if (&step != &plan.steps.back() && !step.coefficients.empty()) {
            update(step.coefficients.data(), step.coefficients.size() * sizeof(double));
        }
    }
    require(blake2b_final(&hash, digest.data(), digest.size()) == 0 && q54_rms::detail::matches(digest, body_pins[phase]),
            "wrong generated K4 input RMS phase payload");
}

struct Q54ModeledAttentionRecord {
    uint16_t ssa;
    Q54AttentionState left, right, raw, output;
    unsigned rotation_count, rotation_shift;
};

struct Q54ReorderedAttention {
    PackedPlan plan;
    std::vector<uint32_t> towers, pre_drop_extra;
    std::vector<Q54ModeledAttentionRecord> modeled;
    std::vector<PackedPostDrop> post_drops;
};

enum class Q54AttentionProfile { LegacyK1, RefinedPre64 };

// Only the fixed profile remappers and both-head liveness admission can
// produce a schedule accepted by the ciphertext evaluator.
class Q54ModeledAttentionSchedule {
public:
    static Q54ModeledAttentionSchedule admit(const PackedPlan& canonical, Q54AttentionProfile profile);

    Q54ModeledAttentionSchedule(const Q54ModeledAttentionSchedule&) = delete;
    Q54ModeledAttentionSchedule& operator=(const Q54ModeledAttentionSchedule&) = delete;

    const Q54ReorderedAttention& program() const { return program_; }

private:
    explicit Q54ModeledAttentionSchedule(Q54ReorderedAttention program) : program_(std::move(program)) {}

    Q54ReorderedAttention program_;
};

void check_q54_attention_owner(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& crypto,
                               const std::string& tag, const Ciphertext<DCRTPoly>& value, Q54AttentionState state,
                               long owners = 1, uint32_t components = 2, double metadata = 0.0) {
    require(value && value.use_count() == owners && value->GetKeyTag() == tag,
            "wrong Q54 modeled attention owner or key tag");
    const auto scale = state.degree == 2 ? crypto.GetScalingFactorRealBig(54 - state.towers)
                                         : nominal_scale(context, 54 - state.towers);
    check_packed_ciphertext_state(context, value, state.towers, state.degree, metadata ? metadata : scale,
                                 true, components);
}

Ciphertext<DCRTPoly> align_q54_attention_operand(const CryptoContext<DCRTPoly>& context,
                                                const CryptoParametersCKKSRNS& crypto, const std::string& tag,
                                                const Ciphertext<DCRTPoly>& higher, uint32_t source, uint32_t target) {
    require(source > target, "wrong Q54 modeled attention alignment direction");
    auto aligned = higher->Clone();
    const auto scale = aligned->GetScalingFactor();
    const auto big_source = crypto.GetScalingFactorRealBig(54 - source);
    context->EvalMultInPlace(aligned, crypto.GetScalingFactorRealBig(53 - target) / scale / scale);
    check_q54_attention_owner(context, crypto, tag, aligned, {source, 2});
    if (source > target + 1) {
        context->GetScheme()->LevelReduceInternalInPlace(aligned, source - target - 1);
    }
    check_q54_attention_owner(context, crypto, tag, aligned, {target + 1, 2}, 1, 2, big_source);
    context->GetScheme()->ModReduceInternalInPlace(aligned, 1);
    check_q54_attention_owner(context, crypto, tag, aligned, {target, 1}, 1, 2,
                              big_source / crypto.GetModReduceFactor(target));
    aligned->SetScalingFactor(nominal_scale(context, 54 - target));
    check_q54_attention_owner(context, crypto, tag, aligned, {target, 1});
    return aligned;
}

Ciphertext<DCRTPoly> eval_q54_attention_raw_product(const CryptoContext<DCRTPoly>& context,
                                                    const Ciphertext<DCRTPoly>& left, const Ciphertext<DCRTPoly>& right,
                                                    Ciphertext<DCRTPoly>& aligned) {
    // Use immutable convolution for both distinct slots and same-slot squares.
    require(!aligned || (aligned.use_count() == 1 && (aligned == left || aligned == right)),
            "wrong Q54 product alignment owner");
    const std::weak_ptr<CiphertextImpl<DCRTPoly>> alignment_owner = aligned;
    auto raw = context->EvalMultNoRelin(left, right);
    aligned.reset();
    require(alignment_owner.expired(), "Q54 product alignment owner survived convolution");
    return raw;
}

struct Q54SwitchObserver {
    void digits(const std::shared_ptr<std::vector<DCRTPoly>>&) const {}
    void extended(const std::vector<DCRTPoly>&, const std::vector<DCRTPoly>&) const {}
    void retired(const std::vector<DCRTPoly>&) const {}
    void added(const std::vector<DCRTPoly>&) const {}
    void mapped(const std::vector<uint32_t>&) const {}
    void transforming(std::size_t) const {}
    void transformed(const std::vector<DCRTPoly>&, const DCRTPoly&, std::size_t) const {}
    void lowered(const std::vector<DCRTPoly>&, const DCRTPoly&, const DCRTPoly&, std::size_t) const {}
    void moved(const std::vector<DCRTPoly>&, std::size_t) const {}
    void packaging() const {}
    void output(const Ciphertext<DCRTPoly>&, const std::vector<uint32_t>&) const {}
};

class Q54HybridSwitch {
public:
    Q54HybridSwitch(ConstCiphertext<DCRTPoly>& source, const EvalKey<DCRTPoly>& key, std::size_t component,
                    RotationBasis basis = RotationBasis::Standard)
        : active_(source->GetElements().at(component).GetParams()),
          crypto_(std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(source->GetCryptoParameters())) {
        require(key && key->GetCryptoContext() == source->GetCryptoContext() && !source->GetKeyTag().empty() &&
                    key->GetKeyTag() == source->GetKeyTag(),
                "wrong Q54 HYBRID key context or tag");
        const auto& profile = q54_profile(basis);
        require(crypto_ && crypto_->GetKeySwitchTechnique() == HYBRID && crypto_->GetNoiseScale() == 1 &&
                    crypto_->GetPlaintextModulus() == profile.scale_modulus &&
                    crypto_->GetNumPartQ() == profile.digits && crypto_->GetNumPerPartQ() == 54 / profile.digits &&
                    crypto_->GetElementParams() && crypto_->GetParamsP(),
                "wrong Q54 HYBRID key-switch profile");
        require(active_ && active_->GetParams().size() > 0 && active_->GetParams().size() <= 54 &&
                    crypto_->GetElementParams()->GetParams().size() == 54 &&
                    crypto_->GetParamsP()->GetParams().size() == profile.qp_limbs - 54,
                "wrong Q54 HYBRID basis profile");
        check_packed_ciphertext_state(source->GetCryptoContext(), source, towers(), source->GetNoiseScaleDeg(),
                                     source->GetScalingFactor(), true, component + 1);
        // OpenFHE uses i + (54 - towers()) for P, also when Q needs just
        // one digit. Both key sides still contain every full QP digit.
        for (const auto* side : {&key->GetBVector(), &key->GetAVector()}) {
            require(side->size() == profile.digits, "wrong Q54 HYBRID key digit count");
            for (const auto& poly : *side) {
                check_basis(poly, 54, true);
            }
        }
    }

    uint32_t towers() const { return active_->GetParams().size(); }

    template <typename Observer>
    std::vector<DCRTPoly> extend(ConstCiphertext<DCRTPoly>& source, std::size_t component,
                                 const EvalKey<DCRTPoly>& key, Observer& observer) const {
        const auto& scheme = source->GetCryptoContext()->GetScheme();
        auto digits = scheme->EvalKeySwitchPrecomputeCore(source->GetElements()[component], crypto_);
        const auto width = crypto_->GetNumPerPartQ();
        require(digits && digits.use_count() == 1 && digits->size() == (towers() + width - 1) / width,
                "wrong Q54 HYBRID digit owner or count");
        for (const auto& digit : *digits) {
            check_basis(digit, towers(), true);
        }
        observer.digits(digits);
        const std::weak_ptr<std::vector<DCRTPoly>> digit_owner = digits;
        auto ba = scheme->EvalFastKeySwitchCoreExt(digits, key, active_);
        require(ba.size() == 2 && digits.use_count() == 1, "wrong Q54 HYBRID extension or digit owner");
        observer.extended(*digits, ba);
        digits.reset();
        require(digit_owner.expired(), "wrong Q54 HYBRID digit retirement");
        for (const auto& poly : ba) {
            check_basis(poly, towers(), true);
        }
        observer.retired(ba);
        return ba;
    }

    void add_c0(DCRTPoly& b, const DCRTPoly& c0) const {
        for (uint32_t i = 0; i < towers(); ++i) {
            b.GetAllElements()[i].MultAccEqNoCheck(c0.GetAllElements()[i], crypto_->GetPModq()[i]);
        }
    }

    DCRTPoly down(const DCRTPoly& extended) const {
        auto result = extended.ApproxModDown(
            active_, crypto_->GetParamsP(), crypto_->GetPInvModq(), crypto_->GetPInvModqPrecon(),
            crypto_->GetPHatInvModp(), crypto_->GetPHatInvModpPrecon(), crypto_->GetPHatModq(),
            crypto_->GetModqBarrettMu(), crypto_->GettInvModp(), crypto_->GettInvModpPrecon(), 0,
            crypto_->GettModqPrecon());
        check_basis(result, towers(), false);
        return result;
    }

private:
    void check_basis(const DCRTPoly& poly, std::size_t active_q, bool extended) const {
        const auto& q = crypto_->GetElementParams()->GetParams();
        const auto& p = crypto_->GetParamsP()->GetParams();
        const auto count = active_q + (extended ? p.size() : 0);
        const auto& basis = poly.GetParams();
        require(basis && poly.GetFormat() == Format::EVALUATION && poly.GetNumOfElements() == count &&
                    basis->GetParams().size() == count && poly.GetRingDimension() == composed_ring &&
                    basis->GetCyclotomicOrder() == 2 * composed_ring,
                "wrong Q54 HYBRID polynomial shape");
        for (std::size_t i = 0; i < count; ++i) {
            const auto& expected = i < active_q ? q[i] : p[i - active_q];
            const auto& aggregate = basis->GetParams()[i];
            const auto& limb = poly.GetElementAtIndex(i);
            require(expected && aggregate && limb.GetParams() && *aggregate == *expected &&
                        *limb.GetParams() == *expected && limb.GetFormat() == Format::EVALUATION &&
                        !limb.IsEmpty() && limb.GetLength() == composed_ring &&
                        limb.GetValues().GetModulus() == expected->GetModulus(),
                    "wrong Q54 HYBRID ordered basis");
        }
    }

    const std::shared_ptr<DCRTPoly::Params> active_;
    const std::shared_ptr<CryptoParametersCKKSRNS> crypto_;
};

void split_q54_product_relinearize(Ciphertext<DCRTPoly>& raw, const EvalKey<DCRTPoly>& key,
                                   RotationBasis basis = RotationBasis::Standard) {
    require(raw && raw.use_count() == 1 && raw->GetElements().size() == 3 && raw->GetNoiseScaleDeg() == 2,
            "wrong Q54 product raw owner or component count");
    auto& cv = raw->GetElements();
    const Q54HybridSwitch split(raw, key, 2, basis);
    Q54SwitchObserver observer;
    auto ba = split.extend(raw, 2, key, observer);
    for (auto& component : ba) {
        component = split.down(component);
    }
    cv[0] += ba[0];
    cv[1] += ba[1];
    cv.resize(2);
}

// One stock HYBRID automorphism in split lifetimes: fresh C1 digits,
// retired after Ext, then P*C0 and the B/A transforms and downs.
template <typename Observer = Q54SwitchObserver>
Ciphertext<DCRTPoly> split_q54_rotation(ConstCiphertext<DCRTPoly>& source, const EvalKey<DCRTPoly>& key,
                                       uint32_t index, Observer&& observer = {},
                                       RotationBasis basis = RotationBasis::Standard) {
    require(source && source->GetElements().size() == 2 && (index & 1) && index < 2 * composed_ring,
            "wrong Q54 HYBRID rotation input or automorphism");
    const Q54HybridSwitch split(source, key, 1, basis);
    auto ba = split.extend(source, 1, key, observer);
    split.add_c0(ba[0], source->GetElements()[0]);
    observer.added(ba);
    std::vector<uint32_t> map(composed_ring);
    PrecomputeAutoMap(composed_ring, index, &map);
    observer.mapped(map);
    for (std::size_t c = 0; c < ba.size(); ++c) {
        observer.transforming(c);
        {
            auto transformed = ba[c].AutomorphismTransform(index, map);
            observer.transformed(ba, transformed, c);
            auto down = split.down(transformed);
            observer.lowered(ba, transformed, down, c);
            ba[c] = std::move(down);
        }
        observer.moved(ba, c);
    }
    observer.packaging();
    auto result = source->CloneEmpty();
    result->SetElements(std::move(ba));
    observer.output(result, map);
    return result;
}

PackedPostDrop q54_attention_post_drop(uint16_t ssa) {
    // The reordered block (34–47) does not move any of these storage slots.
    switch (ssa) {
        case 18: return {16, false};
        case 23: return {23, false};
        case 110: return {103, true};
        default: return {};
    }
}

struct Q54AttentionExecution {
    const Q54ModeledAttentionSchedule& schedule;
    const ContinuationKeys& owner;
    unsigned phase;
};

Ciphertext<DCRTPoly> evaluate_packed_plan(const CryptoContext<DCRTPoly>& context, const PackedPlan& plan,
                                          std::vector<Ciphertext<DCRTPoly>> values, bool continuation = false,
                                          const RmsStage* generated_stage = nullptr,
                                          const Q54ParityRun* parity = nullptr,
                                          const Q54DelayedValueAttention* delayed_q54 = nullptr,
                                          OperatorKeys keys = {},
                                          const Q54DelayedRms* delayed_rms = nullptr,
                                          std::optional<Q54AttentionExecution> attention_execution = std::nullopt) {
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto basis_size = crypto->GetElementParams()->GetParams().size();
    require(!delayed_q54 || (continuation && !generated_stage && !parity && basis_size == 54 &&
                            values.size() == 3 && values.front() && plan.steps.size() == 136),
            "wrong Q54 delayed evaluator layout");
    const auto* modeled_attention = attention_execution ? &attention_execution->schedule.program() : nullptr;
    require(!modeled_attention || (!delayed_q54 && !delayed_rms && continuation && !generated_stage && !parity &&
                !keys.owner && basis_size == 54 && values.size() == 3 && values.front() &&
                &plan == &modeled_attention->plan && attention_execution->owner.tag() == values.front()->GetKeyTag()),
            "wrong Q54 modeled attention evaluator layout");
    require(!delayed_rms || (continuation && !generated_stage && !parity && !delayed_q54 && !keys.owner &&
                            basis_size == 54 && delayed_rms->phase < two_decode_phases &&
                            values.size() == 1 && values.front() && crypto->GetCompositeDegree() == 1 &&
                            crypto->GetScalingTechnique() == FLEXIBLEAUTO),
             "wrong Q54 delayed input RMS layout");
    const auto product_scale = delayed_q54 ? nominal_scale(context, 30) * nominal_scale(context, 30) : 0.0;
    const auto key_tag = (delayed_q54 || delayed_rms || modeled_attention) ? values.front()->GetKeyTag() : std::string{};
    require(!modeled_attention || !key_tag.empty(), "missing Q54 modeled attention key tag");
    std::optional<Q54RmsSites> rms_sites;
    unsigned rms_terminal = 0;
    if (delayed_rms) {
        auto& audit = delayed_rms->audit;
        const auto schedule = check_q54_delayed_rms_plan(plan, *crypto, audit.profile());
        if (audit.profile() != Q54RmsProfile::LegacyDelayed) {
            check_q54_k4_rms_payload(plan, delayed_rms->phase, audit.profile() == Q54RmsProfile::TrainedK4);
            audit.require_phase(context, key_tag, delayed_rms->phase, plan.steps.back().coefficients);
        }
        rms_sites.emplace(schedule);
        rms_terminal = schedule.terminal;
    }
    const auto check_raw = [&](ConstCiphertext<DCRTPoly> value) {
        check_packed_ciphertext_state(context, value, 24, 2, product_scale, true);
        require(value->GetKeyTag() == key_tag, "wrong Q54 delayed evaluator raw key tag");
    };
    auto uses = plan.uses;
    values.reserve(uses.size());
    const auto big = [&](uint32_t towers) { return crypto->GetScalingFactorRealBig(basis_size - towers); };
    const auto check_attention_owner = [&](const Ciphertext<DCRTPoly>& value, Q54AttentionState state,
                                           long owners = 1, uint32_t components = 2, double metadata = 0.0) {
        check_q54_attention_owner(context, *crypto, key_tag, value, state, owners, components, metadata);
    };
    const auto drop_attention = [&](Ciphertext<DCRTPoly>& value, Q54AttentionState raw, Q54AttentionState output) {
        check_attention_owner(value, raw);
        require(raw.degree == 2 && output.degree == 1 && raw.towers == output.towers + 1,
                "wrong Q54 modeled attention drop transition");
        context->GetScheme()->ModReduceInternalInPlace(value, 1);
        check_attention_owner(value, output, 1, 2, big(raw.towers) / crypto->GetModReduceFactor(output.towers));
        check_attention_owner(value, output);
    };
    const auto check_rms_owner = [&](const Ciphertext<DCRTPoly>& value, uint32_t towers, uint32_t degree,
                                     uint32_t components = 2) {
        require(value && value.use_count() == 1 && value->GetKeyTag() == key_tag, "wrong Q54 input RMS SSA owner");
        check_packed_ciphertext_state(context, value, towers, degree,
                                     degree == 2 ? big(towers) : nominal_scale(context, 54 - towers), true, components);
    };
    for (uint32_t step_index = 0; step_index < plan.steps.size(); ++step_index) {
        const auto& step = plan.steps[step_index];
        // This is a storage slot; a modeled record retains its canonical SSA.
        const auto ssa = values.size();
        Ciphertext<DCRTPoly> aligned;
        bool align_right = false;
        const bool rms_product = step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots;
        const auto* modeled = modeled_attention ? &modeled_attention->modeled.at(step_index) : nullptr;
        if (modeled) {
            const auto check_operand = [&](uint16_t operand, Q54AttentionState state, uint32_t count) {
                require(operand < ssa && uses[operand] >= count, "wrong Q54 modeled attention operand use");
                check_attention_owner(values[operand], state, operand == 1 || operand == 2 ? 2 : 1);
            };
            check_operand(step.left, modeled->left, 1);
            if (is_binary(step.op)) {
                check_operand(step.rhs, modeled->right, step.left == step.rhs ? 2 : 1);
                require(step.left == step.rhs || values[step.left].get() != values[step.rhs].get(),
                        "aliased Q54 modeled attention operands");
                if (modeled->left.towers != modeled->right.towers) {
                    // Use the stock FLEXIBLEAUTO lift/trim/drop. For a product,
                    // release the alignment owner before the key switch.
                    align_right = modeled->left.towers < modeled->right.towers;
                    const auto [target, source] = std::minmax(modeled->left.towers, modeled->right.towers);
                    aligned = align_q54_attention_operand(context, *crypto, key_tag,
                                                          values[align_right ? step.rhs : step.left], source, target);
                }
            }
        }
        const bool rms_raw = delayed_rms && Q54DelayedRms::raw_energy(ssa);
        if (delayed_rms) {
            const auto left_towers = Q54DelayedRms::towers(plan, step.left, rms_terminal);
            check_rms_owner(values[step.left], left_towers, Q54DelayedRms::degree(step.left, rms_terminal));
            if (is_binary(step.op)) {
                const auto right_towers = Q54DelayedRms::towers(plan, step.rhs, rms_terminal);
                if (step.rhs != step.left) {
                    check_rms_owner(values[step.rhs], right_towers, Q54DelayedRms::degree(step.rhs, rms_terminal));
                    require(values[step.left].get() != values[step.rhs].get(), "aliased Q54 input RMS operands");
                }
                if (left_towers != right_towers) {
                    align_right = left_towers < right_towers;
                    const auto [target, source] = std::minmax(left_towers, right_towers);
                    const auto& site = rms_sites->take(ssa, step, align_right ? Q54RmsDropEdge::Right : Q54RmsDropEdge::Left,
                                                       align_right ? step.rhs : step.left, source, target);
                    // Same FLEXIBLEAUTO scalar lift, trim and drop as stock degree-one
                    // alignment, with a borrow at the real drop before metadata reset.
                    aligned = values[site.owner()]->Clone();
                    const auto scale = aligned->GetScalingFactor();
                    context->EvalMultInPlace(aligned, big(site.drop_input()) / scale / scale);
                    check_rms_owner(aligned, site.source, 2);
                    if (site.source > site.drop_input()) {
                        context->GetScheme()->LevelReduceInternalInPlace(aligned, site.source - site.drop_input());
                    }
                    delayed_rms->drop(context, *crypto, aligned, site, big(site.source), key_tag);
                }
            }
        }
        const auto& left = aligned && !align_right ? aligned : values[step.left];
        const bool raw = delayed_q54 && ssa >= 126 && ssa <= 133 && !modeled;
        if (raw) {
            if (ssa == 126) {
                check_continuation_state(context, left, 27, true);
                check_continuation_state(context, values[step.rhs], 24, true);
            } else {
                check_raw(left);
                if (is_binary(step.op)) {
                    check_raw(values[step.rhs]);  // EvalAdd does not verify scale.
                }
            }
        }
        const bool parity_site = parity && step_index == q54_parity_step;
        require(!parity_site || step.op == PackedOp::Rotate, "wrong Q54 parity operation");
        Ciphertext<DCRTPoly> result;
        switch (step.op) {
            case PackedOp::Add:
                if (aligned && !align_right) {
                    const auto* clone = aligned.get();
                    context->EvalAddInPlace(aligned, values[step.rhs]);
                    require(!delayed_rms || aligned.get() == clone, "Q54 input RMS left add replaced its clone");
                    result = std::move(aligned);
                } else {
                    const std::weak_ptr<CiphertextImpl<DCRTPoly>> clone(aligned);
                    result = context->EvalAdd(left, align_right ? aligned : values[step.rhs]);
                    aligned.reset();
                    require(!delayed_rms || clone.expired(), "Q54 input RMS right clone survived add");
                }
                break;
            case PackedOp::Multiply:
                keys.before(step_index, 0, 0);
                if (modeled) {
                    const auto& key = attention_execution->owner.borrow_attention_relin(context, attention_execution->phase);
                    result = eval_q54_attention_raw_product(context, left, align_right ? aligned : values[step.rhs],
                                                            aligned);
                    check_attention_owner(result, modeled->raw, 1, 3);
                    split_q54_product_relinearize(result, key, plan.rotation_basis);
                } else if (aligned) {
                    result = context->EvalMultNoRelin(left, align_right ? aligned : values[step.rhs]);
                    aligned.reset();
                    if (delayed_rms) {
                        check_rms_owner(result, step.towers + 1, 2, 3);
                    }
                    context->RelinearizeInPlace(result);
                } else {
                    result = context->EvalMult(left, values[step.rhs]);
                }
                break;
            case PackedOp::AddScalar: result = context->EvalAdd(left, step.coefficients.front()); break;
            case PackedOp::MultiplySlots:
                result = context->EvalMult(left, context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel()));
                break;
            case PackedOp::Negate: result = context->EvalNegate(left); break;
            case PackedOp::Rotate: {
                if (modeled) {
                    const auto count = modeled->rotation_count;
                    const auto shift = modeled->rotation_shift;
                    const auto& key = attention_execution->owner.borrow_attention_rotation(
                        context, attention_execution->phase, shift);
                    const auto index = context->FindAutomorphismIndex(shift);
                    result = split_q54_rotation(left, key, index, {}, plan.rotation_basis);
                    check_attention_owner(result, modeled->raw);
                    for (unsigned i = 1; i < count; ++i) {
                        auto next = split_q54_rotation(result, key, index, {}, plan.rotation_basis);
                        check_attention_owner(next, modeled->raw);
                        result = std::move(next);
                    }
                    break;
                }
                const auto count = physical_rotation_count(step.rhs, continuation, plan.rotation_basis);
                keys.before(step_index, 0, step.rhs / count);
                result = parity_site
                    ? parity->claim.rotate(context, parity->lineage, parity->phase, parity->group, parity->head,
                                           step_index, values.size(), count, left)
                    : context->EvalRotate(left, step.rhs / count);
                if (raw) {
                    check_raw(result);
                }
                if (rms_raw) {
                    check_rms_owner(result, 54, 2);
                }
                for (unsigned i = 1; i < count; ++i) {
                    keys.before(step_index, i, step.rhs / count);
                    result = context->EvalRotate(result, step.rhs / count);
                    if (raw) {
                        check_raw(result);
                    }
                    if (rms_raw) {
                        check_rms_owner(result, 54, 2);
                    }
                }
                break;
            }
            case PackedOp::AddSlots: {
                auto plaintext = context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel());
                result = context->EvalAdd(left, plaintext);
                break;
            }
        }
        if (raw) {
            require(result.use_count() == 1, "wrong Q54 delayed evaluator result owner");
            check_raw(result);
        }
        const bool drop_delayed = raw && ssa == 133;
        if (modeled) {
            if (!(modeled->raw == modeled->output)) {
                drop_attention(result, modeled->raw, modeled->output);
            } else {
                check_attention_owner(result, modeled->output);
            }
        } else if (delayed_rms) {
            const auto towers = Q54DelayedRms::towers(plan, ssa, rms_terminal);
            // Projection owns the terminal drop, including baby zero.
            if (Q54DelayedRms::output_drop(ssa, rms_terminal, rms_product)) {
                const auto& site = rms_sites->take(ssa, step, Q54RmsDropEdge::Output, ssa, towers + 1, towers);
                delayed_rms->drop(context, *crypto, result, site, big(site.source), key_tag);
            }
            check_rms_owner(result, towers, Q54DelayedRms::degree(ssa, rms_terminal));
        } else if (drop_delayed || (!raw && rms_product)) {
            context->GetScheme()->ModReduceInternalInPlace(result, 1);
        }
        if (!modeled && !delayed_rms && (!raw || drop_delayed)) {
            const auto level = basis_size - step.towers;
            const auto scale = crypto->GetScalingFactorReal(level);
            if (continuation) {
                check_continuation_state(context, result, step.towers, false);
            }
            require(ciphertext_towers(result) == step.towers && result->GetLevel() == level &&
                        result->GetNoiseScaleDeg() == 1 && std::abs(result->GetScalingFactor() / scale - 1) < 1e-12,
                    "packed operation differs from its scheduled CKKS state");
            if (drop_delayed) {
                const auto prime = crypto->GetModReduceFactor(23);
                require(prime == 4398239711233.0 && result->GetScalingFactor() == product_scale / prime,
                        "wrong Q54 delayed evaluator pre-reset scale");
            }
            result->SetScalingFactor(scale);
        }
        // Result allocation (including raw SSA 133) precedes last-use retirement.
        if (--uses[step.left] == 0) {
            values[step.left].reset();
        }
        if (is_binary(step.op) && --uses[step.rhs] == 0) {
            values[step.rhs].reset();
        }
        if (generated_stage && values.size() == static_cast<uint8_t>(*generated_stage)) {
            // Keep the full admitted liveness ledger; all other owners retire here.
            return result;
        }
        values.push_back(std::move(result));
        if (modeled) {
            const auto [operand, clone] = modeled_attention->post_drops.at(step_index);
            if (operand) {
                const uint32_t towers = clone ? 28 : 43;
                auto& owner = values.at(operand);
                require(uses[operand] == 1, "wrong Q54 modeled attention retained use");
                check_attention_owner(owner, {towers, 2});
                if (clone) {
                    auto fork = owner->Clone();
                    check_attention_owner(fork, {towers, 2});
                    for (std::size_t c = 0; c < 2; ++c) {
                        for (uint32_t i = 0; i < towers; ++i) {
                            require(&fork->GetElements()[c].GetElementAtIndex(i).GetValues()[0] !=
                                        &owner->GetElements()[c].GetElementAtIndex(i).GetValues()[0],
                                    "Q54 modeled attention weight fork shares backing");
                        }
                    }
                    drop_attention(fork, {towers, 2}, {towers - 1, 1});
                    owner = std::move(fork);
                } else {
                    drop_attention(owner, {towers, 2}, {towers - 1, 1});
                }
            }
        }
    }
    require(!generated_stage, "generated RMS terminal record was not reached");
    if (modeled_attention) {
        require(std::all_of(uses.begin(), uses.end(), [](uint32_t count) { return count == 0; }) &&
                    std::none_of(values.begin(), values.end() - 1, [](const auto& value) { return bool(value); }),
                "unfinished Q54 modeled attention owner");
    }
    if (delayed_rms) {
        require(rms_sites->exhausted() && std::all_of(uses.begin(), uses.end(), [](uint32_t count) { return count == 0; }) &&
                    std::none_of(values.begin(), values.end() - 1, [](const auto& value) { return bool(value); }) &&
                    values.back() && plan.steps.back().towers == 45,
                "unfinished Q54 input RMS schedule or owner");
    }
    return std::move(values.back());
}

bool admitted_rotation(const CryptoContext<DCRTPoly>& context, const std::vector<uint32_t>& indices,
                        uint32_t rotation) {
    const auto index = context->FindAutomorphismIndex(rotation);
    return std::find(indices.begin(), indices.end(), index) != indices.end();
}

std::vector<double> read_block_diagonals(std::istream& wire, uint32_t hidden,
                                         const CryptoContext<DCRTPoly>& context,
                                         const std::vector<uint32_t>& indices) {
    require(admitted_rotation(context, indices, PackedBlock::feature_stride) &&
                admitted_rotation(context, indices, PackedBlock::feature_stride * PackedBlock::baby_count),
            "dense projection rotation needs another key");
    std::vector<double> diagonals(hidden * hidden);
    for (auto& coefficient : diagonals) {
        coefficient = read_f64(wire, "short dense projection");
        require(coefficient >= -2 && coefficient <= 2, "dense projection coefficient outside the profile");
    }
    return diagonals;
}

constexpr uint32_t unary_dense_stride = 4;
constexpr uint32_t unary_dense_width = refresh_slots / unary_dense_stride;
constexpr uint32_t unary_dense_tiles = 2;

std::vector<uint32_t> operator_indices(const CryptoContext<DCRTPoly>& context, uint32_t slots, bool reduced,
                                        int32_t projection_rotation, UnaryMode unary,
                                        RotationBasis basis = RotationBasis::Standard) {
    require(basis == RotationBasis::Standard || unary == UnaryMode::Continuation,
            "composed key basis requires continuation");
    if (unary == UnaryMode::PostMlp42) {
        std::vector<uint32_t> indices;
        for (auto rotation : {32, 64, 256, 512, 2048}) {
            indices.push_back(context->FindAutomorphismIndex(rotation));
        }
        return indices;
    }
    if (unary == UnaryMode::Continuation) {
        std::vector<uint32_t> indices;
        for (auto rotation : {-32, 1, 4, 32, 64, 256, 512, 2048}) {
            const auto index = context->FindAutomorphismIndex(physical_shift(rotation, basis));
            if (std::find(indices.begin(), indices.end(), index) == indices.end()) {
                indices.push_back(index);
            }
        }
        return indices;
    }
    if (unary != UnaryMode::Dense && !composed_attention(unary)) {
        return refresh_role_indices(context, slots, reduced, projection_rotation);
    }
    // Keys for the interleaved RMSNorm axis and the dense baby/giant steps.
    std::vector<uint32_t> indices;
    for (auto rotation : {4, 16, 32, 64, 256, 512}) {
        indices.push_back(context->FindAutomorphismIndex(rotation));
    }
    if (composed_attention(unary)) {
        for (auto rotation : {1, -32, 1024, 2048}) {
            indices.push_back(context->FindAutomorphismIndex(rotation));
        }
    }
    return indices;
}

struct DenseProjectionPlan {
    std::vector<double> diagonals;
    std::vector<double> biases;
    uint32_t rows;
};

DenseProjectionPlan read_unary_dense(std::istream& wire, uint32_t rows) {
    DenseProjectionPlan projection{
        std::vector<double>(unary_dense_tiles * unary_dense_width * unary_dense_width * rows),
        std::vector<double>(unary_dense_tiles * refresh_slots),
        rows,
    };
    for (auto& coefficient : projection.diagonals) {
        coefficient = read_f64(wire, "short unary dense projection");
        require(coefficient >= -2 && coefficient <= 2, "unary dense coefficient outside the profile");
    }
    for (auto& bias : projection.biases) {
        bias = read_f64(wire, "short unary dense bias");
        require(bias >= -256 && bias <= 256, "unary dense bias outside the profile");
    }
    return projection;
}

using DenseBabies = std::array<std::remove_const_t<ConstCiphertext<DCRTPoly>>, PackedBlock::baby_count>;

void accumulate_dense_babies(const CryptoContext<DCRTPoly>& context, const DenseBabies& babies,
                             const double* diagonals, uint32_t rows, uint32_t width, uint32_t stride,
                             bool row_dependent, std::vector<Ciphertext<DCRTPoly>>& tiles, OperatorKeys keys = {}) {
    constexpr auto baby_count = PackedBlock::baby_count;
    const auto& input = babies.front();
    const auto tile_width = refresh_slots / stride;
    const auto coefficient_rows = row_dependent ? rows : 1;
    std::vector<double> slots(refresh_slots);
    const auto towers = ciphertext_towers(input) - 1;
    for (auto& tile : tiles) {
        Ciphertext<DCRTPoly> sum;
        for (uint32_t giant = width / baby_count; giant-- > 0;) {
            if (sum) {
                keys.before(giant, 1, stride * baby_count);
                sum = context->EvalRotate(sum, stride * baby_count);
            }
            for (uint32_t baby = 0; baby < baby_count; ++baby) {
                const auto offset = (giant * baby_count + baby) * tile_width * coefficient_rows;
                for (uint32_t feature = 0; feature < tile_width; ++feature) {
                    const auto coefficients = diagonals + offset + feature * coefficient_rows;
                    if (row_dependent) {
                        std::copy_n(coefficients, rows, slots.begin() + feature * stride);
                    } else {
                        std::fill_n(slots.begin() + feature * stride, rows, *coefficients);
                    }
                }
                if (std::none_of(slots.begin(), slots.end(), [](double value) { return value != 0; })) {
                    continue;
                }
                const auto plaintext = context->MakeCKKSPackedPlaintext(slots, 1, input->GetLevel());
                auto term = context->EvalMult(babies[baby], plaintext);
                sum = sum ? context->EvalAdd(sum, term) : std::move(term);
            }
        }
        diagonals += tile_width * width * coefficient_rows;
        if (!sum) {
            const auto zero = context->MakeCKKSPackedPlaintext(std::vector<double>(refresh_slots), 1, input->GetLevel());
            sum = context->EvalMult(input, zero);
        }
        context->GetScheme()->ModReduceInternalInPlace(sum, 1);
        require(ciphertext_towers(sum) == towers && sum->GetNoiseScaleDeg() == 1,
                 "dense projection differs from its scheduled basis");
        tile = tile ? context->EvalAdd(tile, sum) : std::move(sum);
    }
}

void accumulate_dense_projection(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> input,
                                  const double* diagonals, uint32_t rows, uint32_t width, uint32_t stride,
                                  bool row_dependent,
                                  std::vector<Ciphertext<DCRTPoly>>& tiles, OperatorKeys keys = {}) {
    DenseBabies babies{std::move(input)};
    for (uint32_t baby = 1; baby < babies.size(); ++baby) {
        keys.before(baby, 0, stride);
        babies[baby] = context->EvalRotate(babies[baby - 1], stride);
    }
    accumulate_dense_babies(context, babies, diagonals, rows, width, stride, row_dependent, tiles, keys);
}

std::vector<Ciphertext<DCRTPoly>> evaluate_unary_dense(const CryptoContext<DCRTPoly>& context,
                                                        ConstCiphertext<DCRTPoly> input,
                                                        const DenseProjectionPlan& projection) {
    std::vector<Ciphertext<DCRTPoly>> tiles(unary_dense_tiles);
    accumulate_dense_projection(context, input, projection.diagonals.data(), projection.rows,
                                unary_dense_width, unary_dense_stride, true, tiles);
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    for (std::size_t tile = 0; tile < tiles.size(); ++tile) {
        require(tiles[tile] != nullptr, "empty unary dense projection tile");
        const auto bias = projection.biases.begin() + tile * refresh_slots;
        const auto level = tiles[tile]->GetLevel();
        const auto scale = crypto->GetScalingFactorReal(level);
        require(std::abs(tiles[tile]->GetScalingFactor() / scale - 1) < 1e-12,
                "unary dense projection differs from nominal scale");
        tiles[tile]->SetScalingFactor(scale);
        auto plaintext = context->MakeCKKSPackedPlaintext(std::vector<double>(bias, bias + refresh_slots), 1, level);
        tiles[tile] = context->EvalAdd(tiles[tile], plaintext);
    }
    return tiles;
}

using ProjectionDiagonals = std::array<std::vector<double>, 2>;

ProjectionDiagonals read_projection_diagonals(std::istream& wire, uint32_t slots) {
    ProjectionDiagonals diagonals;
    for (auto& diagonal : diagonals) {
        diagonal.resize(slots);
        for (auto& value : diagonal) {
            value = read_f64(wire, "short public projection diagonal");
            require(value >= -1 && value <= 1, "public projection coefficient outside the profile");
        }
    }
    return diagonals;
}

Ciphertext<DCRTPoly> packed_projection(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> input,
                                       int32_t rotation, const ProjectionDiagonals& diagonals) {
    const auto level = input->GetLevel();
    const auto term = [&](ConstCiphertext<DCRTPoly> ciphertext, const std::vector<double>& coefficients) {
        return context->EvalMult(ciphertext, context->MakeCKKSPackedPlaintext(coefficients, 1, level));
    };
    auto projection = context->EvalAdd(term(input, diagonals[0]),
                                       term(context->EvalRotate(input, rotation), diagonals[1]));
    context->GetScheme()->ModReduceInternalInPlace(projection, 1);
    require(ciphertext_towers(projection) == entry_towers && projection->GetNoiseScaleDeg() == 1,
            "packed projection did not reach the residual level");
    return projection;
}

uint32_t terminal_towers(bool reduced) {
    // Iterative correction consumes an additional tower before the square.
    return reduced ? 4 : 3;
}

std::size_t packed_output_count(const PackedBlock& block, UnaryMode unary) {
    if (composed_attention(unary)) {
        return block.tiles();
    }
    return block.heads ? block.outputs() : (unary == UnaryMode::None ? 1 : 2);
}

uint32_t packed_output_towers(bool reduced, const PackedBlock& block, UnaryMode unary, std::size_t index) {
    if (unary == UnaryMode::PostMlp42) {
        return index % 2 == 0 ? post_mlp_norm_towers : entry_towers;
    }
    if (unary == UnaryMode::Dense || composed_attention(unary)) {
        return entry_towers;
    }
    const auto signed_tiles = block.heads ? block.tiles() : static_cast<uint32_t>(unary == UnaryMode::Refresh);
    return terminal_towers(reduced) + (index % packed_output_count(block, unary) < signed_tiles);
}

char packed_admission(std::size_t phases, bool resident_kv, const PackedBlock& block, UnaryMode unary) {
    if (unary == UnaryMode::PostMlp42) {
        return 127;  // v2: evaluator challenge follows plan admission
    }
    if (unary == UnaryMode::Continuation) {
        return 101;
    }
    if (unary == UnaryMode::ComposedAttention) {
        return 88 + block.heads * 2 + block.groups;
    }
    if (unary != UnaryMode::None) {
        return (unary == UnaryMode::Dense ? 84 : 80) + phases;
    }
    if (block.evaluator_centered) {
        return 40 + block.heads * 2 + block.groups;
    }
    return block.heads ? 8 + block.heads * 2 + block.groups : (phases == two_decode_phases ? 3 : 1) + resident_kv;
}

bool valid_refresh_schedule(std::size_t phases, bool packed_inputs, bool resident_kv) {
    return packed_inputs ? phases == residual_phases || phases == two_decode_phases
                         : !resident_kv && phases == residual_phases;
}

// Identity has its own admission byte and frame namespace; arm fixes the CKKS
// profile (including level, degree and slot count). No plan or evaluation keys.
constexpr char identity_admission = 126;
constexpr std::array<uint32_t, 2> identity_towers{post_mlp_input_towers, post_mlp_norm_towers};
constexpr uint32_t identity_frame = 0x49440000;
using IdentityClock = std::chrono::steady_clock;

void report_identity_timing(const char* role, IdentityClock::time_point started, IdentityClock::time_point ready) {
    const auto ns = [](auto t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    };
    std::cerr << "CKKS identity " << role << ": start_ns=" << ns(started)
              << " setup_end_ns=" << ns(ready) << " work_end_ns=" << ns(IdentityClock::now()) << '\n';
    report_continuation_peak(role);
}

CryptoContext<DCRTPoly> prepare_identity_context(const char* role, bool evaluator,
                                                 RotationBasis basis = RotationBasis::Standard) {
    require_refresh_memory_limit(evaluator, false);
    set_continuation_threads(role, 1);
    auto context = prepare_refresh_context(true, false, false, false, false, true, q54_profile(basis));
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    require(params->GetCKKSDataType() == REAL && params->GetScalingTechnique() == FLEXIBLEAUTO,
            "wrong identity CKKS profile");
    check_continuation_scales(context, q54_profile(basis).scale_modulus);
    require_no_evaluation_keys();
    return context;
}

std::string digest_hex(const pllm::openfhe::RecordDigest& digest) {
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (auto byte : digest) {
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
    }
    return hex;
}

pllm::openfhe::RecordDigest generated_digest_bytes(const std::string& bytes) {
    pllm::openfhe::RecordDigest digest;
    require(blake2b(digest.data(), digest.size(), bytes.data(), bytes.size(), nullptr, 0) == 0,
            "could not hash generated identity fixture");
    return digest;
}

std::string generated_digest(const std::string& bytes) {
    return digest_hex(generated_digest_bytes(bytes));
}

std::string generated_digest(const double* inputs, std::size_t words) {
    std::ostringstream fixture(std::ios::binary);
    for (std::size_t i = 0; i < words; ++i) {
        write_f64(fixture, inputs[i]);
    }
    return generated_digest(fixture.str());
}

// BLAKE2b-256 of the ordered two-phase generated fixture and baseline full plan.
constexpr char rms_fixture_digest[] = "a7ca5a80e7371c1ebe1c1b79836862bf5e6f4b3115a2ff94e8c65be9b6fbf59c";
constexpr char rms_plan_digest[] = "c9e2b304ff00f65f9db4dc054fa8eb0bed7e51f010edd1e56cb61a1b302233a9";
constexpr std::size_t rms_plan_bytes = 2655970;
constexpr std::size_t rms_selector_bytes = 3;

struct GeneratedEpoch {
    char admit;
    char bound;
    std::size_t selector_bytes;
    const char* domain;
    const char* label;
    static constexpr std::size_t challenge_bytes = 32;
    static constexpr std::size_t epoch_bytes = 32;

    struct Binding {
        std::string tag;
        pllm::openfhe::RecordDigest session;
    };

    std::string error(const char* detail) const { return std::string(label) + detail; }

    pllm::openfhe::RecordDigest confirmation(const std::string& admission, const std::string& tag) const {
        return generated_digest_bytes(domain + admission + tag);
    }

    void check_tag(const std::string& tag) const {
        require(tag.size() == epoch_bytes && tag.find_first_not_of("0123456789abcdef") == std::string::npos,
                (std::string("invalid ") + label + " key epoch").c_str());
    }

    static bool read_exact(int fd, char* bytes, std::size_t size) {
        return pllm::openfhe::read_pipe_exact(fd, bytes, size);
    }

    static bool read_exact(std::istream& input, char* bytes, std::size_t size) {
        return static_cast<bool>(input.read(bytes, size));
    }

    template <typename Input>
    bool read_binding(Input&& input, std::string& received, const std::string& expected) const {
        // Check selector first: different RMS arms can carry different binding lengths.
        return read_exact(input, received.data(), selector_bytes) &&
               received.compare(0, selector_bytes, expected, 0, selector_bytes) == 0 &&
               read_exact(input, received.data() + selector_bytes, received.size() - selector_bytes) &&
               received.compare(0, expected.size(), expected) == 0;
    }

    template <typename Input>
    std::string read_admission(Input&& input, const std::string& expected) const {
        std::string received(expected.size() + challenge_bytes, '\0');
        char marker = 0;
        require(read_exact(input, &marker, 1) && marker == admit && read_binding(input, received, expected),
                error(" evaluator binding mismatch").c_str());
        return received;
    }

    template <typename Input>
    pllm::openfhe::RecordDigest bind_client(std::ostream& request, Input&& input,
                                          const std::string& admission, const std::string& tag) const {
        check_tag(tag);
        require(static_cast<bool>(request.write(admission.data(), admission.size()).write(tag.data(), tag.size()).flush()),
                error(" could not bind admission to key epoch").c_str());
        std::array<char, 64> actual;
        const auto session = confirmation(admission, tag);
        const auto expected = digest_hex(session);
        char marker = 0;
        require(read_exact(input, &marker, 1) && marker == bound && read_exact(input, actual.data(), actual.size()) &&
                    std::equal(actual.begin(), actual.end(), expected.begin()),
                error(" evaluator did not confirm the key epoch binding").c_str());
        return session;
    }

    template <typename Input>
    Binding confirm_evaluator(const std::string& admission, Input&& input, std::ostream& reply) const {
        require(static_cast<bool>(reply.put(admit).write(admission.data(), admission.size()).flush()),
                error(" could not send admission").c_str());
        std::string echo(admission.size(), '\0');
        require(read_binding(input, echo, admission), error(" client binding mismatch").c_str());
        std::string tag(epoch_bytes, '\0');
        require(read_exact(input, tag.data(), tag.size()),
                (std::string("invalid ") + label + " key epoch").c_str());
        check_tag(tag);
        const auto session = confirmation(admission, tag);
        require(static_cast<bool>((reply.put(bound) << digest_hex(session)).flush()),
                error(" could not confirm key epoch binding").c_str());
        return {std::move(tag), session};
    }

    template <typename Input>
    Binding bind_evaluator_session(std::string admission, Input&& input, std::ostream& reply) const {
        const auto offset = admission.size();
        admission.resize(offset + challenge_bytes);
        {
            std::ifstream random("/dev/urandom", std::ios::binary);
            require(static_cast<bool>(random.read(admission.data() + offset, challenge_bytes)),
                    error(" challenge unavailable").c_str());
        }
        return confirm_evaluator(admission, input, reply);
    }

    std::string bind_evaluator(std::string admission) const {
        return bind_evaluator_session(std::move(admission), STDIN_FILENO, std::cout).tag;
    }
};

constexpr GeneratedEpoch rms_epoch{125, 124, rms_selector_bytes, "pllm-openfhe-generated-rms-epoch-v1:",
                                    "generated RMS"};
constexpr GeneratedEpoch composed_gain_epoch{123, 122, 1, "pllm-openfhe-composed-gain-epoch-v1:",
                                               "generated composed gain"};
constexpr GeneratedEpoch private_reply_epoch{121, 120, 1, "pllm-openfhe-private-reply-epoch-v1:",
                                             "generated mixed composed gain"};
constexpr std::array<std::pair<uint32_t, uint32_t>, pllm::openfhe::ReplyTranscript::phases> mixed_schedule{{
    {4, 4}, {5, 1}, {6, 1},
}};
constexpr auto mixed_fixture_digest = "36bf3ccbe0c73238d9cadf7e69816306dd8904bc669614a910df7fcfdfadd350";

struct ComposedGain {
    uint8_t arm;
    std::size_t plan_bytes;
    const char* plan_digest;
    uint16_t rms_records;
    uint32_t reduction_gain;
    const char* fixture_digest = rms_fixture_digest;
    bool private_reply = false;

    std::size_t phases() const { return private_reply ? mixed_schedule.size() : residual_phases; }
    const GeneratedEpoch& epoch() const { return private_reply ? private_reply_epoch : composed_gain_epoch; }
    uint32_t rows(std::size_t phase) const {
        return private_reply ? mixed_schedule.at(phase).second : PackedBlock::max_rows;
    }

    std::string binding() const {
        return std::string(1, static_cast<char>(arm)) + fixture_digest + plan_digest;
    }
};

const ComposedGain& composed_gain(uint8_t arm) {
    static constexpr ComposedGain arms[] = {
        {0, rms_plan_bytes, rms_plan_digest, 114, 1},
        {1, 2656018, "8ac410b4fe52e9e7fe349e80953fae6f40278fba11cbc3a7c3ec2bddf9368b33", 118, 16},
        {2, 2656018, "301f721ca48b98c512f8dfc645d14518922e395e7c84d1c620ed85129d865ea6", 118, 16},
        {3, 2656042, "bd5a8c52ec3e4b250dc003378b24169ed0c54caeff6dd43f494628f5eabce4cc", 120, 64},
        {4, 3639880, "037e7e516afc49652b5086494c5cb508bf15b6848cb5e73d129367b83d488421", 118, 16,
          mixed_fixture_digest, true},
        {5, 3639916, "b155f8120087d43be20867001e429866933d85a6482286f0c1a6636b74847e7d", 120, 64,
          mixed_fixture_digest, true},
    };
    require(arm < sizeof(arms) / sizeof(arms[0]), "invalid generated composed gain arm");
    return arms[arm];
}

pllm::openfhe::ReplyTranscript private_reply_transcript(
    const CryptoContext<DCRTPoly>& context, const std::string& binding, const std::string& epoch) {
    return {binding, epoch, {ciphertext_basis(context, post_mlp_norm_towers), ciphertext_basis(context, entry_towers)}};
}

std::string read_generated_payload(std::istream& plan, std::size_t size, std::string_view digest, const char* error) {
    std::string bytes(size, '\0');
    require(static_cast<bool>(plan.read(bytes.data(), bytes.size())) &&
                plan.peek() == std::char_traits<char>::eof() && !plan.bad() && generated_digest(bytes) == digest,
            error);
    return bytes;
}

std::string read_generated_plan(int plan_fd, std::size_t size, const char* digest, const char* error) {
    std::ifstream plan("/dev/fd/" + std::to_string(plan_fd), std::ios::binary);
    require(plan.is_open() && close(plan_fd) == 0, "could not open generated plan");
    return read_generated_payload(plan, size, digest, error);
}

void select_generated_scratch(int scratch_fd, const char* disk_error, const char* directory_error,
                              bool close_descriptor = true) {
    // Recheck the pinned device, then use the directory even if its original pathname changes.
    constexpr uint64_t scratch_floor = uint64_t{3} << 30;
    struct statvfs scratch{};
    require(fstatvfs(scratch_fd, &scratch) == 0 && scratch.f_frsize > 0 &&
                scratch.f_bavail >= (scratch_floor - 1) / scratch.f_frsize + 1, disk_error);
    require(fchdir(scratch_fd) == 0 && (!close_descriptor || close(scratch_fd) == 0) &&
                setenv("TMPDIR", ".", 1) == 0, directory_error);
}

void identity_client(const double* inputs, double* decoded, int send, int receive) {
    const auto started = IdentityClock::now();
    // Pin both fixture arms, including their order and all zero padding.
    const auto hex = generated_digest(inputs, identity_towers.size() * refresh_slots);
    require(hex == "ac778963e0d11e6196db7d74bc69c2dea4565877318ca0eaa404c02bae687eb1" ||
                hex == "d74804f2fda843259109fe8891b46ec5a6de1f5b7639225696b9f27dc069696a",
            "identity input does not match either generated fixture");
    auto context = prepare_identity_context("identity client", false);
    std::array<char, 32> challenge;
    require(pllm::openfhe::read_pipe_admission(receive, identity_admission, challenge),
            "identity evaluator did not admit the fixture");
    std::ifstream reply("/dev/fd/" + std::to_string(receive), std::ios::binary);
    require(reply.is_open() && close(receive) == 0, "could not open identity reply pipe");
    auto keys = context->KeyGen();
    require(keys.good(), "identity key generation failed");
    keys.publicKey.reset();
    const auto& tag = keys.secretKey->GetKeyTag();
    require(tag.size() == 32, "invalid identity key epoch length");
    std::ofstream request("/dev/fd/" + std::to_string(send), std::ios::binary);
    require(request.is_open() && close(send) == 0, "could not open identity request pipe");
    require(static_cast<bool>(request.write(challenge.data(), challenge.size()).write(tag.data(), tag.size())),
            "could not write identity request binding");
    const auto ready = IdentityClock::now();
    std::array<pllm::openfhe::RecordDigest, identity_towers.size()> sent;
    for (uint32_t arm = 0; arm < identity_towers.size(); ++arm) {
        const auto towers = identity_towers[arm];
        const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - towers;
        const auto* first = inputs + arm * refresh_slots;
        // Match the actual composed terminal declaration: packed evaluation
        // checks degree one and sets GetScalingFactorReal(level) after each op.
        // Encode with this scale at the target level, never relabel coefficients.
        const auto plaintext = context->MakeCKKSPackedPlaintext(
            std::vector<double>(first, first + refresh_slots), 1, level, nullptr, refresh_slots);
        const auto encrypted = context->Encrypt(keys.secretKey, plaintext);
        sent[arm] = pllm::openfhe::write_bound_ciphertext_frame(request, identity_frame + arm, tag,
            *ciphertext_basis(context, towers), [&](std::ostream& frame) {
                write_refresh_ciphertext(frame, context, encrypted, towers, refresh_slots, true);
            });
        std::cerr << "CKKS identity arm=" << arm << " slots=" << encrypted->GetSlots()
                  << " level=" << encrypted->GetLevel() << " towers=" << towers
                  << " degree=" << encrypted->GetNoiseScaleDeg() << " scale="
                  << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << encrypted->GetScalingFactor() << '\n';
    }
    request.close();
    require(!request.fail(), "could not finish identity request");
    for (uint32_t arm = 0; arm < identity_towers.size(); ++arm) {
        const auto towers = identity_towers[arm];
        Ciphertext<DCRTPoly> encrypted;
        const auto returned = pllm::openfhe::read_bound_ciphertext_frame(reply, identity_frame + arm, tag,
            *ciphertext_basis(context, towers), [&](std::istream& frame) {
                encrypted = read_refresh_ciphertext(frame, context, tag, towers, refresh_slots, true);
            });
        require(returned == sent[arm], "identity reply differs from the exact input ciphertext");
        Plaintext plaintext;
        require(context->Decrypt(keys.secretKey, encrypted, &plaintext).isValid, "identity decryption failed");
        const auto actual = plaintext->GetRealPackedValue();
        require(actual.size() == refresh_slots, "wrong identity decoded slot count");
        std::copy(actual.begin(), actual.end(), decoded + arm * refresh_slots);
    }
    pllm::openfhe::require_end_of_key_stream(reply);
    keys.secretKey.reset();
    require_no_evaluation_keys();
    report_identity_timing("client", started, ready);
}

void identity_evaluator() {
    const auto started = IdentityClock::now();
    auto context = prepare_identity_context("identity evaluator", true);
    std::array<char, 32> challenge, received;
    {
        std::ifstream random("/dev/urandom", std::ios::binary);
        require(static_cast<bool>(random.read(challenge.data(), challenge.size())), "identity challenge unavailable");
    }
    // Anonymous inherited pipes authenticate the local roles. The challenge
    // binds the live admission; the record digest checks exact echo, not identity.
    require(static_cast<bool>(std::cout.put(identity_admission).write(challenge.data(), challenge.size()).flush()),
            "could not admit identity fixture");
    const auto ready = IdentityClock::now();
    std::ifstream request("/dev/stdin", std::ios::binary);
    std::string tag(32, '\0');
    require(static_cast<bool>(request.read(received.data(), received.size()).read(tag.data(), tag.size())) &&
                received == challenge && tag.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid identity request binding");
    std::array<Ciphertext<DCRTPoly>, identity_towers.size()> records;
    for (uint32_t arm = 0; arm < records.size(); ++arm) {
        records[arm] = read_refresh_ciphertext(request, context, tag, identity_towers[arm], refresh_slots, true);
    }
    pllm::openfhe::require_end_of_key_stream(request);
    for (uint32_t arm = 0; arm < records.size(); ++arm) {
        write_refresh_ciphertext(std::cout, context, records[arm], identity_towers[arm], refresh_slots, true);
        records[arm].reset();
    }
    require(static_cast<bool>(std::cout.flush()), "could not finish identity reply");
    require_no_evaluation_keys();
    report_identity_timing("evaluator", started, ready);
}

void refresh_client(const double* inputs, double* decoded, int send, int receive, bool reduced,
                    int32_t projection_rotation, bool packed_inputs, bool resident_kv, std::size_t phases,
                    const PackedBlock& block, UnaryMode unary, const ComposedGain* gain = nullptr) {
    const bool private_reply = gain && gain->private_reply;
    OwnedProbeFd private_receive(private_reply ? receive : -1);
    const auto admission = gain ? gain->epoch().read_admission(receive, gain->binding()) : std::string{};
    require_refresh_memory_limit(false, reduced);
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const bool composed = composed_attention(unary);
    const bool post_mlp = unary == UnaryMode::PostMlp42;
    const bool leveled = block.continuation || post_mlp;
    const auto context = prepare_refresh_context(true, reduced, unary != UnaryMode::Dense && !composed && !post_mlp,
                                                  composed, block.continuation, post_mlp);
    if (leveled) {
        check_continuation_scales(context, post_mlp ? 42 : 43);
    }
    const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - entry_towers;
    const auto indices = operator_indices(context, slots, reduced, projection_rotation, unary);
    std::array<char, 32> challenge{};
    if (packed_inputs && !gain) {
        std::array<char, 0> payload;
        const auto marker = packed_admission(phases, resident_kv, block, unary);
        require(post_mlp ? pllm::openfhe::read_pipe_admission(receive, marker, challenge)
                         : pllm::openfhe::read_pipe_admission(receive, marker, payload),
                "evaluator did not admit the packed plan");
    }
    auto keys = context->KeyGen();
    if (gain) {
        require(keys.good(), "generated composed gain key generation failed");
    }
    if (leveled) {
        keys.publicKey.reset();
    }
    std::ofstream request("/dev/fd/" + std::to_string(send), std::ios::binary);
    require(request.is_open(), "could not open refresh request pipe");
    require(close(send) == 0, "could not close original refresh request descriptor");
    pllm::openfhe::RecordDigest session{};
    if (gain) {
        session = gain->epoch().bind_client(request, receive, admission, keys.secretKey->GetKeyTag());
    } else if (post_mlp) {
        const auto& tag = keys.secretKey->GetKeyTag();
        require(tag.size() == 32, "invalid client epoch length");
        require(static_cast<bool>(request.write(challenge.data(), challenge.size()).write(tag.data(), tag.size())),
                "could not write local request binding");
    }
    write_refresh_keys(request, keys.secretKey, indices, leveled);
    if (leveled) {
        report_continuation_peak("client keys retired");
    }
    const char* replay_fault = post_mlp ? std::getenv("PLLM_OPENFHE_TEST_SUBSTITUTE_POST_MLP_REPLAY") : nullptr;
    std::array<pllm::openfhe::RecordDigest, mixed_schedule.size()> input_digests;
    const auto& tag = keys.secretKey->GetKeyTag();
    const auto encrypt_operand = [&](const double* start, uint32_t towers, bool replay = false,
                                     bool substitute = false, uint32_t phase = 0) {
        const auto plaintext = context->MakeCKKSPackedPlaintext(
            std::vector<double>(start, start + slots), 1, level + entry_towers - towers);
        auto ciphertext = leveled ? context->Encrypt(keys.secretKey, plaintext)
                                  : context->Encrypt(keys.publicKey, plaintext);
        const auto emit = [&] {
            if (private_reply) {
                return pllm::openfhe::write_bound_ciphertext_frame(request, phase, tag,
                    *ciphertext_basis(context, towers), [&](std::ostream& frame) {
                        write_refresh_ciphertext(frame, context, ciphertext, towers, slots, leveled);
                    });
            }
            write_refresh_ciphertext(request, context, ciphertext, towers, slots, leveled);
            return pllm::openfhe::RecordDigest{};
        };
        const auto digest = emit();
        if (private_reply) {
            input_digests[phase] = digest;
        }
        if (replay) {
            if (substitute) {
                // Test only: release the first owner before re-encrypting the
                // exact same plaintext at the same level under the same key.
                ciphertext.reset();
                ciphertext = context->Encrypt(keys.secretKey, plaintext);
            }
            emit();
        }
    };
    const double* block_input = inputs;
    for (std::size_t phase = 0; phase < phases; ++phase) {
        if (composed) {
            encrypt_operand(block_input, unary_towers(unary));
            block_input += slots;
            for (uint32_t tile = 0; tile < block.tiles(); ++tile) {
                encrypt_operand(block_input, block.residual_towers());
                block_input += slots;
            }
            continue;
        }
        if (unary != UnaryMode::None) {
            encrypt_operand(inputs + phase * slots, unary_towers(unary), post_mlp,
                            phase == 1 && replay_fault && std::strcmp(replay_fault, "1") == 0, phase);
            continue;
        }
        if (block.heads) {
            const auto emit = [&](uint32_t towers) {
                encrypt_operand(block_input, towers);
                block_input += slots;
            };
            for (uint32_t group = 0; group < block.groups; ++group) {
                emit(block.score_towers());
                emit(block.value_towers());
                if (phase == 0 && block.anchors()) {
                    emit(block.score_towers());
                }
            }
            for (uint32_t head = 0; head < block.heads; ++head) {
                emit(block.score_towers());
                if (!block.evaluator_centered) {
                    emit(PackedBlock::shift_towers);
                }
            }
            for (uint32_t tile = 0; tile < block.tiles(); ++tile) {
                emit(entry_towers);
            }
            continue;
        }
        const bool projected = projection_rotation != 0;
        const auto* start = inputs + phase * (projected || packed_inputs ? 4 : 2) * slots;
        if (packed_inputs) {
            for (uint32_t operand = 0; operand < packed_input_count; ++operand) {
                encrypt_operand(start + operand * slots, packed_input_towers);
            }
            encrypt_operand(start + packed_input_count * slots, entry_towers);
            if (resident_kv && phase == 0) {
                const auto fixture_end = (packed_input_count + 1) * phases * slots;
                encrypt_operand(inputs + fixture_end, packed_input_towers);
            }
        } else {
            encrypt_operand(start, projected ? entry_towers + 1 : entry_towers);
            encrypt_operand(start + slots, entry_towers);
        }
        if (projected) {
            for (const auto* coefficient = start + 2 * slots; coefficient != start + 4 * slots; ++coefficient) {
                write_f64(request, *coefficient);
            }
        }
    }
    request.close();
    require(!request.fail(), "could not finish refresh request");
    if (leveled) {
        report_continuation_peak("client ingress closed");
    }

    const auto outputs_per_phase = packed_output_count(block, unary);
    const auto outputs = phases * outputs_per_phase;
    const auto decode = [&](std::istream& frame, std::size_t i) {
        // Block mode returns the signed residual and its square as two
        // terminal outputs. Neither is opened before the evaluator finishes.
        const auto towers = packed_output_towers(reduced, block, unary, i);
        const auto ciphertext = read_refresh_ciphertext(frame, context, tag, towers, slots, leveled);
        Plaintext plaintext;
        try {
            require(context->Decrypt(keys.secretKey, ciphertext, &plaintext).isValid,
                    "refresh terminal decryption failed");
        } catch (const std::exception& error) {
            throw std::runtime_error("refresh terminal output " + std::to_string(i) + ": " + error.what());
        }
        const auto actual = plaintext->GetRealPackedValue();
        require(actual.size() == slots, "wrong refresh terminal slot count");
        std::copy(actual.begin(), actual.end(), decoded + i * slots);
    };
    if (private_reply) {
        {
            pllm::openfhe::PipeInputBuffer buffer(private_receive.get());
            std::istream reply(&buffer);
            pllm::openfhe::receive_private_reply(
                reply, private_reply_transcript(context, digest_hex(session), tag), input_digests,
                [&] { private_receive.close_checked("could not close private reply descriptor"); }, decode);
        }
    } else {
        std::ifstream reply("/dev/fd/" + std::to_string(receive), std::ios::binary);
        require(reply.is_open(), "could not open refresh reply pipe");
        require(close(receive) == 0, "could not close original refresh reply descriptor");
        for (std::size_t i = 0; i < outputs; ++i) {
            decode(reply, i);
        }
        pllm::openfhe::require_end_of_key_stream(reply);
    }
    if (leveled) {
        report_continuation_peak("client terminal decoded");
    }
}

struct ResidentKV {
    Ciphertext<DCRTPoly> key, value, negative_anchor;

    void append(const CryptoContext<DCRTPoly>& context, Ciphertext<DCRTPoly> next_k, Ciphertext<DCRTPoly> next_v,
                ConstCiphertext<DCRTPoly> anchor) {
        if (!key) {
            key = std::move(next_k);
            value = std::move(next_v);
            if (anchor) {
                negative_anchor = context->EvalNegate(anchor);
            }
        } else {
            key = context->EvalAdd(key, next_k);
            value = context->EvalAdd(value, next_v);
        }
    }
};

enum class AttentionOperand { Query, Key, Value };

Ciphertext<DCRTPoly> repack_attention_operand(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> source,
                                              AttentionOperand operand, uint32_t lane, uint32_t half, uint32_t rows,
                                              uint32_t prefix, const PackedBlock& block) {
    constexpr auto stride = PackedBlock::feature_stride;
    constexpr auto row_stride = PackedBlock::max_rows;
    constexpr auto positions = stride / row_stride;
    constexpr auto half_slots = refresh_slots / 2;
    const bool query = operand == AttentionOperand::Query;
    const bool value = operand == AttentionOperand::Value;
    const auto towers = value ? block.value_towers() : block.score_towers();
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto source_level = crypto->GetElementParams()->GetParams().size() - towers - 1;
    auto input = source->GetLevel() < source_level
        ? context->GetScheme()->LevelReduceInternal(source, source_level - source->GetLevel()) : source;
    require(input->GetLevel() == source_level && input->GetNoiseScaleDeg() == 1,
             "attention layout input differs from its scheduled basis");
    const auto nominal = crypto->GetScalingFactorReal(source_level);
    // Dropping towers leaves the encoded scale unchanged. FLEXIBLEAUTO
    // records the nominal scale on plaintext multiplication, so compensate
    // the encoded value in the mask rather than adjusting that metadata.
    const auto scale_correction = nominal / input->GetScalingFactor();
    require(std::abs(scale_correction - 1) < (block.continuation ? 1e-4 : 1e-6),
            "attention layout input scale differs from its profile");
    const auto gain = (query ? 1.0 / 16 : (value ? 1.0 : 1.0 / 8)) * scale_correction;

    // Each feature has a 32-slot plane with one four-slot lane per head.
    // Bring the selected lane to diagonal zero of the first half. The
    // following public linear map routes only that lane and costs one level.
    auto lane_input = half ? context->EvalRotate(input, half_slots) : input;
    if (lane >= row_stride) {
        lane_input = context->EvalRotate(lane_input, row_stride * row_stride);
    }
    for (uint32_t step = 0; step < lane % row_stride; ++step) {
        lane_input = context->EvalRotate(lane_input, row_stride);
    }
    input.reset();

    // Source-minus-destination offsets are in [-31, 3]. Evaluate the
    // diagonal map with unit baby steps and four-slot giant steps.
    std::array<std::vector<double>, stride + row_stride> coefficients;
    for (uint32_t diagonal = 0; diagonal < positions; ++diagonal) {
        for (uint32_t row = 0; row < row_stride; ++row) {
            const auto token = (diagonal + row) % positions;
            if (query ? (row >= rows || token >= prefix - rows + row + 1)
                      : (token < prefix - rows || token >= prefix)) {
                continue;
            }
            const auto source_row = query ? row : token - (prefix - rows);
            const auto destination = diagonal * row_stride + row;
            const auto offset = stride + source_row - destination;
            auto& slots = coefficients[offset];
            if (slots.empty()) {
                slots.resize(refresh_slots);
            }
            const auto giant = offset / row_stride * row_stride;
            for (uint32_t feature = 0; feature < PackedBlock::width; ++feature) {
                slots[feature * stride + destination + giant] = gain;
            }
        }
    }
    std::array<Ciphertext<DCRTPoly>, row_stride> babies;
    babies[0] = context->EvalRotate(lane_input, -static_cast<int32_t>(stride));
    lane_input.reset();
    for (uint32_t baby = 1; baby < row_stride; ++baby) {
        babies[baby] = context->EvalRotate(babies[baby - 1], 1);
    }
    Ciphertext<DCRTPoly> result;
    for (uint32_t giant = coefficients.size() / row_stride; giant-- > 0;) {
        if (result) {
            result = context->EvalRotate(result, row_stride);
        }
        for (uint32_t baby = 0; baby < row_stride; ++baby) {
            const auto& slots = coefficients[giant * row_stride + baby];
            if (!slots.empty()) {
                const auto plain = context->MakeCKKSPackedPlaintext(slots, 1, source_level);
                auto term = context->EvalMult(babies[baby], plain);
                result = result ? context->EvalAdd(result, term) : std::move(term);
            }
        }
    }
    context->GetScheme()->ModReduceInternalInPlace(result, 1);
    const auto target_scale = crypto->GetScalingFactorReal(source_level + 1);
    require(ciphertext_towers(result) == towers && result->GetNoiseScaleDeg() == 1 &&
                std::abs(result->GetScalingFactor() / target_scale - 1) < 1e-12,
            "attention layout output differs from its scheduled state");
    result->SetScalingFactor(target_scale);
    auto repeated = context->EvalAdd(result, context->EvalRotate(result, half_slots));
    if (block.continuation) {
        check_continuation_state(context, repeated, towers, true);
    }
    return repeated;
}

Ciphertext<DCRTPoly> canonical_continuation(const CryptoContext<DCRTPoly>& context, Ciphertext<DCRTPoly> value,
                                            uint32_t towers) {
    check_continuation_state(context, value, towers, false);
    value->SetScalingFactor(nominal_scale(context, value->GetLevel()));
    return value;
}

using MlpDiagonals = std::array<std::vector<double>, 3>;

pllm::openfhe::KeyCallCursor post_mlp_key_calls(const CryptoContext<DCRTPoly>& context,
        const std::vector<PackedPlan>& norms, const PackedPlan& silu, const MlpDiagonals& weights) {
    constexpr uint16_t stride = PackedBlock::feature_stride, babies = PackedBlock::baby_count;
    constexpr uint16_t width = refresh_slots / stride;
    pllm::openfhe::KeyCallCursor cursor;
    require(norms.size() == residual_phases, "unexpected key schedule phases");
    for (uint16_t phase = 0; phase < norms.size(); ++phase) {
        const auto append = [&](Operator op, uint16_t record, uint16_t substep, uint32_t rotation) {
            cursor.append({phase, op, record, substep, rotation ? context->FindAutomorphismIndex(rotation) : 0u});
        };
        const auto packed = [&](Operator op, const PackedPlan& plan) {
            for (uint16_t record = 0; record < plan.steps.size(); ++record) {
                const auto& step = plan.steps[record];
                if (step.op == PackedOp::Multiply) {
                    append(op, record, 0, 0);
                } else if (step.op == PackedOp::Rotate) {
                    const unsigned repeats = physical_rotation_count(step.rhs, true, plan.rotation_basis);
                    for (uint16_t substep = 0; substep < repeats; ++substep) {
                        append(op, record, substep, step.rhs / repeats);
                    }
                }
            }
        };
        const auto dense = [&](Operator op, const std::vector<double>& diagonals) {
            require(diagonals.size() == width * width, "unexpected key schedule projection");
            for (uint16_t baby = 1; baby < babies; ++baby) {
                append(op, baby, 0, stride);
            }
            bool has_sum = false;
            for (uint16_t giant = width / babies; giant-- > 0;) {
                if (has_sum) {
                    append(op, giant, 1, babies * stride);
                }
                auto first = diagonals.begin() + giant * babies * width;
                has_sum = has_sum || std::any_of(first, first + babies * width, [](double x) { return x != 0; });
            }
        };
        packed(Norm, norms[phase]);
        dense(Gate, weights[0]);
        dense(Up, weights[1]);
        packed(Silu, silu);
        append(Product, 0, 0, 0);
        dense(Down, weights[2]);
    }
    return cursor;
}

Ciphertext<DCRTPoly> evaluate_mlp_delta(const CryptoContext<DCRTPoly>& context, Ciphertext<DCRTPoly> normalized,
                                       const PackedPlan& silu, const MlpDiagonals& weights, uint32_t rows,
                                       ContinuationKeys* keys = nullptr, uint16_t phase = 0) {
    constexpr auto stride = PackedBlock::feature_stride;
    constexpr auto width = refresh_slots / stride;
    std::vector<Ciphertext<DCRTPoly>> tiles(1);
    accumulate_dense_projection(context, normalized, weights[0].data(), rows, width, stride, false, tiles,
                                {keys, phase, Gate});
    auto gate = canonical_continuation(context, std::move(tiles[0]), 9);
    accumulate_dense_projection(context, normalized, weights[1].data(), rows, width, stride, false, tiles,
                                {keys, phase, Up});
    auto up = canonical_continuation(context, std::move(tiles[0]), 9);
    normalized.reset();
    auto activation = evaluate_packed_plan(context, silu, {std::move(gate)}, true,
                                           nullptr, nullptr, nullptr, {keys, phase, Silu});
    OperatorKeys{keys, phase, Product}.before(0, 0, 0);
    auto gated = context->EvalMult(activation, up);
    activation.reset();
    up.reset();
    context->GetScheme()->ModReduceInternalInPlace(gated, 1);
    gated = canonical_continuation(context, std::move(gated), 3);
    accumulate_dense_projection(context, gated, weights[2].data(), rows, width, stride, false, tiles,
                                {keys, phase, Down});
    return canonical_continuation(context, std::move(tiles[0]), entry_towers);
}

Ciphertext<DCRTPoly> evaluate_mlp(const CryptoContext<DCRTPoly>& context, Ciphertext<DCRTPoly> residual,
                                  const PackedPlan& norm, const PackedPlan& silu, const MlpDiagonals& weights,
                                  uint32_t rows) {
    auto delta = evaluate_mlp_delta(context, evaluate_packed_plan(context, norm, {residual}, true),
                                    silu, weights, rows);
    return canonical_continuation(context, context->EvalAdd(delta, residual), entry_towers);
}

using Q54Custody = pllm::openfhe::Q54CiphertextCustody;
using Q54Binding = pllm::openfhe::Q54CustodyBinding;

Q54Binding q54_binding(const pllm::openfhe::RecordDigest& plan, const std::string& epoch, uint32_t phase,
                       Q54Custody::Kind kind) {
    const auto prefix = PackedBlock::max_rows + phase;
    return {plan, epoch, phase, phase == 0 ? PackedBlock::max_rows : 1, 0, prefix,
            prefix + (kind == Q54Custody::Kind::Kv || kind == Q54Custody::Kind::RawKv)};
}

class GeneratedQ54Kv {
public:
    void restore_before_append(ResidentKV& state, const Q54Binding& previous) {
        auto slot = std::move(slot_);
        require(!state.key && !state.value && !state.negative_anchor, "Q54 restore needs an empty KV owner");
        require(slot != nullptr, "missing or spent Q54 KV pair");
        auto pair = slot->take_kv(previous);
        state.key = std::move(pair[0]);
        state.value = std::move(pair[1]);
    }

    void retire_after_heads(const CryptoContext<DCRTPoly>& context, ResidentKV& state, const Q54Binding& binding,
                            bool final_phase) {
        require(!slot_ && state.key.use_count() == 1 && state.value.use_count() == 1 && !state.negative_anchor,
                "Q54 retirement needs sole KV owners");
        if (!final_phase) {
            auto slot = std::make_unique<Q54Custody>(context, binding, Q54Custody::Kind::Kv);
            slot->seal_kv(state.key, state.value);
            slot_ = std::move(slot);
        }
        state = {};
    }

    bool empty() const { return !slot_; }
    void abort() noexcept { slot_.reset(); }

private:
    std::unique_ptr<Q54Custody> slot_;
};

void accumulate_attention_output(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> activation,
                                 const PackedBlock& block, const std::vector<double>& diagonals,
                                 uint32_t rows, uint32_t head, std::vector<Ciphertext<DCRTPoly>>& tiles) {
    const auto head_coefficients = block.heads * PackedBlock::width * PackedBlock::width;
    accumulate_dense_projection(context, std::move(activation), diagonals.data() + head * head_coefficients, rows,
                                PackedBlock::width, PackedBlock::feature_stride, false, tiles);
}

Ciphertext<DCRTPoly> add_attention_residual(const CryptoContext<DCRTPoly>& context, const PackedBlock& block,
                                            Ciphertext<DCRTPoly> projection, ConstCiphertext<DCRTPoly> skip) {
    require(projection && skip, "missing attention projection or skip");
    // Products share one level. Canonicalize the rescaled accumulation
    // before adding the independently encrypted skip.
    const auto scale = skip->GetScalingFactor();
    require(std::abs(projection->GetScalingFactor() / scale - 1) < 1e-12,
            "dense projection differs from nominal residual scale");
    projection->SetScalingFactor(scale);
    auto residual = context->EvalAdd(projection, skip);
    return block.continuation
        ? canonical_continuation(context, std::move(residual), block.residual_towers())
        : std::move(residual);
}

template <typename ReadInput, typename AfterRepack = std::nullptr_t>
void evaluate_packed_block(const CryptoContext<DCRTPoly>& context, const PackedBlock& block,
                           const PackedPlan& plan, const std::vector<double>& diagonals,
                           std::vector<ResidentKV>& cache, std::size_t phase, bool final_phase,
                           const ReadInput& read_input, Ciphertext<DCRTPoly>* results,
                           std::vector<Ciphertext<DCRTPoly>> qkv = {}, ContinuationKeys* keys = nullptr,
                           GeneratedQ54Kv* sealed_kv = nullptr, const Q54Binding* kv_binding = nullptr,
                           const Q54ParityRequest* parity = nullptr, const AfterRepack& after_repack = nullptr) {
    const bool composed = !qkv.empty();
    require(!sealed_kv || (kv_binding && keys && qkv.size() == 2 && block.heads == 2 && block.groups == 1 &&
                           block.evaluator_centered && block.continuation && block.extra_tower && cache.size() == 1),
            "invalid Q54 packed ownership schedule");
    const auto rows = phase == 0 ? PackedBlock::max_rows : 1;
    const auto prefix = PackedBlock::max_rows + phase;
    for (uint32_t group = 0; group < cache.size(); ++group) {
        auto key = composed ? repack_attention_operand(context, qkv[1], AttentionOperand::Key, group, 0, rows, prefix, block)
                            : read_input(block.score_towers());
        auto value = composed
            ? repack_attention_operand(context, qkv[1], AttentionOperand::Value, block.groups + group, 0, rows, prefix, block)
            : read_input(block.value_towers());
        auto anchor = phase == 0 && block.anchors() ? read_input(block.score_towers()) : nullptr;
        if (sealed_kv) {
            // The generated route has exactly one centered group. Retire the
            // K/V projection tile before importing the previous pair.
            qkv[1].reset();
            if (phase != 0) {
                sealed_kv->restore_before_append(cache[group], q54_binding(
                    kv_binding->plan, kv_binding->epoch, phase - 1, Q54Custody::Kind::Kv));
            }
        }
        cache[group].append(context, std::move(key), std::move(value), anchor);
        if (sealed_kv) {
            check_continuation_state(context, cache[group].key, block.score_towers(), true);
            check_continuation_state(context, cache[group].value, block.value_towers(), true);
        }
    }
    if (composed) {
        qkv[1].reset();
    }
    constexpr auto lanes = PackedBlock::feature_stride / PackedBlock::max_rows;
    const auto repack_query = [&](uint32_t head) {
        return repack_attention_operand(context, qkv[0], AttentionOperand::Query, head % lanes, head / lanes,
                                        rows, prefix, block);
    };
    std::vector<Ciphertext<DCRTPoly>> queries;
    if (keys) {
        for (uint32_t head = 0; head < block.heads; ++head) {
            queries.push_back(repack_query(head));
        }
        qkv.clear();
        keys->enter(KeyStage::Attention);
    }
    auto witness = [&] {
        if constexpr (std::is_same_v<AfterRepack, std::nullptr_t>) {
            return nullptr;
        } else {
            return after_repack(plan, phase, keys, queries, cache);
        }
    }();
    std::vector<Ciphertext<DCRTPoly>> tiles(block.tiles());
    const auto heads_per_group = block.heads / block.groups;
    for (uint32_t group = 0; group < block.groups; ++group) {
        auto& state = cache[group];
        {
            const auto centered_key = state.negative_anchor ? context->EvalAdd(state.key, state.negative_anchor) : nullptr;
            const auto& key = state.negative_anchor ? centered_key : state.key;
            for (uint32_t head = group * heads_per_group; head < (group + 1) * heads_per_group; ++head) {
                const auto evaluate_head = [&] {
                    std::vector<Ciphertext<DCRTPoly>> inputs;
                    inputs.reserve(block.evaluator_centered ? 3 : 4);
                    inputs.push_back(keys ? std::move(queries[head])
                                          : (composed ? repack_query(head) : read_input(block.score_towers())));
                    inputs.push_back(key);
                    inputs.push_back(state.value);
                    if (!block.evaluator_centered) {
                        inputs.push_back(read_input(PackedBlock::shift_towers));
                    }
                    std::optional<Q54ParityRun> rotation;
                    if (parity && phase == 0 && group == 0 && head == 0) {
                        rotation.emplace(Q54ParityRun{parity->claim, {&plan, keys, parity->session, parity->source},
                                                      static_cast<uint32_t>(phase), group, head});
                    }
                    auto activation = evaluate_packed_plan(context, plan, std::move(inputs), block.continuation,
                                                           nullptr, rotation ? &*rotation : nullptr);
                    accumulate_attention_output(context, std::move(activation), block, diagonals, rows, head, tiles);
                };
                if constexpr (std::is_same_v<AfterRepack, std::nullptr_t>) {
                    evaluate_head();
                } else {
                    witness.run_head(group, head, queries.at(head), key, state, evaluate_head);
                }
            }
        }
        if constexpr (!std::is_same_v<AfterRepack, std::nullptr_t>) {
            witness.finish(group, state);
        }
        if (sealed_kv) {
            sealed_kv->retire_after_heads(context, state, *kv_binding, final_phase);
        } else if (final_phase) {
            state = {};
        }
    }
    qkv.clear();
    for (uint32_t tile = 0; tile < block.tiles(); ++tile) {
        auto skip = read_input(block.residual_towers());
        auto signed_output = add_attention_residual(context, block, std::move(tiles[tile]), std::move(skip));
        if (!composed) {
            signed_output = refresh_ciphertext(context, signed_output, true);
            results[block.tiles() + tile] = square_rescaled(context, signed_output);
        }
        results[tile] = std::move(signed_output);
    }
}

void read_leveled_tail(std::istream& plan, const CryptoContext<DCRTPoly>& context,
                       const std::vector<uint32_t>& indices, std::size_t phases, UnaryMode unary,
                       std::vector<PackedPlan>& post_normalization, PackedPlan& silu, MlpDiagonals& mlp,
                       uint16_t post_mlp_rms_records = 114, bool generated_q54 = false, bool private_reply = false,
                       RotationBasis basis = RotationBasis::Standard) {
    const bool post_mlp = unary == UnaryMode::PostMlp42;
    const PackedBlock unary_block{0, 0, false, generated_q54, generated_q54};
    constexpr auto reply_towers = post_mlp_norm_towers + entry_towers;
    for (uint32_t phase = 0; phase < phases; ++phase) {
        const auto prior_pairs = post_mlp && !private_reply ? phase : 0;
        post_normalization.push_back(read_packed_plan(plan, context, indices, refresh_slots,
            1 + 2 * prior_pairs, unary_block, unary,
            post_mlp ? post_mlp_input_towers : (generated_q54 ? 20 : 19), post_mlp_norm_towers,
            prior_pairs * reply_towers, post_mlp_rms_records,
            {static_cast<uint16_t>(generated_q54 ? 123 : 0), 0, basis}));
    }
    // Only the unspooled post-MLP arm holds a reply pair across phases.
    silu = read_packed_plan(plan, context, indices, refresh_slots, post_mlp && !private_reply ? 4 : 2,
                           unary_block, unary, 9, 4,
                           post_mlp ? (private_reply ? 0 : reply_towers) + 9 + post_mlp_norm_towers : 0, 114,
                           {static_cast<uint16_t>(generated_q54 ? 26 : 0), 0, basis});
    for (auto& weights : mlp) {
        weights = read_block_diagonals(plan, refresh_slots / PackedBlock::feature_stride, context, indices);
    }
}

// Dormant generated admission only. Callers exist only in the standalone check.
constexpr std::size_t q54_generated_plan_bytes = 107584483;
constexpr std::size_t q54_generated_fixture_bytes = 3 * 2 * refresh_slots * sizeof(double);
constexpr pllm::openfhe::RecordDigest q54_generated_plan_digest{
    0x0b, 0x07, 0x9e, 0x8b, 0x00, 0x8f, 0xf3, 0xa3, 0x28, 0x9c, 0x92, 0x2c, 0x16, 0x59, 0x16, 0xd9,
    0x45, 0x60, 0xc9, 0xc1, 0x8c, 0xe4, 0xa9, 0x27, 0xd5, 0xe2, 0x6e, 0x9f, 0x28, 0x8a, 0xac, 0x9e,
};
constexpr char q54_generated_fixture_digest[] = "ca44d0ca9cafeda3534c892b443357d6c311cab241dd7d460958f3e89e56d53c";
constexpr std::size_t q54_k4_sealed_bytes = 107290886;
constexpr pllm::openfhe::RecordDigest q54_k4_sealed_digest{
    0x5f, 0xbc, 0xa9, 0xe6, 0x5f, 0xca, 0x10, 0xb7, 0x8e, 0xfd, 0x2c, 0xd6, 0xab, 0x5c, 0x5c, 0x29,
    0x7c, 0x99, 0xcd, 0x5a, 0x74, 0x06, 0x57, 0x04, 0x30, 0x0e, 0xdf, 0xac, 0x80, 0x9e, 0x96, 0x5c,
};

constexpr pllm::openfhe::RecordDigest q54_compact_k4_digest{
    0xde, 0xc0, 0xb8, 0xc5, 0x6c, 0xa0, 0xb4, 0xab, 0x51, 0x3f, 0x76, 0xd2, 0x56, 0x69, 0xe9, 0xdc,
    0x29, 0xba, 0x16, 0x61, 0xfd, 0xfa, 0x49, 0x88, 0x2d, 0x8a, 0x23, 0xbb, 0x45, 0xe8, 0x03, 0x59,
};

enum class Q54RoleProfile { Standard, DelayedK1, RefinedK4Pre64, TrainedK4Pre64, CompactK4Pre64 };

constexpr RotationBasis q54_role_basis(Q54RoleProfile role) {
    return role == Q54RoleProfile::CompactK4Pre64 ? RotationBasis::Compact : RotationBasis::Standard;
}

constexpr bool q54_refined_k4_role(Q54RoleProfile role) {
    return role == Q54RoleProfile::RefinedK4Pre64 || role == Q54RoleProfile::TrainedK4Pre64 ||
           role == Q54RoleProfile::CompactK4Pre64;
}

// Fixed supervisor record, supplied through its own one-shot pipe per role.
struct Q54TrainedLaunch {
    pllm::openfhe::RecordDigest operand, provider, fixture, nonce;
};

constexpr std::size_t q54_trained_k4_bytes = 107290887;

[[maybe_unused]] constexpr GeneratedEpoch q54_epoch{121, 120, 1, "pllm-openfhe-generated-q54-epoch-v1:", "generated Q54"};
constexpr GeneratedEpoch q54_fresh_epoch{119, 118, 1, "pllm-openfhe-generated-q54-fresh-tail-epoch-v1:", "generated Q54 fresh tail"};
constexpr GeneratedEpoch q54_parity_epoch{121, 120, 1, "pllm-openfhe-generated-q54-rotation-parity-epoch-v1:",
                                         "generated Q54 rotation parity"};
constexpr GeneratedEpoch q54_fourfold_epoch{121, 120, 1, "pllm-openfhe-generated-q54-fourfold-epoch-v1:",
                                           "generated Q54 fourfold"};
constexpr GeneratedEpoch q54_early_value_epoch{121, 120, 1, "pllm-openfhe-generated-q54-early-value-epoch-v1:",
                                               "generated Q54 early value"};
constexpr GeneratedEpoch q54_private_delayed_epoch{
    127, 126, 1, "pllm-openfhe-generated-q54-private-delayed-attention-epoch-v1:", "generated Q54 private delayed attention"};
constexpr GeneratedEpoch q54_private_k4_epoch{
    117, 116, 1, "pllm-openfhe-generated-q54-private-refined-k4-pre64-epoch-v1:", "generated Q54 private refined K4 PRE64"};
constexpr GeneratedEpoch q54_trained_k4_epoch{
    115, 114, 1, "pllm-openfhe-trained-q54-k4-pre64-epoch-v1:", "trained Q54 K4 PRE64"};
constexpr GeneratedEpoch q54_compact_k4_epoch{
    113, 112, 1, "pllm-openfhe-generated-q54-compact48-k4-pre64-epoch-v1:", "generated Q54 compact48 K4 PRE64"};

const GeneratedEpoch& generated_q54_epoch(bool fresh_tail, bool rotation_parity, bool fourfold, bool early_value,
                                          Q54RoleProfile profile) {
    if (profile == Q54RoleProfile::CompactK4Pre64) {
        return q54_compact_k4_epoch;
    }
    if (profile == Q54RoleProfile::TrainedK4Pre64) {
        return q54_trained_k4_epoch;
    }
    if (profile == Q54RoleProfile::RefinedK4Pre64) {
        return q54_private_k4_epoch;
    }
    return profile == Q54RoleProfile::DelayedK1 ? q54_private_delayed_epoch : early_value ? q54_early_value_epoch
        : fourfold ? q54_fourfold_epoch : rotation_parity ? q54_parity_epoch : fresh_tail ? q54_fresh_epoch : q54_epoch;
}

constexpr std::size_t q54_fresh_plan_bytes = 3640120;
constexpr std::size_t q54_fresh_fixture_bytes = 3 * refresh_slots * sizeof(double);
constexpr pllm::openfhe::RecordDigest q54_fresh_plan_digest{
    0x2d, 0xe6, 0x0c, 0xd4, 0x94, 0xac, 0xd9, 0xb6, 0x00, 0x0c, 0xc3, 0x85, 0xf2, 0x7a, 0x12, 0xff,
    0x56, 0xd1, 0xa7, 0x44, 0x39, 0x96, 0xd4, 0x31, 0xc2, 0x67, 0x8f, 0x38, 0x3b, 0xeb, 0x18, 0x16,
};
constexpr char q54_fresh_fixture_digest[] = "6a2cf370a25648b0971f369230a03cb3e5d2b79367aa6f4bbd7633473c0b8598";
constexpr PackedBlock q54_block{2, 1, true, true, true};
constexpr uint16_t q54_source_towers = 54, q54_norm_towers = 45, q54_qkv_towers = 44, q54_skip_towers = 20;

const pllm::openfhe::RecordDigest& q54_plan_digest(bool fresh_tail, Q54RoleProfile profile = Q54RoleProfile::Standard,
                                                  const Q54TrainedLaunch* launch = nullptr) {
    require((profile == Q54RoleProfile::TrainedK4Pre64) == (launch != nullptr), "wrong Q54 trained launch binding");
    if (launch) {
        require(!fresh_tail, "trained Q54 K4 requires the full plan");
        return launch->provider;
    }
    if (q54_refined_k4_role(profile)) {
        require(!fresh_tail, "generated Q54 K4 requires the full plan");
        return profile == Q54RoleProfile::CompactK4Pre64 ? q54_compact_k4_digest : q54_k4_sealed_digest;
    }
    return fresh_tail ? q54_fresh_plan_digest : q54_generated_plan_digest;
}

constexpr std::size_t q54_plan_bytes(bool fresh_tail, Q54RoleProfile profile = Q54RoleProfile::Standard) {
    if (profile == Q54RoleProfile::TrainedK4Pre64) {
        return q54_trained_k4_bytes;
    }
    if (q54_refined_k4_role(profile)) {
        return q54_k4_sealed_bytes;
    }
    return fresh_tail ? q54_fresh_plan_bytes : q54_generated_plan_bytes;
}

Q54Binding q54_role_custody_binding(Q54RoleProfile profile, bool fresh_tail, const std::string& epoch,
                                   uint32_t phase, Q54Custody::Kind kind, const Q54TrainedLaunch* launch = nullptr) {
    return q54_binding(q54_plan_digest(fresh_tail, profile, launch), epoch, phase, kind);
}

std::vector<uint32_t> q54_key_indices(const CryptoContext<DCRTPoly>& context, bool fresh_tail,
                                      RotationBasis basis = RotationBasis::Standard) {
    return operator_indices(context, refresh_slots, false, 0,
                            fresh_tail ? UnaryMode::PostMlp42 : UnaryMode::Continuation, basis);
}

struct Q54PhaseShape {
    uint16_t rows, prefix, append;
};

constexpr Q54PhaseShape q54_phase_shape(uint16_t ordinal) {
    const uint16_t rows = ordinal == 0 ? PackedBlock::max_rows : 1;
    const uint16_t prefix = PackedBlock::max_rows + ordinal;
    return {rows, prefix, static_cast<uint16_t>(prefix - rows)};
}

// Modeled projection for the pinned full-plan phases (rows, prefix) =
// (4,4), (1,5), (1,6), consuming the undropped terminal gamma owner.
//
// Local payload bounds, excluding caller state and OpenFHE scratch: dense
// peaks at 494 ciphertext towers (8*45 + 44 + 2*45), plus one Q45 plaintext.
// Dense and repack each use one odd-root arena, separate from the RMS audit.
// Streaming repack needs at most 220 ciphertext towers (2*44 + 3*44),
// one plaintext, and at most 36 clear masks; V's restricted clone and
// work terms are smaller. At the prefix drops, both raw originals survive
// alongside independent attention copies. Admission must also account for
// custody and key transition lifetimes.
namespace q54_project = pllm::openfhe::q54_projection;
namespace q54_odd_root = pllm::openfhe::odd_root_bound;

void check_generated_q54_k4_context(const CryptoContext<DCRTPoly>& context, RotationBasis basis);
std::string q54_basis_words(const std::vector<std::shared_ptr<ILNativeParams>>& limbs);

class Q54ModeledProjection {
public:
    Q54ModeledProjection(const CryptoContext<DCRTPoly>& context, const ContinuationKeys& keys, uint32_t phase)
        : context_(context), keys_(keys), phase_(phase),
          crypto_(context ? std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters())
                          : nullptr) {
#if defined(WITH_REDUCED_NOISE)
        require(false, "modeled Q54 projection requires unreduced noise");
#endif
        static_assert(refresh_slots == q54_project::slots && unary_dense_width == q54_project::width &&
                      unary_dense_tiles == q54_project::tiles && unary_dense_stride == q54_project::rows_per_lane &&
                      PackedBlock::baby_count == q54_project::babies && PackedBlock::width == q54_project::features &&
                      PackedBlock::feature_stride == q54_project::stride && PackedBlock::max_rows == q54_project::rows_per_lane);
        check_generated_q54_k4_context(context_, keys_.rotation_basis());
        require(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53 &&
                    phase < two_decode_phases && crypto_->GetRegisterWordSize() == 64 &&
                    crypto_->GetNoiseScale() == 1 && crypto_->GetDistributionParameter() == 3.19f &&
                    crypto_->GetDiscreteGaussianGenerator().GetStd() == static_cast<double>(3.19f) &&
                    crypto_->GetExecutionMode() == EXEC_EVALUATION &&
                    crypto_->GetDecryptionNoiseMode() == FIXED_NOISE_DECRYPT && std::fegetround() == FE_TONEAREST,
                "wrong modeled Q54 projection context");
        const auto& q = crypto_->GetElementParams()->GetParams();
        const auto q_words = q54_basis_words(q);
        for (const auto towers : {q54_project::gamma_towers, q54_project::dense_towers, q54_project::projected_towers,
                                  q54_project::value_mask_towers}) {
            require(q54_basis_words(crypto_->GetParamsQlHybrid(towers)->GetParams()) == q_words.substr(0, towers * 16),
                    "wrong modeled Q54 projection active HYBRID basis");
        }
        double expected = q.back()->GetModulus().ConvertToInt();
        for (uint32_t towers = q54_source_towers; towers >= 24; --towers) {
            const double prime = q[towers - 1]->GetModulus().ConvertToInt();
            require(scale(towers) == expected && big(towers) == expected * expected &&
                        crypto_->GetModReduceFactor(towers - 1) == prime,
                    "wrong modeled Q54 projection nominal scale");
            expected = big(towers) / prime;
        }
    }

    using Tiles = std::array<Ciphertext<DCRTPoly>, q54_project::tiles>;

    Tiles project(Ciphertext<DCRTPoly> gamma, const DenseProjectionPlan& plan) const {
        using namespace q54_project;
        keys_.require_projection_keys(context_, phase_, KeyStage::Qkv, dense_rotations);
        check(gamma, gamma_towers, 2, big(gamma_towers));
        const auto rows = q54_phase_shape(phase_).rows;
        require(plan.rows == rows && plan.diagonals.size() == tiles * width * width * rows &&
                    plan.biases.size() == tiles * slots,
                "wrong modeled Q54 dense plan extent");
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const auto end = plan.diagonals.begin() + (tile + 1) * width * width * rows;
            require(std::any_of(end - babies * width * rows, end, [](double x) { return x != 0; }),
                    "wrong modeled Q54 dense giant rotation count");
        }

        const auto rounding = std::make_unique<q54_odd_root::Arena>();
        std::array<Ciphertext<DCRTPoly>, babies> inputs;
        for (uint32_t baby = 0; baby < babies; ++baby) {
            Ciphertext<DCRTPoly> next;
            if (baby + 1 < babies) {
                next = rotate(gamma, dense_rotations[0], gamma_towers, 2, big(gamma_towers));
            }
            // Only advance the rotation chain with the still-raw result.
            inputs[baby] = drop(std::move(gamma), gamma_towers, *rounding);
            gamma = std::move(next);
        }

        Tiles outputs;
        std::vector<double> coefficients(slots);
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const auto* diagonals = plan.diagonals.data() + tile * width * width * rows;
            Ciphertext<DCRTPoly> sum;
            for (uint32_t giant = width / babies; giant-- > 0;) {
                if (sum) {
                    sum = rotate(sum, dense_rotations[1], dense_towers, 2, big(dense_towers));
                }
                for (uint32_t baby = 0; baby < babies; ++baby) {
                    const auto* diagonal = diagonals + (giant * babies + baby) * width * rows;
                    if (std::none_of(diagonal, diagonal + width * rows, [](double x) { return x != 0; })) {
                        continue;
                    }
                    for (uint32_t feature = 0; feature < width; ++feature) {
                        std::copy_n(diagonal + feature * rows, rows, coefficients.begin() + feature * rows_per_lane);
                    }
                    add(sum, multiply(inputs[baby], coefficients, dense_towers, scale(dense_towers)), dense_towers);
                }
            }
            outputs[tile] = drop(std::move(sum), dense_towers, *rounding);
        }
        inputs = {};
        for (uint32_t tile = 0; tile < tiles; ++tile) {
            const auto bias = plan.biases.begin() + tile * slots;
            auto plain = context_->MakeCKKSPackedPlaintext(std::vector<double>(bias, bias + slots), 1,
                                                          level(projected_towers), nullptr, slots);
            context_->EvalAddInPlace(outputs[tile], plain);
            check(outputs[tile], projected_towers, 1, scale(projected_towers));
        }
        return outputs;
    }

    // The output is the repeated raw append. Drop each Q immediately; K and V
    // stay raw through addition of same-scale appends.
    Ciphertext<DCRTPoly> repack(const Tiles& tiles, q54_project::Lane lane) const {
        using namespace q54_project;
        keys_.require_projection_keys(context_, phase_, KeyStage::Repack, repack_rotations);
        const auto route = routes.at(static_cast<std::size_t>(lane));
        const auto shape = q54_phase_shape(phase_);
        const auto& source = tiles.at(route.tile);
        check(source, projected_towers, 1, scale(projected_towers));
        Ciphertext<DCRTPoly> trimmed;
        if (route.towers != projected_towers) {
            trimmed = context_->GetScheme()->LevelReduceInternal(source, projected_towers - route.towers);
            check(trimmed, route.towers, 1, scale(projected_towers));
        }
        const auto& input = trimmed ? trimmed : source;
        const auto correction = scale(route.towers) / scale(projected_towers);
        require(std::abs(correction - 1) < 1e-4, "wrong modeled Q54 repack scale correction");
        const auto gain = route.gain * correction;
        std::array<std::vector<double>, stride + rows_per_lane> masks;
        for (uint32_t destination = 0; destination < stride; ++destination) {
            const auto routed = q54_project::move(route, destination, shape.rows, shape.prefix);
            if (!routed.active) {
                continue;
            }
            auto& mask = masks[routed.offset];
            if (mask.empty()) {
                mask.resize(slots);
            }
            for (uint32_t feature = 0; feature < features; ++feature) {
                mask[feature * stride + routed.source] = gain;
            }
        }

        const auto towers = route.towers;
        const auto product = big(towers);
        Ciphertext<DCRTPoly> sum;
        for (uint32_t giant = masks.size() / rows_per_lane; giant-- > 0;) {
            if (sum) {
                sum = rotate(sum, repack_rotations[2], towers, 2, product);
            }
            for (uint32_t baby = 0; baby < rows_per_lane; ++baby) {
                const auto& mask = masks[giant * rows_per_lane + baby];
                if (mask.empty()) {
                    continue;
                }
                auto term = multiply(input, mask, towers, scale(projected_towers));
                for (uint32_t turn = 0; turn < baby; ++turn) {
                    term = rotate(term, repack_rotations[1], towers, 2, product);
                }
                add(sum, std::move(term), towers);
            }
        }
        sum = rotate(sum, repack_rotations[0], towers, 2, product);
        if (route.lane_offset) {
            sum = rotate(sum, repack_rotations[2], towers, 2, product);
        }
        add(sum, rotate(sum, repack_rotations[3], towers, 2, product), towers);
        return sum;
    }

    Ciphertext<DCRTPoly> drop_repack(Ciphertext<DCRTPoly> repeated, q54_project::Lane lane,
                                    q54_odd_root::Arena& rounding) const {
        require(lane == q54_project::Lane::Query0 || lane == q54_project::Lane::Query1,
                "raw KV appends must stay undivided");
        return drop(std::move(repeated), q54_project::routes.at(static_cast<std::size_t>(lane)).towers, rounding);
    }

    void append_raw_kv(Ciphertext<DCRTPoly>& key, Ciphertext<DCRTPoly>& value,
                       Ciphertext<DCRTPoly> key_append, Ciphertext<DCRTPoly> value_append) const {
        keys_.require_projection_keys(context_, phase_, KeyStage::Repack, q54_project::repack_rotations);
        require(static_cast<bool>(key) == (phase_ != 0) && static_cast<bool>(value) == (phase_ != 0),
                "wrong modeled Q54 raw KV append owners");
        add(key, std::move(key_append), q54_project::projected_towers);
        add(value, std::move(value_append), q54_project::value_mask_towers);
    }

    std::array<Ciphertext<DCRTPoly>, 2> attention_prefix(
        const Ciphertext<DCRTPoly>& key, const Ciphertext<DCRTPoly>& value, q54_odd_root::Arena& rounding) const {
        keys_.require_projection_keys(context_, phase_, KeyStage::Repack, q54_project::repack_rotations);
        auto score = clone_and_drop(key, q54_project::projected_towers, rounding);
        auto attention_value = clone_and_drop(value, q54_project::value_mask_towers, rounding);
        return {std::move(score), std::move(attention_value)};
    }

private:
    Ciphertext<DCRTPoly> clone_and_drop(const Ciphertext<DCRTPoly>& resident, uint32_t towers,
                                      q54_odd_root::Arena& rounding) const {
        check(resident, towers, 2, big(towers));
        auto clone = resident->Clone();
        check(clone, towers, 2, big(towers));
        for (std::size_t component = 0; component < 2; ++component) {
            for (uint32_t tower = 0; tower < towers; ++tower) {
                const auto& original = resident->GetElements()[component].GetElementAtIndex(tower);
                const auto& copy = clone->GetElements()[component].GetElementAtIndex(tower);
                require(&original.GetValues()[0] != &copy.GetValues()[0], "Q54 attention clone shares raw KV backing");
            }
        }
        auto result = drop(std::move(clone), towers, rounding);
        check(resident, towers, 2, big(towers));
        return result;
    }

    static uint32_t level(uint32_t towers) { return q54_source_towers - towers; }
    double scale(uint32_t towers) const { return crypto_->GetScalingFactorReal(level(towers)); }
    double big(uint32_t towers) const { return crypto_->GetScalingFactorRealBig(level(towers)); }

    void check(const Ciphertext<DCRTPoly>& value, uint32_t towers, uint32_t degree, double metadata) const {
        require(value && value.use_count() == 1 && value->GetKeyTag() == keys_.tag(),
                "wrong modeled Q54 projection owner or key epoch");
        check_packed_ciphertext_state(context_, value, towers, degree, metadata, true);
    }

    Ciphertext<DCRTPoly> drop(Ciphertext<DCRTPoly> value, uint32_t towers,
                             q54_odd_root::Arena& rounding) const {
        check(value, towers, 2, big(towers));
        check_centered_rounding(*value, towers, rounding);
        context_->GetScheme()->ModReduceInternalInPlace(value, 1);
        check(value, towers - 1, 1, scale(towers - 1));
        return value;
    }

    void check_centered_rounding(const CiphertextImpl<DCRTPoly>& value, uint32_t towers,
                                 q54_odd_root::Arena& rounding) const {
        // Projection and repack charge c0 by N/2 and require C=500 for c1.
        // The RMS ledger ends before gamma and applies a weighted bound.
        const auto& limb = value.GetElements()[1].GetElementAtIndex(towers - 1);
        const auto& basis = crypto_->GetElementParams()->GetParams()[towers - 1];
        constexpr auto layout = q54_odd_root::Layout::BitReversedOddEvaluation;
        const q54_odd_root::Limb observed{limb.GetLength(), limb.GetModulus().ConvertToInt(),
                                         limb.GetRootOfUnity().ConvertToInt(), layout};
        const q54_odd_root::Limb expected{composed_ring, basis->GetModulus().ConvertToInt(),
                                         basis->GetRootOfUnity().ConvertToInt(), layout};
        const auto bounds = rounding.check_centered(observed, expected, 1,
            [&](std::size_t i) { return limb[i].ConvertToInt(); });
        require(bounds.verdict() == q54_odd_root::Verdict::Fit, "Q54 projection drop exceeds centered root cap");
    }

    Ciphertext<DCRTPoly> rotate(const Ciphertext<DCRTPoly>& input, int32_t rotation,
                               uint32_t towers, uint32_t degree, double metadata) const {
        check(input, towers, degree, metadata);
        const auto shift = physical_shift(rotation, keys_.rotation_basis());
        auto result = context_->EvalRotate(input, shift);
        check(result, towers, degree, metadata);
        const auto count = rotation > 0 ? physical_rotation_count(rotation, true, keys_.rotation_basis()) : 1u;
        for (unsigned turn = 1; turn < count; ++turn) {
            result = context_->EvalRotate(result, shift);
            check(result, towers, degree, metadata);
        }
        return result;
    }

    Ciphertext<DCRTPoly> multiply(const Ciphertext<DCRTPoly>& input, const std::vector<double>& coefficients,
                                 uint32_t towers, double input_scale) const {
        check(input, towers, 1, input_scale);
        const auto plain = context_->MakeCKKSPackedPlaintext(coefficients, 1, level(towers), nullptr, refresh_slots);
        require(plain->GetLevel() == level(towers) && plain->GetNoiseScaleDeg() == 1 &&
                    plain->GetScalingFactor() == scale(towers) &&
                    plain->GetElement<DCRTPoly>().GetNumOfElements() == towers &&
                    plain->GetElement<DCRTPoly>().GetFormat() == Format::EVALUATION,
                "wrong modeled Q54 multiply plaintext");
        // FLEXIBLEAUTO records the nominal big scale. For V the physical
        // product is A44*A25: level restriction does not change physical
        // scale, and only the mask's coefficients compensate A25/A44.
        auto term = context_->EvalMult(input, plain);
        check(term, towers, 2, big(towers));
        return term;
    }

    void add(Ciphertext<DCRTPoly>& sum, Ciphertext<DCRTPoly> term, uint32_t towers) const {
        const auto metadata = big(towers);
        check(term, towers, 2, metadata);
        if (!sum) {
            sum = std::move(term);
            return;
        }
        check(sum, towers, 2, metadata);
        context_->EvalAddInPlace(sum, term);
        check(sum, towers, 2, metadata);
    }

    const CryptoContext<DCRTPoly>& context_;
    const ContinuationKeys& keys_;
    const uint32_t phase_;
    const std::shared_ptr<CryptoParametersCKKSRNS> crypto_;
};

void append_u16_le(std::string& bytes, uint16_t word) {
    bytes.push_back(static_cast<char>(word & 0xff));
    bytes.push_back(static_cast<char>(word >> 8));
}

[[maybe_unused]] std::string q54_admission_binding(bool fresh_tail = false, bool diagnostics = false,
                                                 bool balanced_mlp = false, bool rotation_parity = false,
                                                 bool fourfold = false, bool early_value = false,
                                                 Q54RoleProfile role = Q54RoleProfile::Standard,
                                                 const Q54TrainedLaunch* launch = nullptr) {
    require(role == Q54RoleProfile::Standard ||
                (fourfold && diagnostics && !(fresh_tail || balanced_mlp || rotation_parity || early_value)),
            "generated Q54 private delayed attention requires full fourfold with diagnostics alone");
    require(!early_value || fourfold, "generated Q54 early value requires fourfold");
    require(!fourfold || (diagnostics && !fresh_tail && !balanced_mlp && !rotation_parity),
            "generated Q54 fourfold requires full fixture and diagnostics alone");
    require(!diagnostics || fresh_tail || fourfold, "generated Q54 diagnostics require fresh tail");
    require(!balanced_mlp || diagnostics, "generated Q54 balanced MLP requires diagnostics");
    require(!rotation_parity || !fresh_tail, "generated Q54 rotation parity requires full fixture");
    // All fresh modes admit the same Q20 operands and key cadence.
    // The selector enters the epoch confirmation and private reply transcript.
    char selector = fresh_tail ? '\x02' : '\x01';
    if (diagnostics) {
        selector = balanced_mlp ? '\x04' : '\x03';
    }
    if (rotation_parity) {
        selector = '\x05';
    }
    if (fourfold) {
        selector = early_value ? '\x07' : '\x06';
    }
    const char* domain = "";
    if (role == Q54RoleProfile::DelayedK1) {
        // Parser-only selector 8 uses legacy markers and appends a local trace.
        selector = '\x08';
        domain = "pllm/openfhe/q54-private-delayed-attention-admission/v1:";
    } else if (role == Q54RoleProfile::RefinedK4Pre64) {
        selector = '\x0a';
        domain = "pllm/openfhe/q54-private-refined-k4-pre64-admission/v1:";
    } else if (role == Q54RoleProfile::TrainedK4Pre64) {
        selector = '\x0b';
        domain = "pllm/openfhe/q54-trained-k4-pre64-admission/v1:";
    } else if (role == Q54RoleProfile::CompactK4Pre64) {
        selector = '\x0c';
        domain = "pllm/openfhe/q54-compact48-k4-pre64-admission/v1:";
    }
    std::string bytes = std::string(1, selector) + domain + digest_hex(q54_plan_digest(fresh_tail, role, launch));
    if (launch) {
        bytes += digest_hex(launch->fixture) + digest_hex(launch->operand) + digest_hex(launch->nonce);
    } else {
        bytes += fresh_tail ? q54_fresh_fixture_digest : q54_generated_fixture_digest;
    }
    const auto append = [&](uint16_t word) { append_u16_le(bytes, word); };
    const auto& profile = q54_profile(q54_role_basis(role));
    static_assert(composed_ring == (1U << 17));
    for (const auto word : {17U, refresh_slots, profile.first_modulus, profile.scale_modulus,
                            profile.digits, static_cast<uint32_t>(profile.qp_limbs), 128U}) {
        append(word);
    }
    for (uint16_t ordinal = 0; ordinal < two_decode_phases; ++ordinal) {
        const auto [rows, prefix, start] = q54_phase_shape(ordinal);
        for (const auto word : {ordinal, rows, prefix, start}) {
            append(word);
        }
        for (uint16_t position = start; position < prefix; ++position) {
            append(position);
        }
    }
    if (!fresh_tail) {
        for (const auto towers : {uint32_t{q54_source_towers}, uint32_t{q54_norm_towers}, uint32_t{q54_qkv_towers},
                                  q54_block.score_towers(), q54_block.value_towers(), q54_block.residual_towers() + 1}) {
            append(towers);
        }
    }
    for (const auto towers : {q54_block.residual_towers(), post_mlp_norm_towers, entry_towers}) {
        append(towers);
    }
    return bytes;
}

struct GeneratedQ54Plan {
    std::vector<PackedPlan> normalization;
    std::vector<DenseProjectionPlan> qkv;
    std::vector<PackedPlan> attention;
    std::vector<double> output_projection;
    std::vector<PackedPlan> residual_normalization;
    PackedPlan silu;
    MlpDiagonals mlp;
    Q54AttentionProfile attention_profile = Q54AttentionProfile::LegacyK1;
};

// C++17 istringstream copies its input. Borrow the owned wire for decoding.
class Q54PlanBuffer : public std::streambuf {
public:
    explicit Q54PlanBuffer(std::string& bytes) {
        setg(bytes.data(), bytes.data(), bytes.data() + bytes.size());
    }
};

constexpr char q54_ordered_basis_digest[] = "1a4047c15edeac4aeb101f53fe0267bad62481e80d63b3fddfbdea3694f93d54";
constexpr char q54_generated_operand_binding[] =
    "\x98\x77\x7c\x56\x8b\x7c\x45\x91\xdd\x09\x6c\xb4\x46\xe9\x14\x6e"
    "\xce\x01\x73\x6c\x30\x1d\xab\xca\x83\x29\x97\x7e\x03\xda\x3e\x41";

[[maybe_unused]] Q54TrainedLaunch read_q54_trained_launch(std::istream& wire) {
    Q54TrainedLaunch launch{};
    for (auto* word : {&launch.operand, &launch.provider, &launch.fixture, &launch.nonce}) {
        require(static_cast<bool>(wire.read(reinterpret_cast<char*>(word->data()), word->size())) &&
                    *word != pllm::openfhe::RecordDigest{}, "invalid trained Q54 launch record");
    }
    pllm::openfhe::require_end_of_key_stream(wire);
    static_assert(sizeof(q54_generated_operand_binding) - 1 == std::tuple_size<decltype(launch.operand)>::value);
    require(std::memcmp(launch.operand.data(), q54_generated_operand_binding, launch.operand.size()) != 0 &&
                launch.provider != q54_k4_sealed_digest && launch.provider != q54_compact_k4_digest,
            "trained Q54 launch cannot use generated inputs");
    return launch;
}

void append_q54_le_word(std::string& bytes, uint64_t word) {
    for (unsigned byte = 0; byte < 8; ++byte) {
        bytes.push_back(static_cast<char>(word >> (8 * byte)));
    }
}

std::string q54_basis_words(const std::vector<std::shared_ptr<ILNativeParams>>& limbs) {
    std::string words;
    for (const auto& limb : limbs) {
        require(bool(limb), "missing Q54 basis limb");
        append_q54_le_word(words, limb->GetModulus().ConvertToInt());
        append_q54_le_word(words, limb->GetRootOfUnity().ConvertToInt());
    }
    return words;
}

std::shared_ptr<CryptoParametersCKKSRNS> check_generated_q54_context(
    const CryptoContext<DCRTPoly>& context, const char* error,
    const RefreshProfile& profile = continuation_extra_tower_profile) {
    const auto params = context ? std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters())
                                : nullptr;
    require(params && params->GetElementParams() && params->GetParamsQP(), error);
    const auto& basis = params->GetElementParams()->GetParams();
    require(basis.size() == q54_source_towers && basis.front() &&
                basis.front()->GetModulus().GetMSB() == profile.first_modulus &&
                params->GetParamsQP()->GetParams().size() == profile.qp_limbs &&
                params->GetNumPartQ() == profile.digits && params->GetScalingTechnique() == profile.scaling &&
                context->GetRingDimension() == composed_ring && params->GetBatchSize() == refresh_slots &&
                params->GetKeySwitchTechnique() == HYBRID && params->GetStdLevel() == HEStd_128_classic &&
                params->GetSecretKeyDist() == UNIFORM_TERNARY && params->GetCKKSDataType() == REAL,
            error);
    return params;
}

void scale_generated_q54_coefficients(std::vector<double>& coefficients, int exponent, double limit) {
    for (auto& coefficient : coefficients) {
        const double scaled = std::ldexp(coefficient, exponent);
        require(std::isfinite(scaled) && std::abs(scaled) <= limit &&
                    std::ldexp(scaled, -exponent) == coefficient,
                "generated Q54 scaled coefficient outside the profile");
        coefficient = scaled;
    }
}

void check_generated_q54_mlp_basis(const CryptoContext<DCRTPoly>& context,
                                   RotationBasis rotations = RotationBasis::Standard) {
    const auto& basis = context->GetCryptoParameters()->GetElementParams()->GetParams();
    const auto bits = q54_profile(rotations).scale_modulus + 1;
    require(basis.at(0)->GetModulus().GetMSB() == 60 && basis.at(1)->GetModulus().GetMSB() == bits &&
                basis.at(2)->GetModulus().GetMSB() == bits,
            "wrong generated Q54 MLP Q3 basis");
}

void balance_generated_q54_mlp(MlpDiagonals& mlp, const CryptoContext<DCRTPoly>& context) {
    check_generated_q54_mlp_basis(context);
    // The authenticated wire already folds gate/3 and 2*down. Keep both
    // folds and compensate only the up branch, without adding HE operations.
    scale_generated_q54_coefficients(mlp[1], 2, 2);
    scale_generated_q54_coefficients(mlp[2], -2, 2);
}

void fourfold_generated_q54_rms(PackedPlan& plan) {
    require(plan.steps.size() == 123, "wrong generated Q54 fourfold RMS length");
    for (uint16_t index = 0; index < 4; ++index) {
        const auto& step = plan.steps[index];
        require(step.op == PackedOp::Add && step.left == index && step.rhs == index &&
                    step.towers == q54_skip_towers, "wrong generated Q54 RMS doubling");
    }
    const auto& square = plan.steps[4];
    const auto& numerator = plan.steps[121];
    const auto& gamma = plan.steps[122];
    require(square.op == PackedOp::Multiply && square.left == 4 && square.rhs == 4 &&
                numerator.op == PackedOp::Multiply && numerator.left == 4 && numerator.rhs == 121 &&
                gamma.op == PackedOp::MultiplySlots && gamma.left == 122 && gamma.towers == post_mlp_norm_towers,
            "wrong generated Q54 fourfold RMS consumers");
    plan.steps.erase(plan.steps.begin(), plan.steps.begin() + 2);
    plan.uses.assign(plan.steps.size() + 1, 0);
    for (auto& step : plan.steps) {
        require(step.left >= 2, "unexpected early Q54 RMS consumer");
        step.left -= 2;
        ++plan.uses[step.left];
        if (is_binary(step.op)) {
            require(step.rhs >= 2, "unexpected early Q54 RMS consumer");
            step.rhs -= 2;
            ++plan.uses[step.rhs];
        }
    }
}

void fourfold_generated_q54_plan(GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context, bool trained = false,
                                 RotationBasis basis = RotationBasis::Standard) {
    check_generated_q54_mlp_basis(context, basis);
    // Trained clear preflight covers the actual coefficients. Native parsing
    // already bounds unscaled O and Up by 2; apply the same exact ×4 lift.
    scale_generated_q54_coefficients(plan.output_projection, 2, trained ? 8 : 0x1p-12);
    scale_generated_q54_coefficients(plan.mlp[1], 2, trained ? 8 : 0.125);
    require(trained || std::all_of(plan.mlp[2].begin(), plan.mlp[2].end(),
                        [](double value) { return std::abs(value) <= 0.0625; }),
            "generated Q54 fourfold folded down outside the profile");
    for (auto& rms : plan.residual_normalization) {
        fourfold_generated_q54_rms(rms);
    }
}

void check_generated_q54_value_suffix(const PackedPlan& plan) {
    using Op = PackedOp;
    using Site = std::tuple<Op, uint16_t, uint16_t, uint32_t>;
    constexpr std::array<Site, 13> original{{
        {Op::Multiply, 103, 2, 23}, {Op::Rotate, 126, 4, 23}, {Op::Add, 126, 127, 23},
        {Op::Rotate, 128, 4, 23}, {Op::Rotate, 129, 4, 23}, {Op::Add, 128, 130, 23},
        {Op::Rotate, 131, 16, 23}, {Op::Add, 131, 132, 23}, {Op::Add, 133, 133, 23},
        {Op::Add, 134, 134, 23}, {Op::Add, 135, 135, 23}, {Op::MultiplySlots, 136, 0, 22},
        {Op::Multiply, 137, 125, 21},
    }};
    require(plan.steps.size() == 123 + original.size(), "wrong generated Q54 value length");
    for (std::size_t i = 0; i < original.size(); ++i) {
        const auto& step = plan.steps[123 + i];
        require(Site{step.op, step.left, step.rhs, step.towers} == original[i],
                "wrong generated Q54 value suffix");
        if (step.op == Op::MultiplySlots) {
            require(step.coefficients.size() == refresh_slots &&
                        std::all_of(step.coefficients.begin(), step.coefficients.end(),
                                    [](double v) { return v == 1.9388229855976111; }),
                    "wrong generated Q54 value scalar");
        } else {
            require(step.coefficients.empty(), "unexpected generated Q54 value coefficients");
        }
    }
}

void early_scale_generated_q54_value(PackedPlan& plan) {
    using Op = PackedOp;
    using Site = std::tuple<Op, uint16_t, uint16_t, uint32_t>;
    constexpr std::array<Site, 10> replacement{{
        {Op::Add, 126, 126, 23}, {Op::Add, 127, 127, 23}, {Op::Add, 128, 128, 23},
        {Op::Rotate, 129, 4, 23}, {Op::Add, 129, 130, 23}, {Op::Rotate, 131, 4, 23},
        {Op::Rotate, 132, 4, 23}, {Op::Add, 131, 133, 23}, {Op::Rotate, 134, 16, 23},
        {Op::Add, 134, 135, 23},
    }};
    check_generated_q54_value_suffix(plan);
    const auto rebuild = [&](std::vector<uint32_t>& towers) {
        towers = {q54_block.score_towers(), q54_block.score_towers(), q54_block.value_towers()};
        std::vector<uint32_t> uses(towers.size() + plan.steps.size());
        for (const auto& step : plan.steps) {
            require(step.left < towers.size(), "wrong generated Q54 value left operand");
            auto count = towers[step.left];
            ++uses[step.left];
            if (is_binary(step.op)) {
                require(step.rhs < towers.size(), "wrong generated Q54 value right operand");
                count = std::min(count, towers[step.rhs]);
                ++uses[step.rhs];
            }
            count -= step.op == Op::Multiply || step.op == Op::MultiplySlots;
            require(count == step.towers && count >= entry_towers, "wrong generated Q54 value tower path");
            towers.push_back(count);
        }
        return uses;
    };
    std::vector<uint32_t> towers;
    require(rebuild(towers) == plan.uses, "wrong generated Q54 original value uses");
    for (std::size_t i = 0; i < replacement.size(); ++i) {
        const auto& [op, left, rhs, count] = replacement[i];
        plan.steps[124 + i] = {op, left, rhs, count, {}};
    }
    plan.uses = rebuild(towers);
    // The replacement has the same logical rotation multiset as the admitted suffix.
    admit_packed_liveness(plan, towers, 3, 2, q54_block, UnaryMode::None, 0, 0, {136});
}

GeneratedQ54Plan decode_generated_q54_plan(std::istream& plan, const CryptoContext<DCRTPoly>& context) {
    constexpr char manifest[] = "pllm/ckks-fixed-continuation-pre64-sealed/v1";
    char header[sizeof(manifest)]{};
    require(static_cast<bool>(plan.read(header, sizeof(header))) && std::memcmp(header, manifest, sizeof(header)) == 0,
            "wrong generated Q54 manifest");
    for (const auto value : {uint32_t{q54_source_towers}, uint32_t{q54_skip_towers},
                             continuation_extra_tower_profile.scale_modulus, 0U}) {
        require(read_u16(plan) == value, "wrong generated Q54 profile");
    }
    char operand[sizeof(q54_generated_operand_binding) - 1]{};
    require(static_cast<bool>(plan.read(operand, sizeof(operand))) &&
                std::memcmp(operand, q54_generated_operand_binding, sizeof(operand)) == 0,
            "wrong generated Q54 operand binding");
    constexpr auto block = q54_block;
    // The unary programs share continuation rotation aliases but use unary
    // operation and tower budgets, without attention's reserved owners.
    constexpr PackedBlock unary_block{0, 0, false, true, true};
    constexpr auto mode = UnaryMode::Continuation;
    const auto indices = operator_indices(context, refresh_slots, false, 0, mode);
    GeneratedQ54Plan result;
    for (uint16_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto [rows, prefix, append] = q54_phase_shape(phase);
        require(read_u16(plan) == phase && read_u16(plan) == rows && read_u16(plan) == prefix &&
                read_u16(plan) == append, "wrong generated Q54 phase or append");
        for (uint16_t position = append; position < prefix; ++position) {
            require(read_u16(plan) == position, "wrong generated Q54 position");
        }
        for (const auto towers : {uint32_t{q54_norm_towers}, uint32_t{q54_qkv_towers}, block.score_towers(),
                                  block.value_towers(), block.residual_towers() + 1, block.residual_towers()}) {
            require(read_u16(plan) == towers, "wrong generated Q54 tower cut");
        }
        result.normalization.push_back(read_packed_plan(plan, context, indices, refresh_slots, 0, unary_block, mode,
                                                        q54_source_towers, q54_norm_towers, 0, 114, {72, 671}));
        result.qkv.push_back(read_unary_dense(plan, rows));
        result.attention.push_back(read_packed_plan(plan, context, indices, refresh_slots, 2, block, UnaryMode::None,
                                                    0, block.residual_towers() + 1, 0, 114, {136}));
    }
    result.output_projection = read_block_diagonals(plan, block.heads * PackedBlock::width, context, indices);
    read_leveled_tail(plan, context, indices, 3, mode, result.residual_normalization, result.silu, result.mlp, 114, true);
    pllm::openfhe::require_end_of_key_stream(plan);
    return result;
}

[[maybe_unused]] GeneratedQ54Plan read_generated_q54_plan(std::istream& wire,
                                                          const CryptoContext<DCRTPoly>& context,
                                                          bool fresh_tail = false, bool balanced_mlp = false,
                                                          bool fourfold = false, bool early_value = false) {
    require(!early_value || fourfold, "generated Q54 early value requires fourfold");
    require(!balanced_mlp || fresh_tail, "generated Q54 balanced MLP requires fresh tail");
    require(!fourfold || !fresh_tail, "generated Q54 fourfold requires full fixture");
    check_generated_q54_context(context, "wrong generated Q54 context");
    check_continuation_scales(context, continuation_extra_tower_profile.scale_modulus);
    require_no_evaluation_keys();
    auto bytes = read_generated_payload(wire, q54_plan_bytes(fresh_tail),
                                        digest_hex(q54_plan_digest(fresh_tail)),
                                        "generated Q54 provider plan pin differs");
    Q54PlanBuffer buffer(bytes);
    std::istream plan(&buffer);
    if (!fresh_tail) {
        auto result = decode_generated_q54_plan(plan, context);
        if (early_value) {
            for (auto& attention : result.attention) {
                early_scale_generated_q54_value(attention);
            }
        }
        if (fourfold) {
            fourfold_generated_q54_plan(result, context);
        }
        return result;
    }
    constexpr char manifest[] = "pllm/ckks-generated-q54-fresh-tail/v1";
    char header[sizeof(manifest)]{};
    require(static_cast<bool>(plan.read(header, sizeof(header))) && std::memcmp(header, manifest, sizeof(header)) == 0,
             "wrong generated Q54 fresh-tail manifest");
    // The exact full-plan digest above already pins both SHA-256 provenance
    // words and the byte-identical continuation tail which follows them.
    plan.ignore(64);
    GeneratedQ54Plan result;
    read_leveled_tail(plan, context, q54_key_indices(context, true), two_decode_phases, UnaryMode::Continuation,
                      result.residual_normalization, result.silu, result.mlp, 114, true);
    pllm::openfhe::require_end_of_key_stream(plan);
    if (balanced_mlp) {
        balance_generated_q54_mlp(result.mlp, context);
    }
    return result;
}

// Fixed order for the decoded canonical provider attention plans.
// Neither the wire nor live role configuration selects it.
using Q54AttentionOrder = std::array<uint16_t, 136>;

Q54AttentionOrder q54_reordered_attention_order() {
    Q54AttentionOrder order{};
    std::iota(order.begin(), order.end(), 3);
    std::rotate(order.begin() + 31, order.begin() + 43, order.begin() + 45);
    return order;
}

void check_q54_modeled_attention_scales(const CryptoContext<DCRTPoly>& context,
                                         RotationBasis basis = RotationBasis::Standard) {
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = crypto->GetElementParams()->GetParams();
    require(q.size() == 54 && crypto->GetCompositeDegree() == 1 &&
                crypto->GetScalingTechnique() == FLEXIBLEAUTO && std::fegetround() == FE_TONEAREST,
            "wrong Q54 modeled attention scale profile");
    double expected = q.back()->GetModulus().ConvertToInt();
    for (uint32_t n = 54; n > q54_block.residual_towers(); --n) {
        const double prime = q[n - 1]->GetModulus().ConvertToInt();
        require(nominal_scale(context, 54 - n) == expected &&
                    crypto->GetScalingFactorRealBig(54 - n) == expected * expected &&
                    crypto->GetModReduceFactor(n - 1) == prime,
                "wrong Q54 modeled attention nominal scale");
        expected = expected * expected / prime;
    }
    using Cuts = std::array<std::tuple<uint32_t, double, double>, 3>;
    constexpr Cuts standard{{
        {43, 4398094483457.0, 0x1.0000c00f6c4f6p+42},
        {28, 4398141669377.0, 0x1.00014e79c4494p+42},
        {24, 4398239711233.0, 0x1.0002d99f18ca4p+42},
    }};
    constexpr Cuts compact{{
        {43, 281474955476993.0, 0x1.000000ac00cbbp+48},
        {28, 281475044868097.0, 0x1.000003f64afaep+48},
        {24, 281475118268417.0, 0x1.00000820afb7bp+48},
    }};
    for (const auto& [n, prime, scale] : basis == RotationBasis::Compact ? compact : standard) {
        require(crypto->GetModReduceFactor(n - 1) == prime && nominal_scale(context, 54 - n) == scale,
                "wrong Q54 modeled attention delayed prime or scale");
    }
}

void check_q54_modeled_attention_profile(const CryptoContext<DCRTPoly>& context, int threads = 1,
                                         RotationBasis basis = RotationBasis::Standard) {
#if defined(WITH_REDUCED_NOISE) || (defined(WITH_OPENMP) && !defined(PLLM_OPENFHE_Q54_K4_OPENMP))
    require(false, "Q54 modeled attention requires the unreduced-noise serial build profile");
#endif
    static_assert(NATIVEINT == 64 && composed_ring == 131072 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    require(OpenFHEParallelControls.GetNumThreads() == threads &&
                context->FindAutomorphismIndex(4) == q54_attention_index,
            "wrong Q54 modeled attention thread budget or automorphism");
    check_q54_modeled_attention_scales(context, basis);
}

using Q54AttentionNode = std::tuple<PackedOp, uint16_t, uint16_t>;
constexpr std::array<Q54AttentionNode, 23> q54_score_graph{{
    {PackedOp::Multiply, 0, 1}, {PackedOp::Rotate, 3, 32}, {PackedOp::Add, 3, 4},
    {PackedOp::Rotate, 5, 64}, {PackedOp::Add, 5, 6}, {PackedOp::Rotate, 7, 64},
    {PackedOp::Rotate, 8, 64}, {PackedOp::Add, 7, 9}, {PackedOp::Rotate, 10, 256},
    {PackedOp::Add, 10, 11}, {PackedOp::Rotate, 12, 512}, {PackedOp::Add, 12, 13},
    {PackedOp::Rotate, 14, 1024}, {PackedOp::Add, 14, 15}, {PackedOp::Rotate, 16, 4},
    {PackedOp::Add, 16, 17}, {PackedOp::Rotate, 18, 4}, {PackedOp::Rotate, 19, 4},
    {PackedOp::Add, 18, 20}, {PackedOp::Rotate, 21, 16}, {PackedOp::Add, 21, 22},
    {PackedOp::MultiplySlots, 23, 0}, {PackedOp::Add, 16, 24},
}};
constexpr std::array<Q54AttentionNode, 8> q54_weight_graph{{
    {PackedOp::Multiply, 101, 102}, {PackedOp::Rotate, 103, 4}, {PackedOp::Add, 103, 104},
    {PackedOp::Rotate, 105, 4}, {PackedOp::Rotate, 106, 4}, {PackedOp::Add, 105, 107},
    {PackedOp::Rotate, 108, 16}, {PackedOp::Add, 108, 109},
}};
using Q54AttentionAlignment = std::tuple<uint16_t, uint16_t, uint32_t, uint32_t>;
constexpr std::array<Q54AttentionAlignment, 15> q54_attention_alignments{{
    {25, 16, 42, 41}, {29, 26, 40, 39}, {30, 25, 41, 40}, {46, 29, 39, 38}, {34, 27, 40, 39},
    {42, 32, 39, 38}, {48, 47, 38, 37}, {52, 51, 37, 36}, {68, 64, 36, 35}, {75, 73, 34, 33},
    {89, 85, 32, 31}, {103, 101, 30, 28}, {117, 113, 27, 26}, {126, 103, 27, 24}, {138, 125, 23, 22},
}};
// Canonical SSA, physical substeps, displacement per substep.
using Q54AttentionRotation = std::tuple<uint16_t, unsigned, unsigned>;
constexpr std::array<Q54AttentionRotation, 27> q54_attention_rotations{{
    {4, 1, 32}, {6, 1, 64}, {8, 1, 64}, {9, 1, 64}, {11, 1, 256}, {13, 1, 512}, {15, 2, 512},
    {17, 1, 4}, {19, 1, 4}, {20, 1, 4}, {22, 4, 4}, {55, 1, 4}, {57, 1, 4}, {58, 1, 4}, {60, 4, 4},
    {76, 1, 4}, {78, 1, 4}, {79, 1, 4}, {81, 4, 4}, {104, 1, 4}, {106, 1, 4}, {107, 1, 4},
    {109, 4, 4}, {127, 1, 4}, {129, 1, 4}, {130, 1, 4}, {132, 4, 4},
}};

// Profiles check their canonical graph and execution order before scheduling.
// The same ledger checks the legacy and refined modeled states.
template <std::size_t Operations, std::size_t Alignments, std::size_t Rotations>
Q54ReorderedAttention remap_q54_attention_schedule(
    const PackedPlan& canonical, const std::array<uint16_t, Operations>& order,
    uint16_t value_start, uint16_t value_cut, bool modeled,
    const std::array<Q54AttentionAlignment, Alignments>& alignments,
    const std::array<Q54AttentionRotation, Rotations>& rotations, bool raw_terminal = false) {
    static_assert(Operations > 0 && Operations <= std::numeric_limits<uint16_t>::max() - 2);
    constexpr auto terminal = Operations + 2;
    require(canonical.steps.size() == Operations && canonical.uses.size() == terminal + 1,
             "wrong Q54 reordered attention shape");
    require(order.back() == terminal, "wrong Q54 reordered attention terminal");
    Q54ReorderedAttention result{{{}, std::vector<uint32_t>(terminal + 1), canonical.rotation_basis},
        {q54_block.score_towers(), q54_block.score_towers(), q54_block.value_towers()}, {}, {}, {}};
    std::vector<Q54AttentionState> states{{result.towers[0], 1}, {result.towers[1], 1}, {result.towers[2], 1}};
    auto next_alignment = alignments.begin();
    auto next_rotation = rotations.begin();
    std::array<int, terminal + 1> remap;
    remap.fill(-1);
    std::iota(remap.begin(), remap.begin() + 3, 0);
    for (const auto ssa : order) {
        require(ssa >= 3 && ssa <= terminal && remap[ssa] == -1, "wrong Q54 reordered attention permutation");
        auto step = canonical.steps[ssa - 3];
        const auto move_operand = [&](uint16_t operand) {
            require(operand < remap.size() && remap[operand] >= 0, "wrong Q54 reordered attention dependency");
            ++result.plan.uses[remap[operand]];
            return static_cast<uint16_t>(remap[operand]);
        };
        step.left = move_operand(step.left);
        auto raw_towers = result.towers[step.left];
        if (is_binary(step.op)) {
            step.rhs = move_operand(step.rhs);
            raw_towers = std::min(raw_towers, result.towers[step.rhs]);
        }
        const bool product = step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots;
        bool drop = (product && ssa != value_start) || ssa == value_cut;
        uint32_t raw_run = ssa >= value_start && ssa <= value_cut ? 24 : 0;
        if (modeled) {
            if (ssa <= 23) {
                raw_run = 43;
                drop = false;
            } else if (ssa >= 103 && ssa <= 110) {
                raw_run = 28;
                drop = ssa == 110;
            } else if (raw_terminal && ssa == terminal) {
                raw_run = q54_block.residual_towers() + 2;
                drop = false;
            }
            const auto left = states.at(step.left);
            const auto right = is_binary(step.op) ? states.at(step.rhs) : Q54AttentionState{};
            raw_towers = is_binary(step.op) ? std::min(left.towers, right.towers) : left.towers;
            if (is_binary(step.op)) {
                require(left.degree == right.degree, "wrong Q54 modeled attention operand degree");
                if (left.towers != right.towers) {
                    const auto& node = canonical.steps[ssa - 3];
                    const auto source = left.towers > right.towers ? node.left : node.rhs;
                    require(left.degree == 1 && next_alignment != alignments.end() &&
                                *next_alignment == Q54AttentionAlignment{ssa, source,
                                    std::max(left.towers, right.towers), raw_towers},
                            "wrong Q54 modeled attention alignment");
                    ++next_alignment;
                }
            }
            unsigned count = 0, shift = 0;
            if (step.op == PackedOp::Rotate) {
                count = physical_rotation_count(step.rhs, true, canonical.rotation_basis);
                shift = step.rhs / count;
                require(next_rotation != rotations.end() &&
                            *next_rotation == Q54AttentionRotation{ssa, count, shift} &&
                            step.rhs % count == 0 &&
                            std::find(q54_attention_shifts.begin(), q54_attention_shifts.end(), shift) !=
                                q54_attention_shifts.end(),
                        "wrong Q54 modeled attention physical rotation");
                ++next_rotation;
            }
            require(!product || left.degree == 1, "wrong Q54 modeled attention product degree");
            const Q54AttentionState raw{raw_towers, left.degree + product};
            require((raw_run ? raw == Q54AttentionState{raw_run, 2} : raw.degree == 1u + product) &&
                        (raw.degree == 1 || product || step.op == PackedOp::Add || step.op == PackedOp::Rotate),
                    "wrong Q54 modeled attention raw state");
            const Q54AttentionState output{raw_towers - drop, raw.degree - drop};
            result.modeled.push_back({ssa, left, right, raw, output, count, shift});
            states.push_back(output);
            // SSA103's slot is recycled only after its window uses finish.
            // The fork is a separate allocation with the remaining W*V use.
            const auto post = q54_attention_post_drop(ssa);
            result.post_drops.push_back(post);
            if (post.operand) {
                require(post.operand == ssa ? states.size() - 1 == post.operand : remap[post.operand] == post.operand,
                        "wrong Q54 modeled attention post-drop slot");
                auto& state = states.at(post.operand);
                require(state == Q54AttentionState{post.clone ? 28u : 43u, 2},
                        "wrong Q54 modeled attention post-drop input");
                state = {state.towers - 1, 1};
            }
            require(!raw_run || step.towers == raw_run - 1, "wrong Q54 modeled attention eager tower layout");
        }
        const auto after_drop = raw_towers - drop;
        require(after_drop == (raw_run && !drop ? raw_run : step.towers) && after_drop >= entry_towers,
                 "wrong Q54 reordered attention tower layout");
        step.towers = after_drop;
        remap[ssa] = static_cast<int>(result.towers.size());
        result.towers.push_back(after_drop);
        result.pre_drop_extra.push_back(raw_towers - after_drop);
        result.plan.steps.push_back(std::move(step));
    }
    if (modeled) {
        require(next_alignment == alignments.end() && next_rotation == rotations.end(),
                 "incomplete Q54 modeled attention alignment or rotation schedule");
        require(states.back() == Q54AttentionState{q54_block.residual_towers() + 1 + raw_terminal, 1u + raw_terminal},
                "wrong Q54 modeled attention terminal state");
    }
    for (std::size_t ssa = 0; ssa < remap.size(); ++ssa) {
        require(canonical.uses[ssa] == result.plan.uses[remap[ssa]], "wrong Q54 reordered attention uses");
    }
    return result;
}

Q54ReorderedAttention remap_q54_delayed_attention(const PackedPlan& canonical, const Q54AttentionOrder& order,
                                                   bool modeled = false) {
    check_generated_q54_value_suffix(canonical);
    if (modeled) {
        require(order == q54_reordered_attention_order(), "wrong Q54 modeled attention execution order");
        const auto graph_matches = [&](const auto& graph, uint16_t start) {
            return std::equal(graph.begin(), graph.end(), canonical.steps.begin() + start - 3,
                [](const auto& node, const auto& step) {
                    return node == Q54AttentionNode{step.op, step.left, step.rhs};
                });
        };
        require(graph_matches(q54_score_graph, 3), "wrong Q54 modeled score graph");
        require(graph_matches(q54_weight_graph, 103), "wrong Q54 modeled weight graph");
    }
    for (const auto ssa : {46, 47}) {
        const auto& add = canonical.steps.at(ssa - 3);
        require(add.op == PackedOp::Add && add.left == (ssa == 46 ? 29 : 46) &&
                    add.rhs == (ssa == 46 ? 31 : 33) && add.coefficients.empty(),
                 "wrong Q54 reordered attention branch");
    }
    return remap_q54_attention_schedule(canonical, order, 126, 133, modeled,
                                        q54_attention_alignments, q54_attention_rotations);
}

template <std::size_t Operations>
uint32_t admit_q54_attention_schedule(const Q54ReorderedAttention& attention,
                                      const std::array<uint16_t, Operations>& order, uint16_t head,
                                      std::initializer_list<uint16_t> held, uint32_t sibling_towers) {
    require(head < 2 && held.size() == 2 && *held.begin() == 1 && *(held.begin() + 1) == 2 &&
                sibling_towers == (head == 0 ? q54_block.score_towers() : q54_block.residual_towers()),
             "wrong Q54 reordered attention coowners");
    // Held inputs are charged once via the incoming tower inventory, then
    // kept past last SSA use. The sibling is a distinct external owner.
    require(attention.modeled.empty() == attention.post_drops.empty(), "wrong Q54 modeled attention admission layout");
    if (!attention.modeled.empty()) {
        require(attention.modeled.size() == order.size() && attention.post_drops.size() == order.size(),
                "wrong Q54 modeled attention admission layout");
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto post = q54_attention_post_drop(order[i]);
            require(attention.modeled[i].ssa == order[i] && attention.post_drops[i].operand == post.operand &&
                        attention.post_drops[i].clone == post.clone,
                    "wrong Q54 modeled attention admission drop schedule");
        }
    }
    const PackedAttentionAllocation allocation{sibling_towers, attention.pre_drop_extra,
                                                attention.modeled.empty() ? nullptr : &attention.post_drops};
    return admit_packed_liveness(attention.plan, attention.towers, 3, 2, q54_block, UnaryMode::None,
                                 0, 0, {Operations}, held, &allocation);
}

uint32_t admit_q54_reordered_attention(const Q54ReorderedAttention& attention, uint16_t head,
                                        std::initializer_list<uint16_t> held, uint32_t sibling_towers) {
    return admit_q54_attention_schedule(attention, q54_reordered_attention_order(), head, held, sibling_towers);
}

#include "q54_refined_plan.inc"

Q54ModeledAttentionSchedule Q54ModeledAttentionSchedule::admit(const PackedPlan& canonical,
                                                              Q54AttentionProfile profile) {
    if (profile == Q54AttentionProfile::RefinedPre64) {
        auto program = remap_q54_k4_delayed_attention(canonical, q54_k4_attention_order());
        admit_q54_k4_delayed_attention(program);
        return Q54ModeledAttentionSchedule(std::move(program));
    }
    require(profile == Q54AttentionProfile::LegacyK1, "unknown Q54 modeled attention profile");
    auto program = remap_q54_delayed_attention(canonical, q54_reordered_attention_order(), true);
    require(admit_q54_reordered_attention(program, 0, {1, 2}, q54_block.score_towers()) == 412 &&
                admit_q54_reordered_attention(program, 1, {1, 2}, q54_block.residual_towers()) == 389,
             "wrong Q54 modeled attention tower peak");
    return Q54ModeledAttentionSchedule(std::move(program));
}

#include "q54_k4_sealed_plan.inc"

GeneratedQ54Plan read_generated_q54_role_plan(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                             bool fresh_tail, bool balanced_mlp, bool rotation_parity, bool fourfold,
                                             bool early_value, Q54RoleProfile role,
                                             const Q54TrainedLaunch* launch = nullptr) {
    require(role == Q54RoleProfile::Standard ||
                (fourfold && !(fresh_tail || balanced_mlp || rotation_parity || early_value)),
             "delayed input RMS requires the pinned full fourfold candidate");
    require((role == Q54RoleProfile::TrainedK4Pre64) == (launch != nullptr), "wrong Q54 trained launch binding");
    if (launch) {
        return read_trained_q54_k4_plan(wire, context, *launch);
    }
    if (q54_refined_k4_role(role)) {
        return read_generated_q54_k4_plan(wire, context, q54_role_basis(role));
    }
    if (role == Q54RoleProfile::DelayedK1) {
        check_q54_modeled_attention_profile(context);
    }
    return read_generated_q54_plan(wire, context, fresh_tail, balanced_mlp, fourfold, early_value);
}

Q54RmsProfile q54_modeled_rms_profile(Q54RoleProfile role) {
    require(role != Q54RoleProfile::Standard, "missing Q54 modeled prefix profile");
    if (role == Q54RoleProfile::TrainedK4Pre64) {
        return Q54RmsProfile::TrainedK4;
    }
    if (role == Q54RoleProfile::CompactK4Pre64) {
        return Q54RmsProfile::GeneratedK4Compact48;
    }
    return role == Q54RoleProfile::RefinedK4Pre64 ? Q54RmsProfile::GeneratedK4 : Q54RmsProfile::LegacyDelayed;
}

Q54DelayedRms begin_q54_modeled_prefix(const CryptoContext<DCRTPoly>& context, const std::string& epoch,
                                      Q54RoleProfile role, Q54RmsAudit& audit, const GeneratedQ54Plan& plan,
                                      uint32_t phase) {
    const auto profile = q54_modeled_rms_profile(role);
    const auto attention = q54_refined_k4_role(role) ? Q54AttentionProfile::RefinedPre64 : Q54AttentionProfile::LegacyK1;
    require(audit.profile() == profile && plan.attention_profile == attention && phase < two_decode_phases &&
                plan.normalization.at(phase).rotation_basis == q54_role_basis(role),
            "wrong Q54 modeled prefix profile or phase");
    const auto terminal = q54_rms::detail::schedule_for(profile).terminal;
    const auto& norm = plan.normalization.at(phase);
    const auto& dense = plan.qkv.at(phase);
    require(norm.steps.size() == terminal && norm.steps.back().towers == q54_norm_towers &&
                dense.rows == q54_phase_shape(phase).rows && dense.biases.size() == unary_dense_tiles * refresh_slots,
            "wrong Q54 modeled prefix RMS terminal or QKV extent");
    const auto& gamma = norm.steps.back().coefficients;
    audit.begin_phase(phase, gamma, dense.diagonals);
    audit.require_phase(context, epoch, phase, gamma);
    return {phase, audit};
}

// Only the generated evaluator can invoke this arithmetic, inside a live
// HeadPair claim. Admission accounts for both resident owners and the sibling.
class Q54DelayedValueAttention {
private:
    friend class GeneratedQ54Evaluator;
    Q54DelayedValueAttention(const Q54DelayedValueAttention&) = delete;
    Q54DelayedValueAttention(Q54DelayedValueAttention&&) = delete;
    Q54DelayedValueAttention& operator=(const Q54DelayedValueAttention&) = delete;
    Q54DelayedValueAttention& operator=(Q54DelayedValueAttention&&) = delete;

    Q54DelayedValueAttention(const CryptoContext<DCRTPoly>& context, const PackedPlan& canonical)
        : context_(context) {
#if defined(WITH_REDUCED_NOISE)
        require(false, "the Q54 delayed evaluator requires the unreduced-noise build profile");
#endif
        require(OpenFHEParallelControls.GetNumThreads() == 1, "wrong Q54 delayed evaluator thread budget");
        require(nominal_scale(context, 30) == 0x1.0002d99f18ca4p+42 &&
                    nominal_scale(context, 31) == 0x1.0002d23e318afp+42 &&
                    std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters())
                            ->GetModReduceFactor(23) == 4398239711233.0 &&
                    context->FindAutomorphismIndex(4) == 625,
                "wrong Q54 delayed evaluator public parameters");
        auto attention = remap_q54_delayed_attention(canonical, q54_reordered_attention_order());
        require(admit_q54_reordered_attention(attention, 0, {1, 2}, q54_block.score_towers()) == 412 &&
                    admit_q54_reordered_attention(attention, 1, {1, 2}, q54_block.residual_towers()) == 389,
                "wrong Q54 delayed evaluator tower peak");
        plan_ = std::move(attention.plan);
    }

    Ciphertext<DCRTPoly> evaluate(Ciphertext<DCRTPoly> query, const ResidentKV& resident) const {
        check_continuation_state(context_, query, q54_block.score_towers(), true);
        check_continuation_state(context_, resident.key, q54_block.score_towers(), true);
        check_continuation_state(context_, resident.value, q54_block.value_towers(), true);
        // Only the two temporary SSA references co-own the resident pair.
        std::vector<Ciphertext<DCRTPoly>> inputs;
        inputs.reserve(3);
        inputs.push_back(std::move(query));
        inputs.push_back(resident.key);
        inputs.push_back(resident.value);
        require(inputs[0].use_count() == 1 && inputs[1].use_count() == 2 && inputs[2].use_count() == 2,
                "wrong Q54 delayed evaluator ciphertext owners");
        return evaluate_packed_plan(context_, plan_, std::move(inputs), true, nullptr, nullptr, this);
    }

    const CryptoContext<DCRTPoly>& context_;
    PackedPlan plan_;
};

void project_q54_raw_head(const CryptoContext<DCRTPoly>& context, const std::string& tag,
                          Ciphertext<DCRTPoly> activation, const std::vector<double>& diagonals,
                          uint32_t rows, uint32_t head, std::vector<Ciphertext<DCRTPoly>>& tiles) {
    // Keep the rotation chain at product scale. Each baby owns its
    // rescale only after its successor has consumed the raw ciphertext.
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    constexpr auto stride = PackedBlock::feature_stride;
    constexpr auto width = PackedBlock::width;
    DenseBabies babies;
    for (uint32_t baby = 0; baby < babies.size(); ++baby) {
        check_q54_attention_owner(context, *crypto, tag, activation, {22, 2});
        Ciphertext<DCRTPoly> next;
        if (baby + 1 < babies.size()) {
            next = context->EvalRotate(activation, stride);
        }
        context->GetScheme()->ModReduceInternalInPlace(activation, 1);
        check_q54_attention_owner(context, *crypto, tag, activation, {21, 1});
        babies[baby] = std::move(activation);
        activation = std::move(next);
    }
    accumulate_dense_babies(context, babies, diagonals.data() + head * q54_block.heads * width * width,
                            rows, width, stride, false, tiles);
}

// Private to the generated delayed prefix, behind the live HeadPair claim.
class Q54ModeledAttention {
private:
    friend class GeneratedQ54Evaluator;
    Q54ModeledAttention(const Q54ModeledAttention&) = delete;
    Q54ModeledAttention& operator=(const Q54ModeledAttention&) = delete;

    Q54ModeledAttention(const CryptoContext<DCRTPoly>& context, const PackedPlan& canonical, Q54AttentionProfile profile,
                        int threads = 1)
        : context_(context), schedule_(Q54ModeledAttentionSchedule::admit(canonical, profile)) {
        check_q54_modeled_attention_profile(context_, threads, canonical.rotation_basis);
    }

    Ciphertext<DCRTPoly> evaluate(Ciphertext<DCRTPoly> query, const ResidentKV& resident,
                                  const ContinuationKeys& keys, unsigned phase) const {
        keys.require_loaded_attention_keys(context_, phase);
        const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context_->GetCryptoParameters());
        const auto& tag = keys.tag();
        const Q54AttentionState score{q54_block.score_towers(), 1};
        const Q54AttentionState value{q54_block.value_towers(), 1};
        check_q54_attention_owner(context_, *crypto, tag, query, score);
        check_q54_attention_owner(context_, *crypto, tag, resident.key, score);
        check_q54_attention_owner(context_, *crypto, tag, resident.value, value);
        require(!resident.negative_anchor && query != resident.key && query != resident.value &&
                    resident.key != resident.value, "aliased Q54 modeled attention inputs");
        std::vector<Ciphertext<DCRTPoly>> inputs;
        inputs.reserve(3);
        inputs.push_back(std::move(query));
        inputs.push_back(resident.key);
        inputs.push_back(resident.value);
        auto activation = evaluate_packed_plan(context_, schedule_.program().plan, std::move(inputs), true,
                                                nullptr, nullptr, nullptr, {}, nullptr,
                                                Q54AttentionExecution{schedule_, keys, phase});
        check_q54_attention_owner(context_, *crypto, tag, activation, schedule_.program().modeled.back().output);
        require(resident.key.use_count() == 1 && resident.value.use_count() == 1,
                "Q54 modeled attention SSA references to resident K/V survived");
        return activation;
    }

    void project(Ciphertext<DCRTPoly> activation, const ContinuationKeys& keys,
                 const std::vector<double>& diagonals, uint32_t rows, uint32_t head,
                 std::vector<Ciphertext<DCRTPoly>>& tiles) const {
        if (schedule_.program().modeled.back().output.degree == 1) {
            accumulate_attention_output(context_, std::move(activation), q54_block, diagonals, rows, head, tiles);
            return;
        }
        project_q54_raw_head(context_, keys.tag(), std::move(activation), diagonals, rows, head, tiles);
    }

    const CryptoContext<DCRTPoly>& context_;
    Q54ModeledAttentionSchedule schedule_;
};

class GeneratedQ54ClientFixture {
public:
    GeneratedQ54ClientFixture(const GeneratedQ54ClientFixture&) = delete;
    GeneratedQ54ClientFixture(GeneratedQ54ClientFixture&& other) noexcept
        : bytes_(std::exchange(other.bytes_, {})), fresh_tail_(other.fresh_tail_), trained_(other.trained_) {}

    bool fresh_tail() const { return fresh_tail_; }
    bool trained() const { return trained_; }

    std::string take() && {
        require(bytes_.size() == (fresh_tail_ ? q54_fresh_fixture_bytes : q54_generated_fixture_bytes),
                "generated Q54 client fixture already spent");
        return std::exchange(bytes_, {});
    }

private:
    friend GeneratedQ54ClientFixture read_generated_q54_client_fixture(std::istream& wire, bool fresh_tail);
    friend GeneratedQ54ClientFixture read_trained_q54_client_fixture(std::istream& wire, const Q54TrainedLaunch& launch);
    GeneratedQ54ClientFixture(std::string bytes, bool fresh_tail, bool trained = false)
        : bytes_(std::move(bytes)), fresh_tail_(fresh_tail), trained_(trained) {}
    std::string bytes_;
    bool fresh_tail_;
    bool trained_;
};

[[maybe_unused]] GeneratedQ54ClientFixture read_generated_q54_client_fixture(std::istream& wire, bool fresh_tail = false) {
    return GeneratedQ54ClientFixture(read_generated_payload(
        wire, fresh_tail ? q54_fresh_fixture_bytes : q54_generated_fixture_bytes,
        fresh_tail ? q54_fresh_fixture_digest : q54_generated_fixture_digest, "generated Q54 client fixture pin differs"),
        fresh_tail);
}

GeneratedQ54ClientFixture read_trained_q54_client_fixture(std::istream& wire, const Q54TrainedLaunch& launch) {
    auto bytes = read_generated_payload(wire, q54_generated_fixture_bytes, digest_hex(launch.fixture),
                                        "trained Q54 client fixture digest differs");
    Q54PlanBuffer buffer(bytes);
    std::istream fixture(&buffer);
    std::array<double, refresh_slots> source{};
    for (uint32_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto rows = q54_phase_shape(phase).rows;
        for (uint32_t slot = 0; slot < refresh_slots; ++slot) {
            source[slot] = read_f64(fixture, "short trained Q54 source");
            const bool active = slot / unary_dense_stride < q54_rms::detail::hidden &&
                                slot % unary_dense_stride < rows;
            require(active ? std::isfinite(source[slot]) : source[slot] == 0, "invalid trained Q54 source slot");
        }
        for (uint32_t slot = 0; slot < refresh_slots; ++slot) {
            const auto skip = read_f64(fixture, "short trained Q54 skip");
            const auto row = slot % PackedBlock::feature_stride;
            if (row < rows) {
                const auto feature = slot / PackedBlock::feature_stride;
                require(std::memcmp(&skip, &source[feature * unary_dense_stride + row], sizeof(skip)) == 0,
                        "trained Q54 skip differs from source");
            } else {
                require(skip == 0, "invalid trained Q54 skip padding");
            }
            const auto lifted = std::ldexp(skip, 2);
            require(std::isfinite(lifted) && std::ldexp(lifted, -2) == skip, "invalid trained Q54 skip lift");
        }
    }
    pllm::openfhe::require_end_of_key_stream(fixture);
    return GeneratedQ54ClientFixture(std::move(bytes), false, true);
}

enum class Q54RequestOperand : uint32_t { Source, Skip, FreshResidual };

uint32_t q54_request_frame(uint32_t phase, Q54RequestOperand operand) {
    require(phase < two_decode_phases, "invalid Q54 request phase");
    if (operand == Q54RequestOperand::FreshResidual) {
        return 0x51353440U + phase;
    }
    return 0x51353400U + 2 * phase + static_cast<uint32_t>(operand);
}

uint32_t q54_request_towers(Q54RequestOperand operand) {
    static_assert(q54_skip_towers == post_mlp_input_towers);
    return operand == Q54RequestOperand::Source ? q54_source_towers : q54_skip_towers;
}

pllm::openfhe::RecordDigest write_q54_request_operand(std::ostream& request, const CryptoContext<DCRTPoly>& context,
                               const std::string& epoch, uint32_t phase, Q54RequestOperand operand,
                               const Ciphertext<DCRTPoly>& value) {
    require(value && value->GetKeyTag() == epoch, "Q54 request operand belongs to another epoch");
    const auto towers = q54_request_towers(operand);
    const auto frame_id = q54_request_frame(phase, operand);
    require(static_cast<bool>(request.put(static_cast<char>(frame_id & 0xff))), "Q54 request header write failed");
    const auto digest = pllm::openfhe::write_bound_ciphertext_frame(
        request, frame_id, epoch, *ciphertext_basis(context, towers),
        [&](std::ostream& frame) { write_refresh_ciphertext(frame, context, value, towers, refresh_slots, true); });
    require(static_cast<bool>(request.write(reinterpret_cast<const char*>(digest.data()), digest.size())),
            "Q54 request digest write failed");
    return digest;
}

Ciphertext<DCRTPoly> read_q54_request_operand(std::istream& request, const CryptoContext<DCRTPoly>& context,
                                            const std::string& epoch, uint32_t phase, Q54RequestOperand operand,
                                            pllm::openfhe::RecordDigest* verified = nullptr) {
    const auto towers = q54_request_towers(operand);
    const auto frame_id = q54_request_frame(phase, operand);
    require(request.get() == static_cast<int>(frame_id & 0xff), "Q54 request role or phase differs");
    Ciphertext<DCRTPoly> value;
    const auto digest = pllm::openfhe::read_bound_ciphertext_frame(
        request, frame_id, epoch, *ciphertext_basis(context, towers),
        [&](std::istream& frame) { value = read_refresh_ciphertext(frame, context, epoch, towers, refresh_slots, true); });
    pllm::openfhe::RecordDigest received{};
    require(static_cast<bool>(request.read(reinterpret_cast<char*>(received.data()), received.size())) &&
                received == digest, "Q54 request frame binding differs");
    require(value.use_count() == 1, "Q54 request operand has a second owner");
    if (verified) {
        *verified = digest;
    }
    return value;
}

template <typename WriteOperand>
pllm::openfhe::ReplyTranscript::Inputs consume_generated_q54_fixture(
    GeneratedQ54ClientFixture verified, const WriteOperand& write_operand, bool fourfold = false) {
    // C++17 istringstream copies its string. Borrow the sole verified
    // allocation and read one operand into slot workspace at a time.
    const bool fresh_tail = verified.fresh_tail();
    const double skip_limit = verified.trained() ? std::numeric_limits<double>::max() : 0.0625;
    require(!fourfold || !fresh_tail, "generated Q54 fourfold requires full fixture");
    auto bytes = std::move(verified).take();
    class FixtureBuffer : public std::streambuf {
    public:
        explicit FixtureBuffer(std::string& bytes) {
            setg(bytes.data(), bytes.data(), bytes.data() + bytes.size());
        }
    } buffer(bytes);
    std::istream fixture(&buffer);
    std::vector<double> slots(refresh_slots);
    pllm::openfhe::ReplyTranscript::Inputs inputs{};
    static_assert(two_decode_phases == pllm::openfhe::ReplyTranscript::phases);
    for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
        const auto next = [&](Q54RequestOperand operand) {
            for (auto& slot : slots) {
                slot = read_f64(fixture, "short Q54 client operand");
            }
            if (fourfold && operand == Q54RequestOperand::Skip) {
                scale_generated_q54_coefficients(slots, 2, skip_limit);
            }
            return write_operand(phase, operand, slots);
        };
        if (fresh_tail) {
            inputs[phase] = next(Q54RequestOperand::FreshResidual);
        } else {
            const auto source = next(Q54RequestOperand::Source);
            const auto skip = next(Q54RequestOperand::Skip);
            inputs[phase] = pllm::openfhe::bind_q54_reply_inputs(source, skip);
        }
    }
    pllm::openfhe::require_end_of_key_stream(fixture);
    return inputs;
}

// Only the client owns the pre-admission fixture and its supplied secret.
// The caller writes key records and operands only after the verified ACK.
[[maybe_unused]] pllm::openfhe::ReplyTranscript::Inputs write_generated_q54_request(
    std::ostream& request, GeneratedQ54ClientFixture fixture, const PrivateKey<DCRTPoly>& secret,
    bool fourfold = false) {
    require(secret != nullptr, "missing Q54 client secret");
    const auto context = secret->GetCryptoContext();
    require(context->GetRingDimension() == composed_ring &&
                context->GetCryptoParameters()->GetElementParams()->GetParams().size() == q54_source_towers,
            "wrong generated Q54 client context");
    const auto& epoch = secret->GetKeyTag();
    return consume_generated_q54_fixture(std::move(fixture),
        [&](uint32_t phase, Q54RequestOperand operand, const std::vector<double>& slots) {
            const auto plain = context->MakeCKKSPackedPlaintext(
                slots, 1, q54_source_towers - q54_request_towers(operand), nullptr, refresh_slots);
            return write_q54_request_operand(request, context, epoch, phase, operand, context->Encrypt(secret, plain));
        }, fourfold);
}

// Same norm/final order as the existing post-MLP reply pair.
using GeneratedQ54ReplyPair = std::array<Ciphertext<DCRTPoly>, 2>;

void check_q54_tail_operand(const CryptoContext<DCRTPoly>& context, const Ciphertext<DCRTPoly>& value,
                           const std::string& epoch, uint32_t towers) {
    require(value.use_count() == 1 && value->GetKeyTag() == epoch, "Q54 tail operand owner or epoch differs");
    check_continuation_state(context, value, towers, true);
}

// The token owns the original and the private sealed copy until RMS starts.
class GeneratedQ54TailRetirement;
class GeneratedQ54TailInput {
public:
    GeneratedQ54TailInput(const CryptoContext<DCRTPoly>& context, const Q54Binding& binding,
                          Ciphertext<DCRTPoly>&& original)
        : phase_(binding.phase), epoch_(binding.epoch),
          sealed_(std::make_shared<Q54Custody>(context, binding, Q54Custody::Kind::Residual)),
          original_(std::move(original)) {
        sealed_->seal_residual(original_);
    }

    GeneratedQ54TailInput(GeneratedQ54TailInput&&) = default;

    Ciphertext<DCRTPoly> take_original_for_tail() {
        require(sealed_ && original_.use_count() == 1, "Q54 tail needs the sole residual owner");
        return std::move(original_);
    }

    template <typename Normalize, typename Delta, typename AddSkip, typename BorrowResidual = std::nullptr_t>
    GeneratedQ54ReplyPair evaluate(const CryptoContext<DCRTPoly>& context, const Q54Binding& expected,
                                  const Normalize& normalize, const Delta& delta, const AddSkip& add_skip,
                                  const BorrowResidual& borrow_residual = nullptr) && {
        Ciphertext<DCRTPoly> normalized;
        std::shared_ptr<Q54Custody> slot;
        {
            // Consume before checking anything. Any refusal destroys the token
            // and closes its scratch, including a surviving input alias.
            auto token = std::move(*this);
            auto original = token.take_original_for_tail();
            require(token.phase_ == expected.phase && token.epoch_ == expected.epoch,
                    "Q54 tail phase or epoch differs");
            check_q54_tail_operand(context, original, expected.epoch, post_mlp_input_towers);
            const std::weak_ptr<CiphertextImpl<DCRTPoly>> before_rms = original;
            if constexpr (!std::is_same_v<BorrowResidual, std::nullptr_t>) {
                borrow_residual(std::as_const(*original));
                check_q54_tail_operand(context, original, expected.epoch, post_mlp_input_towers);
            }
            normalized = normalize(std::move(original));
            require(before_rms.expired(), "Q54 tail RMS kept the original alive");
            slot = std::move(token.sealed_);
        }
        check_q54_tail_operand(context, normalized, expected.epoch, post_mlp_norm_towers);
        auto update = delta(normalized);
        check_q54_tail_operand(context, normalized, expected.epoch, post_mlp_norm_towers);
        check_q54_tail_operand(context, update, expected.epoch, entry_towers);
        auto skip = slot->take_residual(expected);
        slot.reset();
        check_q54_tail_operand(context, skip, expected.epoch, post_mlp_input_towers);
        auto final = add_skip(std::move(update), std::move(skip));
        check_q54_tail_operand(context, normalized, expected.epoch, post_mlp_norm_towers);
        check_q54_tail_operand(context, final, expected.epoch, entry_towers);
        return {std::move(normalized), std::move(final)};
    }

private:
    friend class GeneratedQ54TailRetirement;
    uint32_t phase_;
    std::string epoch_;
    std::shared_ptr<Q54Custody> sealed_;
    Ciphertext<DCRTPoly> original_;
};

class GeneratedQ54TailRetirement {
public:
    void track(const GeneratedQ54TailInput& tail) {
        original_ = tail.original_;
        seal_ = tail.sealed_;
    }

    void track_replies(const GeneratedQ54ReplyPair& replies) {
        replies_ = {replies[0], replies[1]};
    }

    void require_retired() const {
        require(seal_.expired(), "Q54 previous tail token is live");
        require(original_.expired(), "Q54 previous residual original is live");
        require(replies_[0].expired() && replies_[1].expired(), "Q54 previous reply pair is live");
    }

private:
    std::weak_ptr<CiphertextImpl<DCRTPoly>> original_;
    std::weak_ptr<Q54Custody> seal_;
    std::array<std::weak_ptr<CiphertextImpl<DCRTPoly>>, 2> replies_;
};

constexpr std::array<uint32_t, 3> q54_delayed_reply_towers{post_mlp_input_towers, post_mlp_norm_towers, entry_towers};
constexpr std::array<uint8_t, 3> q54_delayed_reply_levels{34, 44, 52};
static_assert(q54_source_towers - q54_delayed_reply_towers[0] == q54_delayed_reply_levels[0] &&
              q54_source_towers - q54_delayed_reply_towers[1] == q54_delayed_reply_levels[1] &&
              q54_source_towers - q54_delayed_reply_towers[2] == q54_delayed_reply_levels[2]);

pllm::openfhe::ReplyTranscript q54_reply_transcript(
    const CryptoContext<DCRTPoly>& context, const pllm::openfhe::RecordDigest& session, const std::string& epoch,
    bool fresh_tail = false, bool rotation_parity = false, bool fourfold = false, bool early_value = false,
    Q54RoleProfile role = Q54RoleProfile::Standard, const Q54TrainedLaunch* launch = nullptr) {
    static_assert(two_decode_phases == pllm::openfhe::ReplyTranscript::phases);
    if (role != Q54RoleProfile::Standard) {
        require(fourfold && !(fresh_tail || rotation_parity || early_value) &&
                    context && context->GetCryptoParameters()->GetElementParams()->GetParams().size() == q54_source_towers,
                "wrong Q54 private delayed reply profile");
        const auto domain = role == Q54RoleProfile::TrainedK4Pre64 ? "pllm/openfhe/q54-trained-k4-pre64-reply/v1:"
            : role == Q54RoleProfile::CompactK4Pre64 ? "pllm/openfhe/q54-compact48-k4-pre64-reply/v1:"
            : role == Q54RoleProfile::RefinedK4Pre64 ? "pllm/openfhe/q54-private-refined-k4-pre64-reply/v1:"
                                                   : "pllm/openfhe/q54-private-delayed-attention-reply/v1:";
        return pllm::openfhe::ReplyTranscript::with_residual(
            domain + digest_hex(q54_plan_digest(fresh_tail, role, launch)) + digest_hex(session),
            epoch, {ciphertext_basis(context, q54_delayed_reply_towers[0]),
                    ciphertext_basis(context, q54_delayed_reply_towers[1]),
                    ciphertext_basis(context, q54_delayed_reply_towers[2])});
    }
    const auto domain = early_value ? "pllm/openfhe/q54-early-value-private-reply/v1:"
        : fourfold ? "pllm/openfhe/q54-fourfold-private-reply/v1:"
        : rotation_parity ? "pllm/openfhe/q54-rotation-parity-private-reply/v1:"
        : fresh_tail ? "pllm/openfhe/q54-fresh-tail-private-reply/v1:" : "pllm/openfhe/q54-private-reply/v1:";
    return {domain + digest_hex(q54_plan_digest(fresh_tail)) + digest_hex(session),
            epoch, {ciphertext_basis(context, post_mlp_norm_towers), ciphertext_basis(context, entry_towers)}};
}

void retire_q54_reply_pair(pllm::openfhe::ReplySpool& spool, const CryptoContext<DCRTPoly>& context,
                           const std::string& epoch, uint32_t phase, const pllm::openfhe::RecordDigest& input,
                           GeneratedQ54ReplyPair replies) {
    constexpr std::array<uint32_t, 2> towers{post_mlp_norm_towers, entry_towers};
    spool.append_pair(phase, input, [&](std::ostream& frame, uint32_t kind) {
        check_q54_tail_operand(context, replies[kind], epoch, towers[kind]);
        write_refresh_ciphertext(frame, context, replies[kind], towers[kind], refresh_slots, true);
        replies[kind].reset();
    });
}

class GeneratedQ54Evaluator {
public:
    GeneratedQ54Evaluator(std::istream& plan, const CryptoContext<DCRTPoly>& context, bool fresh_tail,
                          bool balanced_mlp, bool rotation_parity = false, bool fourfold = false,
                          bool early_value = false, Q54RoleProfile role = Q54RoleProfile::Standard,
                          const Q54TrainedLaunch* launch = nullptr)
        : plan_(read_generated_q54_role_plan(plan, context, fresh_tail, balanced_mlp, rotation_parity, fourfold,
                                              early_value, role, launch)),
          context_(context), fresh_tail_(fresh_tail), rotation_parity_(rotation_parity), fourfold_(fourfold),
          early_value_(early_value), role_(role), launch_(launch) {
        require(!rotation_parity_ || !fresh_tail_, "generated Q54 rotation parity requires full fixture");
        require(!fourfold_ || !rotation_parity_, "generated Q54 fourfold excludes rotation parity");
    }

private:
    friend void generated_q54_evaluator(OwnedProbeFd&, OwnedProbeFd&, OwnedProbeFd&, OwnedProbeFd&,
                                         bool, bool, bool, bool, bool, bool, Q54RoleProfile, int,
                                         const Q54TrainedLaunch*);

    int evaluator_threads_ = 1;

    bool modeled_prefix() const { return role_ != Q54RoleProfile::Standard; }

    struct Session {
        ContinuationKeys& keys;
        const GeneratedEpoch::Binding& confirmed;
        Q54RmsAudit* rms_audit;
    };

    struct PhaseLineage {
        const Session& session;
        const PackedPlan& attention;
        uint32_t phase;
        pllm::openfhe::RecordDigest source;
    };

    // The receiving role stages every decoded output before publication.
    void evaluate(ContinuationKeys& keys, std::istream& request, std::ostream& wire,
                  const GeneratedEpoch::Binding& confirmed, const std::function<void()>& close_request) {
        require(!spent_, "Q54 evaluator already spent");
        spent_ = true;
        require(keys.tag() == confirmed.tag && keys.rotation_basis() == q54_role_basis(role_),
                "Q54 evaluator session key epoch or basis differs");
        try {
            pllm::openfhe::ReplySpool spool(q54_reply_transcript(context_, confirmed.session, confirmed.tag,
                fresh_tail_, rotation_parity_, fourfold_, early_value_, role_, launch_));
            {
                std::optional<Q54RmsAudit> rms_audit;
                if (modeled_prefix()) {
                    rms_audit.emplace(context_, confirmed.tag, q54_modeled_rms_profile(role_));
                }
                const Session session{keys, confirmed, rms_audit ? &*rms_audit : nullptr};
                for (uint32_t phase = 0; phase < two_decode_phases; ++phase) {
                    evaluate_phase(session, request, spool, phase);
                }
                if (rms_audit) {
                    rms_audit->finish();
                }
            }
            spool.finish(request, wire, [&] {
                require(kv_.empty() && !raw_kv_, "Q54 final KV custody is live");
                tail_retirement_.require_retired();
                keys.finish();
                plan_ = {};
                close_request();
            });
        } catch (...) {
            kv_.abort();
            raw_kv_.reset();
            throw;
        }
    }

    void evaluate_phase(const Session& session, std::istream& request, pllm::openfhe::ReplySpool& spool,
                        uint32_t phase) {
        tail_retirement_.require_retired();
        pllm::openfhe::RecordDigest input{};
        auto residual = fresh_tail_
            ? read_q54_request_operand(request, context_, session.confirmed.tag, phase, Q54RequestOperand::FreshResidual,
                                        &input)
            : evaluate_prefix(session, request, phase, input);
        evaluate_tail(session.keys, spool, phase, input, std::move(residual));
    }

    void check_repack_handoff(const PhaseLineage& lineage, const PackedPlan& attention, std::size_t phase,
                              const ContinuationKeys* keys) const {
        require(!fresh_tail_ && phase == lineage.phase && phase < two_decode_phases &&
                    &attention == &lineage.attention && &attention == &plan_.attention.at(phase) &&
                    keys == &lineage.session.keys && keys->tag() == lineage.session.confirmed.tag,
                "Q54 repack handoff lineage differs");
        keys->require_loaded_attention_keys(context_, lineage.phase);
    }

    // Minted only from actual repack outputs and the verified Source lineage.
    // No owning aliases; the claim stays lexical to both heads.
    class HeadPair {
    public:
        HeadPair(const GeneratedQ54Evaluator& evaluator, const PhaseLineage& lineage,
                 const PackedPlan& attention, std::size_t phase, const ContinuationKeys* keys,
                 const Ciphertext<DCRTPoly>& query0, const Ciphertext<DCRTPoly>& query1, const ResidentKV& state)
            : evaluator_(evaluator), lineage_(lineage), attention_(attention), phase_(phase), keys_(keys) {
            check_lineage();
            require(!state.negative_anchor, "wrong Q54 repack owner layout");
            const std::array<const Ciphertext<DCRTPoly>*, 4> owners{&query0, &query1, &state.key, &state.value};
            for (std::size_t i = 0; i < owners.size(); ++i) {
                const auto& owner = *owners[i];
                check_owner(owner, i == 3 ? q54_block.value_towers() : q54_block.score_towers(), true);
                for (std::size_t j = 0; j < i; ++j) {
                    require(owner.get() != owners[j]->get(), "aliased Q54 repack operand");
                }
                operands_[i].record(owner);
            }
        }

        template <typename Evaluate>
        void run_modeled_head(uint32_t head, const Ciphertext<DCRTPoly>& query,
                              const Ciphertext<DCRTPoly>& other_query, const ResidentKV& state,
                              const Ciphertext<DCRTPoly>& projection, const Evaluate& evaluate) {
            run_head(0, head, query, state.key, state, [&] {
                if (head == 0) {
                    require(!projection && operands_[1].matches(other_query, 1), "wrong Q54 sibling query");
                    check_owner(other_query, q54_block.score_towers(), true);
                } else {
                    require(!other_query && projection_.matches(projection, 1), "wrong Q54 sibling projection");
                    check_owner(projection, q54_block.residual_towers(), false);
                }
                evaluate();
                require(!query, "Q54 evaluated query still live");
                check_owner(projection, q54_block.residual_towers(), false);
                projection_.record(projection);
            });
        }

        HeadPair(const HeadPair&) = delete;
        HeadPair(HeadPair&&) = delete;
        HeadPair& operator=(const HeadPair&) = delete;
        HeadPair& operator=(HeadPair&&) = delete;

        template <typename Evaluate>
        void run_head(uint32_t group, uint32_t head, const Ciphertext<DCRTPoly>& query,
                      const Ciphertext<DCRTPoly>& key, const ResidentKV& state, const Evaluate& evaluate) {
            const auto next = std::exchange(next_, burned);
            require(group == 0 && head < 2 && head == next, "wrong or spent Q54 head claim");
            check_lineage();
            check_resident(state);
            require(&key == &state.key && operands_[head].matches(query, 1), "wrong Q54 head operand");
            evaluate();
            next_ = head + 1;
        }

        void finish(uint32_t group, const ResidentKV& state) {
            const auto next = std::exchange(next_, burned);
            require(group == 0 && next == 2, "incomplete or spent Q54 head pair");
            check_lineage();
            check_resident(state);
        }

    private:
        void check_owner(const Ciphertext<DCRTPoly>& owner, uint32_t towers, bool exact) const {
            require(owner && owner.use_count() == 1 && owner->GetCryptoContext() == evaluator_.context_ &&
                        owner->GetKeyTag() == lineage_.session.confirmed.tag,
                    "wrong Q54 attention operand owner");
            check_continuation_state(evaluator_.context_, owner, towers, exact);
        }

        void check_lineage() const {
            evaluator_.check_repack_handoff(lineage_, attention_, phase_, keys_);
        }

        void check_resident(const ResidentKV& state) const {
            require(!state.negative_anchor && operands_[2].matches(state.key, 1) &&
                        operands_[3].matches(state.value, 1),
                    "wrong Q54 resident K/V owners");
        }

        const GeneratedQ54Evaluator& evaluator_;
        const PhaseLineage& lineage_;
        const PackedPlan& attention_;
        const std::size_t phase_;
        const ContinuationKeys* const keys_;
        std::array<WeakOwnerWitness<CiphertextImpl<DCRTPoly>>, 4> operands_;
        WeakOwnerWitness<CiphertextImpl<DCRTPoly>> projection_;
        static constexpr uint32_t burned = 3;
        uint32_t next_ = 0;
    };

    struct ModeledAttentionOperands {
        std::array<Ciphertext<DCRTPoly>, 2> queries;
        ResidentKV resident;
    };

    ModeledAttentionOperands evaluate_modeled_projection(
        const PhaseLineage& lineage, std::vector<Ciphertext<DCRTPoly>> input) {
        const auto& session = lineage.session;
        const auto phase = lineage.phase;
        require(modeled_prefix() && session.rms_audit && phase < two_decode_phases &&
                    &lineage.attention == &plan_.attention.at(phase) && session.keys.tag() == session.confirmed.tag,
                "wrong Q54 modeled projection lineage or custody phase");
        auto& audit = *session.rms_audit;
        const auto& norm = plan_.normalization.at(phase);
        const auto& dense = plan_.qkv.at(phase);
        const auto delayed_rms = begin_q54_modeled_prefix(context_, session.confirmed.tag, role_, audit, plan_, phase);
        auto gamma = evaluate_packed_plan(context_, norm, std::move(input), true,
                                          nullptr, nullptr, nullptr, {}, &delayed_rms);
        audit.finish_phase();
        session.keys.enter(KeyStage::Qkv);
        const Q54ModeledProjection projection(context_, session.keys, phase);
        auto tiles = projection.project(std::move(gamma), dense);
        session.keys.enter(KeyStage::Repack);
        auto operands = repack_modeled_attention(lineage, projection, std::move(tiles));
        session.keys.enter(KeyStage::Attention);
        check_repack_handoff(lineage, lineage.attention, phase, &session.keys);
        return operands;
    }

    ModeledAttentionOperands repack_modeled_attention(
        const PhaseLineage& lineage, const Q54ModeledProjection& projection, Q54ModeledProjection::Tiles tiles) {
        using q54_project::Lane;
        auto rounding = std::make_unique<q54_odd_root::Arena>();
        auto query0 = projection.drop_repack(projection.repack(tiles, Lane::Query0), Lane::Query0, *rounding);
        auto query1 = projection.repack(tiles, Lane::Query1);
        tiles[0].reset();
        query1 = projection.drop_repack(std::move(query1), Lane::Query1, *rounding);
        auto key_append = projection.repack(tiles, Lane::Key);
        auto value_append = projection.repack(tiles, Lane::Value);
        tiles[1].reset();

        const auto phase = lineage.phase;
        const auto& epoch = lineage.session.confirmed.tag;
        constexpr auto kind = Q54Custody::Kind::RawKv;
        std::array<Ciphertext<DCRTPoly>, 2> resident;
        if (phase != 0) {
            auto slot = std::move(raw_kv_);
            require(slot != nullptr, "missing or spent Q54 raw KV pair");
            resident = slot->take_raw_kv(q54_role_custody_binding(role_, fresh_tail_, epoch, phase - 1, kind, launch_));
        }
        auto& [raw_key, raw_value] = resident;
        projection.append_raw_kv(raw_key, raw_value, std::move(key_append), std::move(value_append));
        auto [score_key, attention_value] = projection.attention_prefix(raw_key, raw_value, *rounding);
        rounding.reset();
        std::unique_ptr<Q54Custody> next;
        if (phase + 1 < two_decode_phases) {
            next = std::make_unique<Q54Custody>(
                context_, q54_role_custody_binding(role_, fresh_tail_, epoch, phase, kind, launch_), kind);
            next->seal_raw_kv(raw_key, raw_value);
        }
        raw_key.reset();
        raw_value.reset();
        raw_kv_ = std::move(next);
        return {{std::move(query0), std::move(query1)}, {std::move(score_key), std::move(attention_value), {}}};
    }

    template <typename ReadSkip>
    Ciphertext<DCRTPoly> evaluate_modeled_attention(const PhaseLineage& lineage, ModeledAttentionOperands operands,
                                                   const ReadSkip& read_skip) {
        require(modeled_prefix() && lineage.session.rms_audit, "wrong Q54 modeled attention route");
        auto& queries = operands.queries;
        auto& resident = operands.resident;
        const auto& keys = lineage.session.keys;
        HeadPair witness(*this, lineage, lineage.attention, lineage.phase, &lineage.session.keys,
                         queries[0], queries[1], resident);
        const Q54ModeledAttention attention(context_, lineage.attention, plan_.attention_profile, evaluator_threads_);
        const auto rows = q54_phase_shape(lineage.phase).rows;
        std::vector<Ciphertext<DCRTPoly>> tiles(1);
        for (uint32_t head = 0; head < queries.size(); ++head) {
            witness.run_modeled_head(head, queries[head], queries[1 - head], resident, tiles.front(), [&] {
                auto activation = attention.evaluate(std::move(queries[head]), resident, keys, lineage.phase);
                attention.project(std::move(activation), keys, plan_.output_projection, rows, head, tiles);
            });
        }
        witness.finish(0, resident);
        // Only the sealed raw pair may cross phases. The live score K
        // and resident V have no use beyond the second head.
        resident = {};
        require(kv_.empty() && static_cast<bool>(raw_kv_) == (lineage.phase + 1 < two_decode_phases),
                "Q54 modeled KV retirement differs");
        auto skip = read_skip(q54_block.residual_towers());
        return add_attention_residual(context_, q54_block, std::move(tiles.front()), std::move(skip));
    }

    Ciphertext<DCRTPoly> evaluate_prefix(const Session& session, std::istream& request, uint32_t phase,
                                         pllm::openfhe::RecordDigest& request_digest) {
        auto& keys = session.keys;
        const auto& context = context_;
        require((session.rms_audit != nullptr) == modeled_prefix() &&
                    kv_.empty() == (modeled_prefix() || phase == 0) &&
                    static_cast<bool>(raw_kv_) == (modeled_prefix() && phase != 0),
                "Q54 prefix ownership differs");
        const auto& epoch = session.confirmed.tag;
        pllm::openfhe::RecordDigest source{};
        std::optional<pllm::openfhe::RecordDigest> skip;
        keys.enter(KeyStage::Norm);
        std::vector<Ciphertext<DCRTPoly>> input;
        input.push_back(read_q54_request_operand(request, context, epoch, phase, Q54RequestOperand::Source, &source));
        const PhaseLineage lineage{session, plan_.attention.at(phase), phase, source};
        const auto read_skip = [&](uint32_t towers) {
            require(towers == q54_skip_towers && !skip, "wrong or repeated Q54 skip request");
            return read_q54_request_operand(request, context, epoch, phase, Q54RequestOperand::Skip, &skip.emplace());
        };
        Ciphertext<DCRTPoly> residual;
        if (session.rms_audit) {
            auto operands = evaluate_modeled_projection(lineage, std::move(input));
            residual = evaluate_modeled_attention(lineage, std::move(operands), read_skip);
        } else {
            residual = evaluate_packed_prefix(lineage, std::move(input), read_skip);
        }
        require(skip.has_value(), "missing verified Q54 skip");
        check_q54_tail_operand(context, residual, epoch, q54_skip_towers);
        request_digest = pllm::openfhe::bind_q54_reply_inputs(lineage.source, *skip);
        return residual;
    }

    template <typename ReadSkip>
    Ciphertext<DCRTPoly> evaluate_packed_prefix(const PhaseLineage& lineage, std::vector<Ciphertext<DCRTPoly>> input,
                                                const ReadSkip& read_skip) {
        const auto& session = lineage.session;
        const auto phase = lineage.phase;
        auto& keys = session.keys;
        // Only a pinned full plan and its verified source frame can mint this claim.
        std::optional<Q54ParityClaim> parity;
        if (rotation_parity_ && phase == 0) {
            parity.emplace(Q54ParityLineage{&lineage.attention, &keys, session.confirmed.session, lineage.source});
        }
        auto normalized = evaluate_packed_plan(context_, plan_.normalization[phase], std::move(input), true);
        keys.enter(KeyStage::Qkv);
        auto qkv = evaluate_unary_dense(context_, normalized, plan_.qkv[phase]);
        normalized.reset();
        for (const auto& tile : qkv) {
            check_continuation_state(context_, tile, 44, true);
        }
        keys.enter(KeyStage::Repack);

        const auto binding =
            q54_role_custody_binding(role_, fresh_tail_, session.confirmed.tag, phase, Q54Custody::Kind::Kv, launch_);
        std::vector<ResidentKV> cache(q54_block.groups);
        const bool final_phase = phase + 1 == two_decode_phases;
        Ciphertext<DCRTPoly> residual;
        std::optional<Q54ParityRequest> rotation;
        if (parity) {
            rotation.emplace(Q54ParityRequest{*parity, session.confirmed.session, lineage.source});
        }
        const auto after_repack = [&](const PackedPlan& attention, std::size_t repack_phase,
                                      const ContinuationKeys* active_keys, const auto& queries, const auto& resident) {
            require(queries.size() == 2 && resident.size() == 1, "wrong Q54 packed repack layout");
            return HeadPair(*this, lineage, attention, repack_phase, active_keys, queries[0], queries[1], resident[0]);
        };
        evaluate_packed_block(context_, q54_block, lineage.attention, plan_.output_projection, cache, phase,
                              final_phase, read_skip, &residual, std::move(qkv), &keys, &kv_, &binding,
                              rotation ? &*rotation : nullptr, after_repack);
        if (parity) {
            parity->require_passed();
        }
        require(kv_.empty() == final_phase && !cache[0].key && !cache[0].value,
                "Q54 KV retirement differs");
        return residual;
    }

    void evaluate_tail(ContinuationKeys& keys, pllm::openfhe::ReplySpool& spool, uint32_t phase,
                       const pllm::openfhe::RecordDigest& input, Ciphertext<DCRTPoly> residual) {
        const auto& context = context_;
        const auto& epoch = keys.tag();
        const auto tail_binding =
            q54_role_custody_binding(role_, fresh_tail_, epoch, phase, Q54Custody::Kind::Residual, launch_);
        GeneratedQ54TailInput tail(context, tail_binding, std::move(residual));
        tail_retirement_.track(tail);
        keys.enter(KeyStage::Mlp);
        auto replies = std::move(tail).evaluate(context, tail_binding,
            [&](Ciphertext<DCRTPoly> original) {
                std::vector<Ciphertext<DCRTPoly>> inputs;
                inputs.push_back(std::move(original));
                return evaluate_packed_plan(context, plan_.residual_normalization[phase], std::move(inputs), true);
            },
            [&](const Ciphertext<DCRTPoly>& norm) {
                return evaluate_mlp_delta(context, norm, plan_.silu, plan_.mlp, tail_binding.active_rows);
            },
            [&](Ciphertext<DCRTPoly> delta, Ciphertext<DCRTPoly> skip) {
                return canonical_continuation(context, context->EvalAdd(delta, skip), entry_towers);
            },
            [&](const CiphertextImpl<DCRTPoly>& original) {
                if (modeled_prefix()) {
                    spool.append_residual(phase, input, [&](std::ostream& frame, uint32_t index) {
                        require(index == q54_delayed_reply_towers.size() * phase, "wrong Q54 delayed residual index");
                        write_refresh_ciphertext_payload(frame, context, original, post_mlp_input_towers);
                    });
                }
            });
        tail_retirement_.require_retired();
        tail_retirement_.track_replies(replies);
        retire_q54_reply_pair(spool, context, epoch, phase, input, std::move(replies));
        tail_retirement_.require_retired();
    }

    // Loaded from the full wire pin once; the only write thereafter retires it.
    GeneratedQ54Plan plan_;
    CryptoContext<DCRTPoly> context_;
    const bool fresh_tail_;
    const bool rotation_parity_;
    const bool fourfold_;
    const bool early_value_;
    const Q54RoleProfile role_;
    const Q54TrainedLaunch* const launch_;
    GeneratedQ54Kv kv_;
    std::unique_ptr<Q54Custody> raw_kv_;
    GeneratedQ54TailRetirement tail_retirement_;
    bool spent_ = false;
};

// Borrow the exact descriptor. The stream never duplicates or closes it;
// the caller explicitly flushes on success and closes through its owner.
class GeneratedQ54Output : private std::streambuf {
public:
    explicit GeneratedQ54Output(int fd) : fd_(fd), wire_(this) {
        setp(buffer_.data(), buffer_.data() + buffer_.size());
#ifdef __APPLE__
        require(fcntl(fd_, F_SETNOSIGPIPE, 1) == 0, "could not configure generated Q54 output pipe");
#endif
    }

    std::ostream& stream() { return wire_; }
    void finish() {
        require(static_cast<bool>(wire_.flush()), "could not flush generated Q54 output pipe");
    }

private:
    int sync() override {
        if (failed_) {
            return -1;
        }
        for (auto* next = pbase(); next != pptr();) {
            const auto count = ::write(fd_, next, pptr() - next);
            if (count < 0 && errno == EINTR) {
                continue;
            }
            if (count <= 0) {
                failed_ = true;
                return -1;
            }
            next += count;
        }
        setp(buffer_.data(), buffer_.data() + buffer_.size());
        return 0;
    }

    int_type overflow(int_type ch) override {
        if (sync() < 0) {
            return traits_type::eof();
        }
        if (!traits_type::eq_int_type(ch, traits_type::eof())) {
            *pptr() = traits_type::to_char_type(ch);
            pbump(1);
        }
        return traits_type::not_eof(ch);
    }

    std::streamsize xsputn(const char* bytes, std::streamsize size) override {
        std::streamsize written = 0;
        while (!failed_ && written < size) {
            if (pptr() == epptr() && sync() < 0) {
                break;
            }
            const auto count = std::min<std::streamsize>(epptr() - pptr(), size - written);
            std::memcpy(pptr(), bytes + written, count);
            pbump(static_cast<int>(count));
            written += count;
        }
        return written;
    }

    int fd_;
    bool failed_ = false;
    std::array<char, 8192> buffer_;
    std::ostream wire_;
};

// This internal value stays private until the later supervisor accepts both
// role exits and the terminal report. There is no output stream for slots here.
using StagedQ54Result = std::vector<double>;

struct Q54DecodeDiagnostic {
    double actual_scale;
    int32_t log_error;
    uint8_t level;
};
using Q54DecodeDiagnostics = std::array<Q54DecodeDiagnostic, pllm::openfhe::ReplyTranscript::count>;

struct Q54ReplyFrame {
    uint32_t towers;
    uint32_t output;
    bool divide_by_four;
};

Q54ReplyFrame q54_reply_frame(uint32_t index, bool delayed_attention) {
    using pllm::openfhe::ReplyTranscript;
    if (!delayed_attention) {
        require(index < ReplyTranscript::count, "wrong generated Q54 reply index");
        const bool mlp = index % 2 == 1;
        return {mlp ? entry_towers : post_mlp_norm_towers, index, mlp};
    }
    require(index < ReplyTranscript::residual_count, "wrong generated Q54 delayed reply index");
    const auto phase = index / 3;
    const auto kind = index % 3;
    const auto output = kind == 0 ? ReplyTranscript::count + phase : 2 * phase + kind - 1;
    return {q54_delayed_reply_towers[kind], output, kind != 1};
}

template <typename Decode>
StagedQ54Result stage_generated_q54_reply(std::istream& reply, pllm::openfhe::ReplyTranscript transcript,
                                        const pllm::openfhe::ReplyTranscript::Inputs& inputs,
                                        const std::function<void()>& close_reply, const Decode& decode,
                                        bool delayed_attention = false) {
    require(transcript.records_per_phase() == (delayed_attention ? 3 : 2),
            "wrong generated Q54 staged reply transcript width");
    StagedQ54Result staged(transcript.frame_count() * refresh_slots);
    pllm::openfhe::receive_private_reply(reply, std::move(transcript), inputs, close_reply,
        [&](std::istream& frame, uint32_t index) {
            const auto slots = decode(frame, index);
            require(slots.size() == refresh_slots, "wrong generated Q54 reply slot count");
            require(std::all_of(slots.begin(), slots.end(), [](double slot) { return std::isfinite(slot); }),
                    "nonfinite generated Q54 reply slot");
            const auto output = q54_reply_frame(index, delayed_attention).output;
            std::copy(slots.begin(), slots.end(), staged.begin() + output * refresh_slots);
        });
    return staged;
}

// Both slot-scale proxies must stay finite and positive after normalization.
bool valid_q54_log_error(double error, int bits) {
    return error >= bits - 1074 && error <= bits + 1023 && std::trunc(error) == error;
}

// The private role boundary owns these descriptors before endpoint work.
[[maybe_unused]] StagedQ54Result generated_q54_client(
    std::istream& client_fixture, OwnedProbeFd& send_fd, OwnedProbeFd& receive_fd, bool fresh_tail = false,
    Q54DecodeDiagnostics* diagnostics = nullptr, bool balanced_mlp = false, bool rotation_parity = false,
    bool fourfold = false, bool early_value = false, Q54RoleProfile role = Q54RoleProfile::Standard,
    const Q54TrainedLaunch* launch = nullptr) {
    const auto admission_binding =
        q54_admission_binding(fresh_tail, diagnostics != nullptr, balanced_mlp, rotation_parity, fourfold, early_value,
                              role, launch);
    const bool delayed_attention = role != Q54RoleProfile::Standard;
    auto fixture = launch ? read_trained_q54_client_fixture(client_fixture, *launch)
                          : read_generated_q54_client_fixture(client_fixture, fresh_tail);
    require(client_fixture.eof() && !client_fixture.bad(), "generated Q54 client fixture did not reach EOF");
    const auto basis = q54_role_basis(role);
    const auto context = prepare_identity_context("generated Q54 client", false, basis);
    if (q54_refined_k4_role(role)) {
        check_generated_q54_k4_context(context, basis);
        check_q54_modeled_attention_profile(context, 1, basis);
    } else if (role == Q54RoleProfile::DelayedK1) {
        check_q54_modeled_attention_profile(context);
    }
    pllm::openfhe::PipeInputBuffer reply_buffer(receive_fd.get());
    std::istream reply(&reply_buffer);
    const auto& epoch = generated_q54_epoch(fresh_tail, rotation_parity, fourfold, early_value, role);
    const auto admission = epoch.read_admission(reply, admission_binding);
    auto keys = context->KeyGen();
    require(keys.good(), "generated Q54 key generation failed");
    keys.publicKey.reset();
    const auto& tag = keys.secretKey->GetKeyTag();
    pllm::openfhe::RecordDigest session;
    pllm::openfhe::ReplyTranscript::Inputs inputs;
    {
        GeneratedQ54Output request(send_fd.get());
        session = epoch.bind_client(request.stream(), reply, admission, tag);
        write_refresh_keys(request.stream(), keys.secretKey, q54_key_indices(context, fresh_tail, basis), true);
        inputs = write_generated_q54_request(request.stream(), std::move(fixture), keys.secretKey, fourfold);
        request.finish();
        send_fd.close_checked("could not close generated Q54 request writer");
    }
    Q54DecodeDiagnostics decoded_diagnostics{};
    auto staged = stage_generated_q54_reply(reply,
        q54_reply_transcript(context, session, tag, fresh_tail, rotation_parity, fourfold, early_value, role, launch),
        inputs,
        [&] { receive_fd.close_checked("could not close generated Q54 reply descriptor"); },
        [&](std::istream& frame, uint32_t index) {
            const auto layout = q54_reply_frame(index, delayed_attention);
            const auto towers = layout.towers;
            const auto ciphertext = read_refresh_ciphertext(frame, context, tag, towers, refresh_slots, true);
            double actual_scale = 0;
            if (diagnostics || delayed_attention) {
                check_continuation_state(context, ciphertext, towers, true);
                actual_scale = ciphertext->GetScalingFactor();
            }
            if (delayed_attention) {
                require(ciphertext->GetLevel() == q54_delayed_reply_levels[index % 3],
                        "wrong generated Q54 delayed reply level");
            }
            Plaintext plaintext;
            require(context->Decrypt(keys.secretKey, ciphertext, &plaintext).isValid, "generated Q54 decryption failed");
            if (diagnostics && layout.output < decoded_diagnostics.size()) {
                const auto log_error = plaintext->GetLogError();
                require(valid_q54_log_error(log_error, q54_profile(basis).scale_modulus),
                        "invalid generated Q54 decode log error");
                decoded_diagnostics[layout.output] = {actual_scale, static_cast<int32_t>(log_error),
                                                      static_cast<uint8_t>(ciphertext->GetLevel())};
            }
            auto slots = plaintext->GetRealPackedValue();
            if (fourfold && layout.divide_by_four) {
                for (auto& slot : slots) {
                    slot = std::ldexp(slot, -2);
                }
            }
            return slots;
        }, delayed_attention);
    require_no_evaluation_keys();
    if (diagnostics) {
        *diagnostics = decoded_diagnostics;
    }
    return staged;
}

[[maybe_unused]] void generated_q54_evaluator(
    OwnedProbeFd& plan_fd, OwnedProbeFd& scratch, OwnedProbeFd& receive_fd, OwnedProbeFd& send_fd, bool fresh_tail,
    bool diagnostics = false, bool balanced_mlp = false, bool rotation_parity = false, bool fourfold = false,
    bool early_value = false, Q54RoleProfile role = Q54RoleProfile::Standard, int threads = 1,
    const Q54TrainedLaunch* launch = nullptr) {
    const auto admission_binding =
        q54_admission_binding(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, role, launch);
    const auto basis = q54_role_basis(role);
    const auto context = prepare_identity_context("generated Q54 evaluator", true, basis);
    pllm::openfhe::PipeInputBuffer plan_buffer(plan_fd.get());
    std::istream plan(&plan_buffer);
    GeneratedQ54Evaluator evaluator(plan, context, fresh_tail, balanced_mlp, rotation_parity, fourfold, early_value,
                                     role, launch);
    require(plan.eof() && !plan.bad(), "generated Q54 provider plan did not reach EOF");
    plan_fd.close_checked("could not close generated Q54 provider plan descriptor");
#ifdef PLLM_OPENFHE_Q54_K4_OPENMP
    // Context setup and the entire sealed parser run serially in both arms.
    if (role == Q54RoleProfile::RefinedK4Pre64) {
        require((threads == 1 || threads == 4) &&
                    set_continuation_threads("K4 evaluator", threads) == threads,
                "wrong K4 OpenMP team size");
        evaluator.evaluator_threads_ = threads;
    } else
#endif
    {
        require(threads == 1, "wrong generated Q54 thread budget");
    }
    select_generated_scratch(scratch.get(), "insufficient temporary disk space for generated Q54 custody",
                             "could not select pinned generated Q54 scratch directory", false);
    // Dedicated evaluator process: cwd now pins the same directory.
    scratch.close_checked("could not close generated Q54 scratch descriptor");
    const auto indices = q54_key_indices(context, fresh_tail, basis);
    pllm::openfhe::PipeInputBuffer request_buffer(receive_fd.get());
    std::istream request(&request_buffer);
    GeneratedQ54Output reply(send_fd.get());
    const auto& epoch = generated_q54_epoch(fresh_tail, rotation_parity, fourfold, early_value, role);
    const auto binding = epoch.bind_evaluator_session(admission_binding, request, reply.stream());
    {
        ContinuationKeys keys(request, context, indices, fresh_tail ? two_decode_phases : 0, binding.tag, {}, basis);
        evaluator.evaluate(keys, request, reply.stream(), binding,
            [&] { receive_fd.close_checked("could not close generated Q54 request descriptor"); });
    }
    require_no_evaluation_keys();
    reply.finish();
    send_fd.close_checked("could not close generated Q54 reply writer");
}

[[maybe_unused]] void write_generated_q54_slots(std::ostream& wire, const StagedQ54Result& staged,
                                                bool delayed_attention = false) {
    static_assert(std::numeric_limits<double>::is_iec559);
    using pllm::openfhe::ReplyTranscript;
    static_assert(ReplyTranscript::count * refresh_slots == 24576);
    const auto slots = (delayed_attention ? ReplyTranscript::residual_count : ReplyTranscript::count) * refresh_slots;
    require(staged.size() == slots &&
                std::all_of(staged.begin(), staged.end(), [](double slot) { return std::isfinite(slot); }),
            "invalid staged generated Q54 slots");
    for (const auto slot : staged) {
        write_f64(wire, slot);
    }
    require(static_cast<bool>(wire), "could not write generated Q54 slots");
}

[[maybe_unused]] void write_q54_decode_diagnostics(std::ostream& wire, const Q54DecodeDiagnostics& diagnostics) {
    static_assert(pllm::openfhe::ReplyTranscript::count * 16 == 96);
    for (std::size_t index = 0; index < diagnostics.size(); ++index) {
        const auto& entry = diagnostics[index];
        write_f64(wire, entry.actual_scale);
        const auto word = static_cast<uint32_t>(entry.log_error);
        for (unsigned byte = 0; byte < 4; ++byte) {
            wire.put(static_cast<char>(word >> (8 * byte)));
        }
        wire.put(1);  // Trailer version.
        wire.put(static_cast<char>(index / 2));
        wire.put(static_cast<char>(index % 2));
        wire.put(static_cast<char>(entry.level));
    }
    require(static_cast<bool>(wire), "could not write generated Q54 decode diagnostics");
}

[[maybe_unused]] void write_generated_q54_delayed_result(std::ostream& wire, const StagedQ54Result& staged,
                                                       const Q54DecodeDiagnostics& diagnostics,
                                                       RotationBasis basis = RotationBasis::Standard) {
    using pllm::openfhe::ReplyTranscript;
    static_assert(ReplyTranscript::residual_count * refresh_slots * sizeof(double) + ReplyTranscript::count * 16
                  == 295008);
    const auto bits = q54_profile(basis).scale_modulus;
    for (std::size_t index = 0; index < diagnostics.size(); ++index) {
        const auto& entry = diagnostics[index];
        require(entry.level == q54_delayed_reply_levels[1 + index % 2] &&
                    std::abs(entry.actual_scale / std::ldexp(1.0, bits) - 1) < 1e-4 &&
                    valid_q54_log_error(entry.log_error, bits),
                "invalid staged generated Q54 delayed diagnostic");
    }
    write_generated_q54_slots(wire, staged, true);
    write_q54_decode_diagnostics(wire, diagnostics);
}

#ifdef __APPLE__
template <std::size_t N>
void require_generated_q54_owned_fds(const std::array<int, N>& fds) {
    for (auto it = fds.begin(); it != fds.end(); ++it) {
        require(*it >= 3 && std::find(fds.begin(), it, *it) == it, "invalid generated Q54 owned descriptors");
    }
}

struct stat generated_q54_fd_stat(int fd, mode_t type, int access, bool blocking = false) {
    struct stat info{};
    const auto flags = fcntl(fd, F_GETFL);
    require(flags >= 0 && (flags & O_ACCMODE) == access && (!blocking || !(flags & O_NONBLOCK)) &&
                fstat(fd, &info) == 0 && (info.st_mode & S_IFMT) == type,
            "wrong generated Q54 descriptor type or access mode");
    return info;
}

// Darwin fstat() identifies the endpoint, not the pair. Use the pipe and
// peer handles to reject both dup aliases and crossed ends of one pipe.
template <std::size_t N>
void require_generated_q54_pipes(const std::array<int, N>& fds, const std::array<int, N>& access) {
    std::array<pipe_info, N> pipes{};
    for (std::size_t i = 0; i < N; ++i) {
        generated_q54_fd_stat(fds[i], S_IFIFO, access[i], true);
        struct pipe_fdinfo info{};
        require(proc_pidfdinfo(getpid(), fds[i], PROC_PIDFDPIPEINFO, &info, PROC_PIDFDPIPEINFO_SIZE) ==
                    static_cast<int>(PROC_PIDFDPIPEINFO_SIZE) &&
                    info.pipeinfo.pipe_handle != 0, "could not attribute generated Q54 pipe identity");
        const auto& pipe = info.pipeinfo;
        for (std::size_t j = 0; j < i; ++j) {
            require(pipe.pipe_handle != pipes[j].pipe_handle && pipe.pipe_handle != pipes[j].pipe_peerhandle &&
                        pipe.pipe_peerhandle != pipes[j].pipe_handle, "aliased generated Q54 pipes");
        }
        pipes[i] = pipe;
    }
}

[[maybe_unused]] void require_generated_q54_null(int fd) {
    // subprocess.DEVNULL uses one O_RDWR descriptor for every null stream.
    const auto info = generated_q54_fd_stat(fd, S_IFCHR, O_RDWR);
    struct stat device{};
    require(stat("/dev/null", &device) == 0 && S_ISCHR(device.st_mode) && info.st_rdev == device.st_rdev,
            "generated Q54 unused stream must be /dev/null");
}

[[maybe_unused]] void require_generated_q54_plan_fd(int fd, bool fresh_tail,
                                                    Q54RoleProfile role = Q54RoleProfile::Standard) {
    const auto info = generated_q54_fd_stat(fd, S_IFREG, O_RDONLY);
    require(info.st_size == static_cast<off_t>(q54_plan_bytes(fresh_tail, role)) && lseek(fd, 0, SEEK_CUR) == 0,
            "invalid generated Q54 provider plan length or offset");
}
#endif

enum class RmsArm : uint8_t {
    Eval = 0, Identity = 1, Rotate = 2, Double = 3, Forward = 4, Reverse = 5,
    GainBaseline = 6, GainPre = 7, GainPost = 8,
};

void append_rms_word(std::string& bytes, uint16_t word) {
    append_u16_le(bytes, word);
}

struct GeneratedRms {
    RmsStage stage;
    uint8_t phase;
    RmsArm arm;

    bool identity() const { return arm == RmsArm::Identity; }
    bool ordered() const { return arm == RmsArm::Forward || arm == RmsArm::Reverse; }
    bool matched() const { return arm == RmsArm::Rotate || arm == RmsArm::Double || ordered(); }
    bool gain_test() const { return arm == RmsArm::GainBaseline || arm == RmsArm::GainPre || arm == RmsArm::GainPost; }
    bool uses_keys() const { return arm == RmsArm::Eval || arm == RmsArm::Rotate || ordered() || gain_test(); }
    uint32_t entry_towers() const { return arm == RmsArm::Eval || gain_test() ? post_mlp_input_towers : towers(); }
    uint16_t normalizer() const { return arm == RmsArm::GainBaseline ? 1 : 16; }

    void validate() const {
        index();
        require(arm == RmsArm::Eval || identity() || ((matched() || gain_test()) && stage == RmsStage::Reduced),
                "invalid generated RMS arm for terminal record");
    }

    std::size_t index() const {
        switch (stage) {
            case RmsStage::Square: return 0;
            case RmsStage::Reduced: return 1;
            case RmsStage::PreMask: return 2;
            case RmsStage::Masked: return 3;
        }
        throw std::runtime_error("invalid generated RMS terminal record");
    }

    uint32_t towers() const { return std::array<uint32_t, 4>{19, 19, 11, 10}[index()]; }

    const char* identity_digest() const {
        constexpr const char* digests[2][4] = {
            {"6b1a229cee8bae048671f0efb0b3c02857b2153b7d484777e7f16aece901b125",
             "ee58f16777f615a2fa7ccd1af24446f5d1041b5b0fc89bb081878097eae6c53a",
             "2d4a14fc0944225d28c34b611115f017754537dbd449fcbf60bfee7bca6f05f7",
             "d3806192cb1db4266d4d1d187d2382c3f701d1621c166ed9873fac84b76693a6"},
            {"35a472402e1e5c22a9e9eac825a3c3676b282fec7c266335f2a73d75b797d236",
             "f0a3fa2fc49dfaafdacf6f70a0cd5388d2f46c21e4515bfd21bceaa19325c572",
             "3982b29160428d83155463865ac0fc884b9d22eed2156612545f4ab8692c51da",
             "6d0c3bb1293e7c194fb0150894fb300a6675f8ed0ea90fb9343e2bcccda53b5c"},
        };
        return digests[phase][index()];
    }

    const char* operand_digest() const {
        constexpr const char* digests[] = {
            "de8b9a126fab082a7e0c3526fb8e125e4b9ce15f91ac4d477b63cde48df6fed8",
            "7c4548278bc219f56cdc08fe46cb54361ba84e39356f3cda24520908a6cd7329",
        };
        return digests[phase];
    }

    const char* suffix_digest() const {
        return arm == RmsArm::Forward
            ? "c2d280f9da65cb240ff36f7a2415bdd771e730ecaf89b686128bf9bd766ec217"
            : "4e1b6039eec7874ac5316f2e5d21e710c20086c600854040dab5b356b8130b1d";
    }

    const char* residual_digest() const {
        constexpr const char* digests[] = {
            "9e3875b2767966f5d98ed508b6fd94a025d5022a9c1816205c3ceeca83d2fde7",
            "80b5d12228c3f16a9c068f30ab5451f730a533a8b86cef4b36f890eae775f0fc",
        };
        return digests[phase];
    }

    const char* prefix_digest() const {
        constexpr const char* digests[] = {
            "5e441e07c5ad688ee438d44277336751ab2b5e7bc9d347489a2113aa464b8da7",
            "5cbee70de3ede69ec74a43a8239a329a2d607a2c1849f30dd0ede8944c68abd6",
            "007fc565b29f1ff0a385b2176be3500ed854deb405365cc8bf560f5441ad3926",
        };
        return digests[static_cast<uint8_t>(arm) - static_cast<uint8_t>(RmsArm::GainBaseline)];
    }

    uint32_t frame() const {
        return 0x524d0000 | (static_cast<uint32_t>(arm) << 9) | (uint32_t{phase} << 8) |
               static_cast<uint8_t>(stage);
    }

    std::string binding() const {
        std::string result(rms_selector_bytes, '\0');
        result[0] = static_cast<char>(stage);
        result[1] = static_cast<char>(phase);
        result[2] = static_cast<char>(arm);
        result += rms_fixture_digest;
        result += rms_plan_digest;
        if (matched()) {
            result += operand_digest();
        }
        if (ordered()) {
            result += suffix_digest();
        }
        if (gain_test()) {
            result += residual_digest();
            result += prefix_digest();
            append_rms_word(result, static_cast<uint16_t>(frame()));
            append_rms_word(result, static_cast<uint16_t>(frame() >> 16));
            append_rms_word(result, normalizer());
        }
        return result;
    }
};

void rms_stage_client(const double* inputs, double* decoded, int send, int receive, const GeneratedRms& selected) {
    require(generated_digest(inputs, residual_phases * refresh_slots) == rms_fixture_digest,
            "input does not match the generated RMS fixture");
    const auto* operand = inputs + selected.phase * refresh_slots;
    if (selected.gain_test()) {
        require(generated_digest(operand, refresh_slots) == selected.residual_digest() &&
                    std::all_of(operand, operand + refresh_slots, [](double x) { return std::abs(x) <= 1.0 / 16; }),
                "input does not match the bounded generated RMS gain operand");
    }
    if (selected.identity() || selected.matched()) {
        operand = inputs + residual_phases * refresh_slots;
        require(generated_digest(operand, refresh_slots) ==
                    (selected.identity() ? selected.identity_digest() : selected.operand_digest()),
                selected.identity() ? "input does not match the selected generated RMS identity"
                                    : "input does not match the pinned generated RMS reduction operand");
    }
    const auto admission = rms_epoch.read_admission(receive, selected.binding());
    auto context = prepare_identity_context("generated RMS client", false);
    auto keys = context->KeyGen();
    require(keys.good(), "generated RMS key generation failed");
    keys.publicKey.reset();
    const auto& tag = keys.secretKey->GetKeyTag();
    std::ofstream request("/dev/fd/" + std::to_string(send), std::ios::binary);
    require(request.is_open() && close(send) == 0, "could not open generated RMS request");
    rms_epoch.bind_client(request, receive, admission, tag);
    std::ifstream reply("/dev/fd/" + std::to_string(receive), std::ios::binary);
    require(reply.is_open() && close(receive) == 0, "could not open generated RMS reply");
    if (selected.uses_keys()) {
        write_refresh_keys(request, keys.secretKey,
                           operator_indices(context, refresh_slots, false, 0, UnaryMode::PostMlp42), true);
    }
    const auto entry = selected.entry_towers();
    const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - entry;
    const auto encoded = context->MakeCKKSPackedPlaintext(
        std::vector<double>(operand, operand + refresh_slots), 1, level, nullptr, refresh_slots);
    const auto sent = pllm::openfhe::write_bound_ciphertext_frame(request, selected.frame(), tag,
        *ciphertext_basis(context, entry), [&](std::ostream& frame) {
            write_refresh_ciphertext(frame, context, context->Encrypt(keys.secretKey, encoded), entry, refresh_slots, true);
        });
    request.close();
    require(!request.fail(), "could not finish generated RMS request");
    Ciphertext<DCRTPoly> terminal;
    const auto returned = pllm::openfhe::read_bound_ciphertext_frame(reply, selected.frame(), tag,
        *ciphertext_basis(context, selected.towers()), [&](std::istream& frame) {
            terminal = read_refresh_ciphertext(frame, context, tag, selected.towers(), refresh_slots, true);
        });
    require(!selected.identity() || returned == sent, "generated RMS identity reply differs from its ciphertext");
    pllm::openfhe::require_end_of_key_stream(reply);
    check_continuation_state(context, terminal, selected.towers(), true);
    Plaintext plaintext;
    require(context->Decrypt(keys.secretKey, terminal, &plaintext).isValid, "generated RMS decryption failed");
    const auto actual = plaintext->GetRealPackedValue();
    require(actual.size() == refresh_slots, "wrong generated RMS decoded slot count");
    std::copy(actual.begin(), actual.end(), decoded);
    require_no_evaluation_keys();
}

PackedPlan admit_generated_rms(const std::string& bytes, const CryptoContext<DCRTPoly>& context,
                               const std::vector<uint32_t>& indices, const GeneratedRms& selected) {
    // Parse the exact snapshot that was hashed. Both full RMS programs, SiLU
    // and all diagonals pass the same admission as the composed control.
    std::istringstream plan(bytes, std::ios::binary);
    std::vector<PackedPlan> rms;
    PackedPlan silu;
    MlpDiagonals mlp;
    read_leveled_tail(plan, context, indices, residual_phases, UnaryMode::PostMlp42, rms, silu, mlp);
    pllm::openfhe::require_end_of_key_stream(plan);
    auto& chosen = rms[selected.phase];
    require(chosen.steps.at(static_cast<uint8_t>(selected.stage) - 1).towers == selected.towers(),
            "generated RMS terminal tower count differs from admission");
    return std::move(chosen);
}

PackedPlan matched_rms_reduction(const PackedPlan& admitted, const GeneratedRms& selected) {
    constexpr uint16_t square = static_cast<uint8_t>(RmsStage::Square);
    constexpr uint16_t reduced = static_cast<uint8_t>(RmsStage::Reduced);
    constexpr uint16_t additions = 7;
    const auto towers = selected.towers();
    if (selected.arm == RmsArm::Double) {
        PackedPlan plan{{}, std::vector<uint32_t>(additions + 1, 2)};
        for (uint16_t i = 0; i < additions; ++i) {
            plan.steps.push_back({PackedOp::Add, i, i, towers, {}});
        }
        plan.uses.back() = 0;
        return plan;
    }

    // Use the admitted record 6..21 suffix with record 5 replaced by input 0.
    PackedPlan plan{{}, std::vector<uint32_t>(reduced - square + 1)};
    uint16_t added = 0;
    for (uint16_t i = square; i < reduced; ++i) {
        auto step = admitted.steps.at(i);
        require(step.towers == towers && step.left >= square && step.left <= i &&
                    (step.op == PackedOp::Add || step.op == PackedOp::Rotate),
                "invalid generated RMS reduction suffix");
        step.left -= square;
        ++plan.uses[step.left];
        if (step.op == PackedOp::Add) {
            require(step.rhs >= square && step.rhs <= i, "invalid generated RMS add operand");
            step.rhs -= square;
            ++plan.uses[step.rhs];
            ++added;
        }
        plan.steps.push_back(std::move(step));
    }
    require(added == additions, "wrong generated RMS reduction add count");
    return plan;
}

std::string rms_arithmetic_digest(const PackedPlan& plan) {
    // Canonical unary PackedSchedule encoding for add/multiply/rotate.
    std::string encoded;
    append_rms_word(encoded, static_cast<uint16_t>(plan.steps.size()));
    for (const auto& step : plan.steps) {
        require(step.coefficients.empty(), "unexpected generated RMS coefficient payload");
        append_rms_word(encoded, static_cast<uint16_t>(step.op));
        append_rms_word(encoded, step.left);
        append_rms_word(encoded, step.rhs);
    }
    return generated_digest(encoded);
}

PackedPlan ordered_rms_reduction(const PackedPlan& suffix, const GeneratedRms& selected) {
    // Each block rotates the preceding sum through a whole chain, then adds
    // that arm back to the same sum. Verify topology before rebasing it.
    std::vector<std::pair<uint16_t, uint16_t>> blocks;
    uint16_t start = 0;
    for (uint16_t i = 0; i < suffix.steps.size(); ++i) {
        const auto& step = suffix.steps[i];
        if (step.op == PackedOp::Add) {
            require(i > start && step.left == start && step.rhs == i, "invalid generated RMS add block");
            blocks.emplace_back(start, i);
            start = i + 1;
        } else {
            require(step.op == PackedOp::Rotate && step.left == i, "invalid generated RMS rotation chain");
        }
    }
    require(blocks.size() == 7 && start == suffix.steps.size(), "incomplete generated RMS reduction blocks");
    if (selected.arm == RmsArm::Reverse) {
        std::reverse(blocks.begin(), blocks.end());
    }
    PackedPlan plan{{}, std::vector<uint32_t>(suffix.uses.size())};
    for (const auto& [begin, end] : blocks) {
        const auto root = static_cast<uint16_t>(plan.steps.size());
        for (auto i = begin; i <= end; ++i) {
            auto step = suffix.steps[i];
            step.left = i == end ? root : static_cast<uint16_t>(root + i - begin);
            ++plan.uses[step.left];
            if (i == end) {
                step.rhs = static_cast<uint16_t>(plan.steps.size());
                ++plan.uses[step.rhs];
            }
            plan.steps.push_back(std::move(step));
        }
    }

    require(rms_arithmetic_digest(plan) == selected.suffix_digest(), "generated RMS executable suffix digest mismatch");
    return plan;
}

PackedPlan gain_rms_prefix(const PackedPlan& admitted, const GeneratedRms& selected) {
    constexpr uint16_t square = static_cast<uint8_t>(RmsStage::Square);
    constexpr uint16_t reduced = static_cast<uint8_t>(RmsStage::Reduced);
    PackedPlan plan{{}, {0}};
    std::array<uint16_t, reduced + 1> mapped{};
    std::vector<uint32_t> towers{selected.entry_towers()};
    const auto append = [&](PackedStep step) {
        ++plan.uses[step.left];
        if (is_binary(step.op)) {
            ++plan.uses[step.rhs];
        }
        towers.push_back(step.towers);
        plan.steps.push_back(std::move(step));
        plan.uses.push_back(0);
        return static_cast<uint16_t>(plan.steps.size());
    };
    for (uint16_t record = 1; record <= reduced; ++record) {
        auto step = admitted.steps.at(record - 1);
        step.left = mapped.at(step.left);
        if (is_binary(step.op)) {
            step.rhs = mapped.at(step.rhs);
        }
        mapped[record] = append(std::move(step));
        if ((record == square && selected.arm == RmsArm::GainPre) ||
            (record == reduced && selected.arm == RmsArm::GainPost)) {
            for (int i = 0; i < 4; ++i) {
                const auto source = mapped[record];
                mapped[record] = append({PackedOp::Add, source, source, selected.towers(), {}});
            }
        }
    }
    require(rms_arithmetic_digest(plan) == selected.prefix_digest(), "generated RMS executable prefix digest mismatch");
    auto uses = plan.uses;
    auto live = towers.front();
    auto peak = live;
    const auto retire = [&](uint16_t id) {
        if (--uses[id] == 0) {
            live -= towers[id];
        }
    };
    for (const auto& step : plan.steps) {
        live += step.towers;
        peak = std::max(peak, live);
        retire(step.left);
        if (is_binary(step.op)) {
            retire(step.rhs);
        }
    }
    require(peak == 57 && live == selected.towers(), "generated RMS gain prefix liveness differs");
    return plan;
}

void check_ideal_slot_headroom(const CryptoContext<DCRTPoly>& context, uint32_t towers, uint32_t degree,
                               double slot_bound) {
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& basis = crypto->GetElementParams()->GetParams();
    double modulus_bits = 0;
    for (uint32_t i = 0; i < towers; ++i) {
        modulus_bits += basis.at(i)->GetModulus().GetMSB() - 1;
    }
    const auto scale = crypto->GetScalingFactorReal(basis.size() - towers);
    // Charge a full ring factor for the inverse embedding, plus one bit
    // for rounding. This checks ideal coefficients, not ciphertext noise.
    const auto bound = std::log2(slot_bound) + degree * std::log2(scale) +
                       std::log2(context->GetRingDimension()) + 1;
    require(std::isfinite(bound) && bound < modulus_bits - 1, "generated RMS gain ideal slot headroom exhausted");
}

void check_rms_gain_headroom(const CryptoContext<DCRTPoly>& context, const GeneratedRms& selected) {
    // |input| <= 1/16, existing gain 16, then a square at degree 2
    // before rescale. Each lane sums at most 128 unit squares.
    check_ideal_slot_headroom(context, selected.entry_towers(), 2, 1);
    check_ideal_slot_headroom(context, selected.towers(), 1, 128 * selected.normalizer());
}

void rms_stage_evaluator(int plan_fd, int scratch_fd, const GeneratedRms& selected) {
    auto bytes = read_generated_plan(plan_fd, rms_plan_bytes, rms_plan_digest,
                                     "plan does not match the generated RMS plan");
    auto context = prepare_identity_context("generated RMS evaluator", true);
    const auto indices = operator_indices(context, refresh_slots, false, 0, UnaryMode::PostMlp42);
    auto plan = admit_generated_rms(bytes, context, indices, selected);
    if (selected.matched()) {
        plan = matched_rms_reduction(plan, selected);
    }
    if (selected.ordered()) {
        plan = ordered_rms_reduction(plan, selected);
    }
    if (selected.gain_test()) {
        plan = gain_rms_prefix(plan, selected);
        check_rms_gain_headroom(context, selected);
    }
    std::string{}.swap(bytes);
    const auto tag = rms_epoch.bind_evaluator(selected.binding());
    pllm::openfhe::PipeInputBuffer request_buffer(STDIN_FILENO);
    std::istream request(&request_buffer);

    const auto read_input = [&](uint32_t towers) {
        Ciphertext<DCRTPoly> input;
        pllm::openfhe::read_bound_ciphertext_frame(request, selected.frame(), tag,
            *ciphertext_basis(context, towers), [&](std::istream& frame) {
                input = read_refresh_ciphertext(frame, context, tag, towers, refresh_slots, true);
            });
        pllm::openfhe::require_end_of_key_stream(request);
        check_continuation_state(context, input, towers, true);
        return input;
    };
    const auto evaluate = [&](ContinuationKeys* keys) {
        std::vector<Ciphertext<DCRTPoly>> inputs;
        inputs.push_back(read_input(selected.entry_towers()));
        require(inputs.front().use_count() == 1, "generated RMS input has a second evaluator owner");
        if (keys) {
            keys->enter(KeyStage::Mlp);
        }
        return evaluate_packed_plan(context, plan, std::move(inputs), true,
                                    selected.matched() || selected.gain_test() ? nullptr : &selected.stage);
    };
    Ciphertext<DCRTPoly> terminal;
    if (!selected.uses_keys()) {
        require(close(scratch_fd) == 0, "could not close generated RMS scratch descriptor");
        terminal = selected.identity() ? read_input(selected.towers()) : evaluate(nullptr);
    } else {
        select_generated_scratch(scratch_fd, "insufficient temporary disk space for generated RMS evaluation keys",
                                 "could not select pinned generated RMS scratch directory");
        ContinuationKeys keys(request, context, indices, 1, tag);
        // Ingest the ciphertext before importing evaluator keys, as in the
        // original RMS path, to keep key/ciphertext overlap within the quote.
        terminal = evaluate(&keys);
        keys.finish();
    }
    plan = {};
    require_no_evaluation_keys();
    pllm::openfhe::write_bound_ciphertext_frame(std::cout, selected.frame(), tag,
        *ciphertext_basis(context, selected.towers()), [&](std::ostream& frame) {
            write_refresh_ciphertext(frame, context, terminal, selected.towers(), refresh_slots, true);
        });
    require(static_cast<bool>(std::cout.flush()), "could not finish generated RMS reply");
}

void refresh_evaluator(bool reduced, int32_t projection_rotation, int plan_fd,
                       bool resident_kv, std::size_t phases, const PackedBlock& block, UnaryMode unary,
                       const ComposedGain* gain = nullptr, int scratch_fd = -1) {
    using Clock = std::chrono::steady_clock;
    const auto setup_start = Clock::now();
    require_refresh_memory_limit(true, reduced);
    auto generated_bytes = gain ? read_generated_plan(plan_fd, gain->plan_bytes, gain->plan_digest,
        "plan does not match the generated composed gain arm") : std::string{};
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const bool composed = composed_attention(unary);
    const bool post_mlp = unary == UnaryMode::PostMlp42;
    const bool leveled = block.continuation || post_mlp;
    const bool private_reply = gain && gain->private_reply;
    const auto context = prepare_refresh_context(true, reduced, unary != UnaryMode::Dense && !composed && !post_mlp,
                                                  composed, block.continuation, post_mlp);
    if (leveled) {
        check_continuation_scales(context, post_mlp ? 42 : 43);
    }
    const auto indices = operator_indices(context, slots, reduced, projection_rotation, unary);
    const bool packed_inputs = plan_fd >= 0;
    std::vector<PackedPlan> plans;
    std::vector<PackedPlan> normalization_plans;
    std::vector<DenseProjectionPlan> unary_projections;
    std::vector<double> block_diagonals;
    std::vector<PackedPlan> post_normalization;
    PackedPlan silu;
    MlpDiagonals mlp;
    std::optional<pllm::openfhe::KeyCallCursor> key_calls;
    std::array<char, 32> challenge{};
    std::string epoch;
    std::unique_ptr<pllm::openfhe::ReplySpool> reply_spool;
    if (gain) {
        {
            std::istringstream plan(generated_bytes, std::ios::binary);
            read_leveled_tail(plan, context, indices, phases, unary, post_normalization, silu, mlp,
                              gain->rms_records, false, private_reply);
            pllm::openfhe::require_end_of_key_stream(plan);
        }
        std::string{}.swap(generated_bytes);
        // The pinned operands are bounded by 1/16, and the original plan
        // multiplies by 16 before squaring. Bound the pinned reduction
        // by 128 unit squares times the extra gain, then the masked affine.
        const auto reduction_gain = gain->reduction_gain;
        const auto reduced_bound = 128.0 * reduction_gain;
        check_ideal_slot_headroom(context, post_mlp_input_towers, 2, 1);
        check_ideal_slot_headroom(context, post_mlp_input_towers - 1, 1, reduced_bound);
        check_ideal_slot_headroom(context, post_mlp_input_towers - 1, 2,
                                  reduced_bound * (2.0 / (19 * reduction_gain)));
        report_continuation_peak("evaluator plan staged");
        select_generated_scratch(scratch_fd, "insufficient temporary disk space for composed gain evaluation keys",
                                 "could not select pinned composed gain scratch directory");
        const auto binding = gain->epoch().bind_evaluator_session(gain->binding(), STDIN_FILENO, std::cout);
        epoch = binding.tag;
        if (private_reply) {
            reply_spool = std::make_unique<pllm::openfhe::ReplySpool>(
                private_reply_transcript(context, digest_hex(binding.session), epoch));
        }
    } else if (packed_inputs) {
        std::ifstream plan("/dev/fd/" + std::to_string(plan_fd), std::ios::binary);
        require(plan.is_open() && close(plan_fd) == 0, "could not open packed plan");
        plans.reserve(phases);
        for (uint32_t phase = 0; !post_mlp && phase < phases; ++phase) {
            // Reserve the residual, held replies and (if resident) raw K/V and anchor.
            const auto retained_ciphertexts = unary != UnaryMode::None ? 2 * phase : 1 + phase + (resident_kv ? 3 : 0);
            plans.push_back(read_packed_plan(plan, context, indices, slots, block.heads ? 2 : retained_ciphertexts,
                                              block, composed ? UnaryMode::None : unary));
        }
        if (block.heads) {
            block_diagonals = read_block_diagonals(plan, block.heads * PackedBlock::width, context, indices);
        }
        if (composed) {
            for (uint32_t phase = 0; phase < phases; ++phase) {
                normalization_plans.push_back(read_packed_plan(plan, context, indices, slots, 0, {}, unary));
            }
        }
        if (unary == UnaryMode::Dense || composed) {
            for (uint32_t phase = 0; phase < phases; ++phase) {
                unary_projections.push_back(read_unary_dense(plan, phase == 0 ? unary_dense_stride : 1));
            }
        }
        if (leveled) {
            read_leveled_tail(plan, context, indices, phases, unary, post_normalization, silu, mlp);
        }
        pllm::openfhe::require_end_of_key_stream(plan);
        if (leveled) {
            report_continuation_peak("evaluator plan staged");
        }
        if (post_mlp) {
            key_calls = post_mlp_key_calls(context, post_normalization, silu, mlp);
            std::ifstream random("/dev/urandom", std::ios::binary);
            require(static_cast<bool>(random.read(challenge.data(), challenge.size())), "request challenge unavailable");
        }
        std::cout.put(packed_admission(phases, resident_kv, block, unary));
        if (post_mlp) {
            std::cout.write(challenge.data(), challenge.size());
        }
        require(static_cast<bool>(std::cout.flush()),
                "could not admit the packed plan");
    }
    if (unary != UnaryMode::Dense && !composed && !post_mlp) {
        context->EvalBootstrapPrecompute(slots);
    }
    std::ifstream legacy_request;
    if (!gain) {
        legacy_request.open("/dev/stdin", std::ios::binary);
        require(legacy_request.is_open(), "could not open refresh request pipe");
    }
    // Generated ingress must not read ahead past a mismatched first key header.
    pllm::openfhe::PipeInputBuffer request_buffer(STDIN_FILENO);
    std::istream generated_request(&request_buffer);
    std::istream& request = gain ? generated_request : legacy_request;
    std::unique_ptr<ContinuationKeys> stage_keys;
    if (leveled) {
        if (key_calls) {
            // The launcher's inherited, single-writer pipe authenticates the client.
            // The challenge distinguishes this live admission from an old transcript.
            decltype(challenge) received{};
            epoch.resize(32);
            require(static_cast<bool>(request.read(received.data(), received.size())) && received == challenge &&
                    static_cast<bool>(request.read(epoch.data(), epoch.size())),
                    "invalid local request binding");
        }
        stage_keys = std::make_unique<ContinuationKeys>(request, context, indices, gain ? phases : 0, epoch,
                                                       std::move(key_calls));
    } else {
        auto keys = read_refresh_keys(request, context, indices, refresh_pipe_tag);
        Context::InsertEvalAutomorphismKey(std::move(keys.rotations), refresh_pipe_tag);
        Context::InsertEvalMultKey({std::move(keys.mult)}, refresh_pipe_tag);
    }
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto entry_scale = crypto->GetScalingFactorReal(crypto->GetElementParams()->GetParams().size() - entry_towers);
    const auto setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    const bool projected = projection_rotation != 0;
    std::vector<double> evaluation_seconds(phases);
    const auto outputs_per_phase = packed_output_count(block, unary);
    std::vector<Ciphertext<DCRTPoly>> results(private_reply ? 0 : phases * outputs_per_phase);
    std::vector<ResidentKV> block_cache(block.groups);
    Ciphertext<DCRTPoly> cached_key, cached_value, negative_anchor;
    const auto read_packed_input = [&](uint32_t towers = packed_input_towers) {
        const auto& tag = stage_keys ? stage_keys->tag() : refresh_pipe_tag;
        auto input = read_refresh_ciphertext(request, context, tag, towers, slots, leveled);
        require(input->GetScalingFactor() == crypto->GetScalingFactorReal(input->GetLevel()),
                "packed input differs from its nominal scale");
        return input;
    };
    for (std::size_t phase = 0; phase < phases; ++phase) {
        if (post_mlp) {
            const auto started = Clock::now();
            const auto call_phase = static_cast<uint16_t>(phase);
            const auto offset = phase * outputs_per_phase;
            const auto basis = ciphertext_basis(context, post_mlp_input_towers);
            const auto read_residual = [&](Ciphertext<DCRTPoly>& value) {
                return pllm::openfhe::read_bound_ciphertext_frame(request, phase, stage_keys->tag(), *basis,
                    [&](std::istream& frame) {
                        value = read_refresh_ciphertext(frame, context, stage_keys->tag(),
                                                        post_mlp_input_towers, slots, true);
                    });
            };
            Ciphertext<DCRTPoly> residual;
            const auto rms_digest = read_residual(residual);
            std::vector<Ciphertext<DCRTPoly>> norm_inputs;
            norm_inputs.push_back(std::move(residual));
            require(norm_inputs.front().use_count() == 1, "post-MLP RMS input has a second evaluator owner");
            auto* physical_keys = gain ? nullptr : stage_keys.get();
            if (gain) {
                stage_keys->enter(KeyStage::Mlp);
            }
            auto norm = evaluate_packed_plan(context, post_normalization[phase], std::move(norm_inputs), true,
                                             nullptr, nullptr, nullptr, {physical_keys, call_phase, Norm});
            auto delta = evaluate_mlp_delta(context, norm, silu, mlp, gain ? gain->rows(phase) : PackedBlock::max_rows,
                                            physical_keys, call_phase);
            Ciphertext<DCRTPoly> skip;
            require(read_residual(skip) == rms_digest, "post-MLP replay ciphertext differs from its phase RMS input");
            auto terminal = canonical_continuation(context, context->EvalAdd(delta, skip), entry_towers);
            check_continuation_state(context, norm, post_mlp_norm_towers, true);
            check_continuation_state(context, terminal, entry_towers, true);
            post_normalization[phase] = {};
            if (physical_keys) {
                std::cerr << "CKKS continuation: phase=" << phase << " cumulative_key_calls="
                          << physical_keys->consumed() << '\n';
            }
            report_continuation_peak("post-MLP terminal tiles ready");
            if (reply_spool) {
                delta.reset();
                skip.reset();
                retire_q54_reply_pair(*reply_spool, context, epoch, phase, rms_digest,
                                      {std::move(norm), std::move(terminal)});
                std::cerr << "CKKS private reply: phase=" << phase << " prefix=" << mixed_schedule[phase].first
                          << " active_rows=" << gain->rows(phase) << " spool_bytes=" << reply_spool->written_bytes()
                          << " retired_towers=" << post_mlp_norm_towers + entry_towers << '\n';
                report_continuation_peak("post-MLP terminal pair retired");
            } else {
                results[offset] = std::move(norm);
                results[offset + 1] = std::move(terminal);
            }
            evaluation_seconds[phase] = std::chrono::duration<double>(Clock::now() - started).count();
            continue;
        }
        if (unary != UnaryMode::None && !composed) {
            const auto started = Clock::now();
            const auto output = evaluate_packed_plan(context, plans[phase], {read_packed_input(unary_towers(unary))});
            if (unary == UnaryMode::Dense) {
                auto tiles = evaluate_unary_dense(context, output, unary_projections[phase]);
                std::move(tiles.begin(), tiles.end(), results.begin() + phase * outputs_per_phase);
            } else {
                auto refreshed = refresh_ciphertext(context, output, true);
                results[phase * outputs_per_phase + 1] = square_rescaled(context, refreshed);
                results[phase * outputs_per_phase] = std::move(refreshed);
            }
            evaluation_seconds[phase] = std::chrono::duration<double>(Clock::now() - started).count();
            continue;
        }
        if (block.heads) {
            const auto started = Clock::now();
            std::vector<Ciphertext<DCRTPoly>> qkv;
            if (composed) {
                if (stage_keys) {
                    stage_keys->enter(KeyStage::Norm);
                }
                auto normalized = evaluate_packed_plan(context, normalization_plans[phase],
                                                        {read_packed_input(unary_towers(unary))}, block.continuation);
                if (stage_keys) {
                    stage_keys->enter(KeyStage::Qkv);
                }
                qkv = evaluate_unary_dense(context, normalized, unary_projections[phase]);
                if (block.continuation) {
                    for (const auto& operand : qkv) {
                        check_continuation_state(context, operand, 43, true);
                    }
                    unary_projections[phase] = {};
                    normalization_plans[phase] = {};
                    report_continuation_peak("evaluator QKV ready");
                    stage_keys->enter(KeyStage::Repack);
                }
                std::cerr << "composed attention: phase=" << phase << " rms_norm_qkv_seconds="
                          << std::chrono::duration<double>(Clock::now() - started).count() << '\n';
            }
            evaluate_packed_block(context, block, plans[phase], block_diagonals, block_cache, phase,
                                  phase + 1 == phases, read_packed_input, results.data() + phase * outputs_per_phase,
                                  std::move(qkv), stage_keys.get());
            if (block.continuation) {
                plans[phase] = {};
                report_continuation_peak("evaluator post-attention residual ready");
                stage_keys->enter(KeyStage::Mlp);
                results[phase] = evaluate_mlp(context, std::move(results[phase]), post_normalization[phase], silu,
                                              mlp, phase == 0 ? PackedBlock::max_rows : 1);
                post_normalization[phase] = {};
                report_continuation_peak("evaluator terminal tile ready");
            }
            evaluation_seconds[phase] = std::chrono::duration<double>(Clock::now() - started).count();
            std::cerr << "refresh attention block: phase=" << phase << " seconds=" << evaluation_seconds[phase] << '\n';
            continue;
        }
        Ciphertext<DCRTPoly> projection;
        std::vector<Ciphertext<DCRTPoly>> inputs;
        if (packed_inputs) {
            for (uint32_t operand = 0; operand < packed_input_count; ++operand) {
                inputs.push_back(read_packed_input());
            }
        } else {
            const auto input_towers = projected ? entry_towers + 1 : entry_towers;
            projection = read_refresh_ciphertext(request, context, refresh_pipe_tag, input_towers, slots);
        }
        const auto residual = read_refresh_ciphertext(request, context, refresh_pipe_tag, entry_towers, slots);
        auto anchor = resident_kv && phase == 0 ? read_packed_input() : nullptr;
        const auto diagonals = projected ? read_projection_diagonals(request, slots) : ProjectionDiagonals{};
        const auto started = Clock::now();
        if (projected) {
            const auto input_scale = crypto->GetScalingFactorReal(projection->GetLevel());
            require(projection->GetScalingFactor() == input_scale, "projection input differs from its nominal scale");
            projection = packed_projection(context, projection, projection_rotation, diagonals);
        } else if (packed_inputs) {
            if (resident_kv) {
                auto& key = inputs[1];
                auto& value = inputs[2];
                if (phase == 0) {
                    negative_anchor = context->EvalNegate(anchor);
                    anchor.reset();
                } else {
                    key = context->EvalAdd(cached_key, key);
                    value = context->EvalAdd(cached_value, value);
                }
                if (phase + 1 < phases) {
                    // Store uncentered rows. Center a temporary key view for attention.
                    cached_key = key;
                    cached_value = value;
                } else {
                    cached_key.reset();
                    cached_value.reset();
                }
                key = context->EvalAdd(key, negative_anchor);
                if (phase + 1 == phases) {
                    negative_anchor.reset();
                }
            }
            projection = evaluate_packed_plan(context, plans[phase], std::move(inputs));
        }
        require(projection->GetScalingFactor() == entry_scale && residual->GetScalingFactor() == entry_scale,
                "refresh inputs differ from the nominal entry scale");
        results[phase] = refresh_then_square(context, context->EvalAdd(projection, residual), !reduced);
        evaluation_seconds[phase] = std::chrono::duration<double>(Clock::now() - started).count();
    }
    const auto retire_stage_keys = [&] {
        stage_keys->finish();
        report_continuation_peak("evaluator keys retired");
    };
    if (reply_spool) {
        reply_spool->finish(request, std::cout, retire_stage_keys);
        report_continuation_peak("post-MLP private reply committed");
    } else {
        pllm::openfhe::require_end_of_key_stream(request);
        if (stage_keys) {
            retire_stage_keys();
        } else {
            Context::ClearEvalAutomorphismKeys(refresh_pipe_tag);
            Context::ClearEvalMultKeys(refresh_pipe_tag);
        }
    }
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto towers = packed_output_towers(reduced, block, unary, i);
        write_refresh_ciphertext(std::cout, context, results[i], towers, slots, leveled);
    }
    require(static_cast<bool>(std::cout.flush()), "could not finish refresh reply");
    if (post_mlp) {
        std::cerr << "post-MLP evaluator: setup_seconds=" << setup_seconds
                  << " endpoint_phase_seconds=" << evaluation_seconds[0]
                  << " extrema_phase_seconds=" << evaluation_seconds[1];
        if (private_reply) {
            std::cerr << " third_phase_seconds=" << evaluation_seconds[2];
        }
        std::cerr << '\n';
    } else if (projected || packed_inputs) {
        std::cerr << "refresh evaluator: setup_seconds=" << setup_seconds
                  << " prefill_seconds=" << evaluation_seconds[0]
                  << " decode_seconds=" << evaluation_seconds[1];
        if (phases == two_decode_phases) {
            std::cerr << " decode_2_seconds=" << evaluation_seconds[2];
        }
        std::cerr << '\n';
    }
    if (packed_inputs) {
        // The wire writes one f64 scale and two fixed-width RNS polynomials.
        const auto ring = crypto->GetElementParams()->GetRingDimension();
        const auto frame_bytes = [ring](uint32_t towers) { return 8 + 2ULL * ring * towers * 8; };
        const auto request_bytes = post_mlp ? 2 * frame_bytes(post_mlp_input_towers)
            : composed ? frame_bytes(unary_towers(unary)) + block.tiles() * frame_bytes(block.residual_towers())
            : block.heads
            ? (block.groups + block.heads) * frame_bytes(block.score_towers())
                + block.groups * frame_bytes(block.value_towers())
                + (block.head_inputs() - 1) * block.heads * frame_bytes(PackedBlock::shift_towers)
                + block.tiles() * frame_bytes(entry_towers)
            : (unary != UnaryMode::None ? frame_bytes(unary_towers(unary))
                                       : packed_input_count * frame_bytes(packed_input_towers) + frame_bytes(entry_towers));
        const auto anchors = block.heads ? block.anchors() : static_cast<uint32_t>(resident_kv);
        const auto anchor_bytes = anchors * frame_bytes(block.score_towers());
        uint64_t download = 0;
        for (std::size_t i = 0; i < outputs_per_phase; ++i) {
            download += frame_bytes(packed_output_towers(reduced, block, unary, i));
        }
        std::cerr << "refresh operator ciphertext bytes: prefill_upload=" << request_bytes + anchor_bytes
                  << " decode_upload_per_step=" << request_bytes << " decode_steps=" << phases - 1
                  << " download_per_phase=" << download << '\n';
    }
}

// This evaluator receives ciphertexts and a public context, with no decryption key.
Ciphertext<DCRTPoly> add_residual(const CryptoContext<DCRTPoly>& context,
                                 const Ciphertext<DCRTPoly>& projection,
                                 const Ciphertext<DCRTPoly>& residual) {
    constexpr double target_scale = 0x1p40;
    auto depleted = context->Rescale(context->EvalMult(projection, 1.0));
    const auto drift = std::abs(depleted->GetScalingFactor() / target_scale - 1);
    require(depleted->GetLevel() == 1 && depleted->GetNoiseScaleDeg() == 1 && drift <= 0.0001,
            "projection differs from the level-zero residual profile");
    depleted->SetScalingFactor(target_scale);
    auto aligned = context->LevelReduce(residual, nullptr, 1);
    require(aligned->GetLevel() == depleted->GetLevel() && aligned->GetNoiseScaleDeg() == 1 &&
                aligned->GetScalingFactor() == depleted->GetScalingFactor(),
            "residual modulus switch changed the scale or missed the target level");
    return context->EvalAdd(depleted, aligned);
}

void check_residual(const double* inputs, double* decoded) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(8192);
    params.SetBatchSize(residual_slots);
    params.SetMultiplicativeDepth(1);
    params.SetFirstModSize(50);
    params.SetScalingModSize(40);
    params.SetScalingTechnique(FIXEDMANUAL);
    params.SetKeySwitchTechnique(BV);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetSecretKeyDist(UNIFORM_TERNARY);
    auto context = GenCryptoContext(params);
    require(context->GetRingDimension() == 8192 &&
                context->GetCryptoParameters()->GetElementParams()->GetParams().size() == 2,
            "unexpected residual basis shape");
    context->Enable(PKE);
    context->Enable(LEVELEDSHE);
    const auto keys = context->KeyGen();
    const auto encrypt = [&](const double* slots) {
        const std::vector<double> values(slots, slots + residual_slots);
        return context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(values));
    };
    for (std::size_t phase = 0; phase < residual_phases; ++phase) {
        const auto* projection = inputs + phase * 2 * residual_slots;
        const auto* residual = projection + residual_slots;
        const auto ciphertext = add_residual(context, encrypt(projection), encrypt(residual));
        require(ciphertext->GetElements().size() == 2 &&
                    ciphertext->GetElements().front().GetNumOfElements() == 1 &&
                    ciphertext->GetLevel() == 1 && ciphertext->GetNoiseScaleDeg() == 1 &&
                    ciphertext->GetScalingFactor() == 0x1p40,
                "residual ciphertext has an unexpected size, scale or level");
        Plaintext output;
        require(context->Decrypt(keys.secretKey, ciphertext, &output).isValid, "terminal decryption failed");
        const auto& actual = output->GetRealPackedValue();
        require(actual.size() == residual_slots, "wrong residual slot layout");
        std::copy(actual.begin(), actual.end(), decoded + phase * residual_slots);
    }
}

}  // namespace

#ifndef PLLM_OPENFHE_Q54_PARSER_TEST
#ifdef __APPLE__
namespace {

struct GeneratedQ54RoleOptions {
    bool fresh_tail;
    bool diagnostics;
    bool balanced_mlp;
    bool rotation_parity;
    bool fourfold;
    bool early_value;
    Q54RoleProfile profile;
};

Q54TrainedLaunch consume_q54_trained_launch(OwnedProbeFd& launch_fd) {
    pllm::openfhe::PipeInputBuffer buffer(launch_fd.get());
    std::istream wire(&buffer);
    auto launch = read_q54_trained_launch(wire);
    launch_fd.close_checked("could not close trained Q54 launch descriptor");
    return launch;
}

// Private standalone-bin ABI. After numeric validation, adopt every owned
// descriptor before any fallible work; stdio belongs to the process.
int run_generated_q54_client(int send, int receive, const GeneratedQ54RoleOptions& options,
                             int launch = -1) noexcept {
    try {
        const bool trained = options.profile == Q54RoleProfile::TrainedK4Pre64;
        require(trained == (launch >= 0), "wrong Q54 launch descriptor profile");
        if (trained) {
            require_generated_q54_owned_fds(std::array{send, receive, launch});
        } else {
            require_generated_q54_owned_fds(std::array{send, receive});
        }
        OwnedProbeFd send_fd(send), receive_fd(receive), launch_fd(launch);
        std::optional<Q54TrainedLaunch> checked_launch;
        if (trained) {
            require_generated_q54_pipes(std::array{send, receive, STDIN_FILENO, STDOUT_FILENO, launch},
                                       std::array{O_WRONLY, O_RDONLY, O_RDONLY, O_WRONLY, O_RDONLY});
        } else {
            require_generated_q54_pipes(std::array{send, receive, STDIN_FILENO, STDOUT_FILENO},
                                       std::array{O_WRONLY, O_RDONLY, O_RDONLY, O_WRONLY});
        }
        require_generated_q54_null(STDERR_FILENO);
        if (trained) {
            checked_launch = consume_q54_trained_launch(launch_fd);
        }
        pllm::openfhe::PipeInputBuffer fixture_buffer(STDIN_FILENO);
        std::istream fixture(&fixture_buffer);
        GeneratedQ54Output result(STDOUT_FILENO);
        Q54DecodeDiagnostics decode_diagnostics{};
        const auto staged = generated_q54_client(
            fixture, send_fd, receive_fd, options.fresh_tail, options.diagnostics ? &decode_diagnostics : nullptr,
            options.balanced_mlp, options.rotation_parity, options.fourfold, options.early_value,
            options.profile, checked_launch ? &*checked_launch : nullptr);
        if (options.profile != Q54RoleProfile::Standard) {
            write_generated_q54_delayed_result(result.stream(), staged, decode_diagnostics,
                                               q54_role_basis(options.profile));
        } else {
            write_generated_q54_slots(result.stream(), staged);
            if (options.diagnostics) {
                write_q54_decode_diagnostics(result.stream(), decode_diagnostics);
            }
        }
        result.finish();
        return 0;
    } catch (...) {
        return 1;
    }
}

int run_generated_q54_evaluator(int plan, int scratch, int receive, int send,
                                 const GeneratedQ54RoleOptions& options, int threads = 1, int launch = -1) noexcept {
    try {
        const bool trained = options.profile == Q54RoleProfile::TrainedK4Pre64;
        require(trained == (launch >= 0), "wrong Q54 launch descriptor profile");
        if (trained) {
            require_generated_q54_owned_fds(std::array{plan, scratch, receive, send, launch});
        } else {
            require_generated_q54_owned_fds(std::array{plan, scratch, receive, send});
        }
        OwnedProbeFd plan_fd(plan), scratch_fd(scratch), receive_fd(receive), send_fd(send), launch_fd(launch);
        require_generated_q54_plan_fd(plan, options.fresh_tail, options.profile);
        generated_q54_fd_stat(scratch, S_IFDIR, O_RDONLY);
        if (trained) {
            require_generated_q54_pipes(std::array{receive, send, launch}, std::array{O_RDONLY, O_WRONLY, O_RDONLY});
        } else {
            require_generated_q54_pipes(std::array{receive, send}, std::array{O_RDONLY, O_WRONLY});
        }
        for (const auto fd : {STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO}) {
            require_generated_q54_null(fd);
        }
        std::optional<Q54TrainedLaunch> checked_launch;
        if (trained) {
            checked_launch = consume_q54_trained_launch(launch_fd);
        }
        generated_q54_evaluator(plan_fd, scratch_fd, receive_fd, send_fd, options.fresh_tail, options.diagnostics,
                                options.balanced_mlp, options.rotation_parity, options.fourfold, options.early_value,
                                 options.profile, threads, checked_launch ? &*checked_launch : nullptr);
        return 0;
    } catch (...) {
        return 1;
    }
}

}  // namespace

extern "C" int pllm_openfhe_probe_generated_q54_client(int send, int receive, bool fresh_tail, bool diagnostics,
                                                       bool balanced_mlp, bool rotation_parity, bool fourfold,
                                                       bool early_value) noexcept {
    return run_generated_q54_client(send, receive,
        {fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, Q54RoleProfile::Standard});
}

extern "C" int pllm_openfhe_probe_generated_q54_evaluator(int plan, int scratch, int receive, int send,
                                                         bool fresh_tail, bool diagnostics, bool balanced_mlp,
                                                         bool rotation_parity, bool fourfold, bool early_value) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send,
        {fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, Q54RoleProfile::Standard});
}

#ifdef PLLM_OPENFHE_Q54_DELAYED_ATTENTION
namespace {

constexpr GeneratedQ54RoleOptions q54_delayed_attention_role{
    /*fresh_tail=*/false, /*diagnostics=*/true, /*balanced_mlp=*/false, /*rotation_parity=*/false,
    /*fourfold=*/true, /*early_value=*/false, Q54RoleProfile::DelayedK1};

}  // namespace

extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_client(int send, int receive) noexcept {
    return run_generated_q54_client(send, receive, q54_delayed_attention_role);
}

extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_evaluator(
    int plan, int scratch, int receive, int send) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send, q54_delayed_attention_role);
}
#else
// Reserved standalone ABI. Refuse before adopting descriptors or doing I/O.
extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_client(int, int) noexcept {
    return 1;
}

extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_evaluator(int, int, int, int) noexcept {
    return 1;
}
#endif

#ifdef PLLM_OPENFHE_Q54_K4_PRE64
namespace {

constexpr GeneratedQ54RoleOptions q54_k4_pre64_role{
    /*fresh_tail=*/false, /*diagnostics=*/true, /*balanced_mlp=*/false, /*rotation_parity=*/false,
    /*fourfold=*/true, /*early_value=*/false, Q54RoleProfile::RefinedK4Pre64};

constexpr GeneratedQ54RoleOptions q54_k4_compact48_role{
    /*fresh_tail=*/false, /*diagnostics=*/true, /*balanced_mlp=*/false, /*rotation_parity=*/false,
    /*fourfold=*/true, /*early_value=*/false, Q54RoleProfile::CompactK4Pre64};

#ifdef PLLM_OPENFHE_Q54_TRAINED_K4_PRE64
constexpr GeneratedQ54RoleOptions q54_trained_k4_pre64_role{
    /*fresh_tail=*/false, /*diagnostics=*/true, /*balanced_mlp=*/false, /*rotation_parity=*/false,
    /*fourfold=*/true, /*early_value=*/false, Q54RoleProfile::TrainedK4Pre64};
#endif

}  // namespace

extern "C" int pllm_openfhe_probe_generated_q54_k4_pre64_client(int send, int receive) noexcept {
    return run_generated_q54_client(send, receive, q54_k4_pre64_role);
}

extern "C" int pllm_openfhe_probe_generated_q54_k4_pre64_evaluator(
    int plan, int scratch, int receive, int send) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send, q54_k4_pre64_role);
}

extern "C" int pllm_openfhe_probe_generated_q54_k4_compact48_client(int send, int receive) noexcept {
    return run_generated_q54_client(send, receive, q54_k4_compact48_role);
}

extern "C" int pllm_openfhe_probe_generated_q54_k4_compact48_evaluator(
    int plan, int scratch, int receive, int send) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send, q54_k4_compact48_role);
}

#ifdef PLLM_OPENFHE_Q54_TRAINED_K4_PRE64
extern "C" int pllm_openfhe_probe_trained_q54_k4_pre64_client(int send, int receive, int launch) noexcept {
    return run_generated_q54_client(send, receive, q54_trained_k4_pre64_role, launch);
}

extern "C" int pllm_openfhe_probe_trained_q54_k4_pre64_evaluator(
    int plan, int scratch, int receive, int send, int launch) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send, q54_trained_k4_pre64_role, 1, launch);
}
#endif
#ifdef PLLM_OPENFHE_Q54_K4_OPENMP
extern "C" int pllm_openfhe_probe_generated_q54_k4_pre64_evaluator_omp4(
    int plan, int scratch, int receive, int send) noexcept {
    return run_generated_q54_evaluator(plan, scratch, receive, send, q54_k4_pre64_role, 4);
}
#endif
#else
// Reserved standalone ABI. Refuse before adopting descriptors or doing I/O.
extern "C" int pllm_openfhe_probe_generated_q54_k4_pre64_client(int, int) noexcept {
    return 1;
}

extern "C" int pllm_openfhe_probe_generated_q54_k4_pre64_evaluator(int, int, int, int) noexcept {
    return 1;
}

#endif
#endif

// Rust supplies eight input and eight output slots, in separate buffers.
extern "C" int pllm_openfhe_check_ingress(const double* slots, double* decoded, std::size_t count) noexcept {
    if (count != 8) {
        return 1;
    }
    try {
        check_ingress(slots, decoded);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

// Rust supplies one modulus/root pair per QP limb. Zero indicates failure.
extern "C" uint32_t pllm_openfhe_inspect_refresh_profile(uint64_t* limbs, std::size_t words, bool precision) noexcept {
    if (limbs == nullptr || words != 2 * refresh_profile(precision).qp_limbs) {
        return 0;
    }
    try {
        return copy_public_basis(refresh_context(refresh_profile(precision)), limbs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    } catch (...) {
        return 0;
    }
}

// Public parameter check only: do not enable encryption, key generation or FHE.
extern "C" uint32_t pllm_openfhe_inspect_continuation_profile(uint64_t* limbs, std::size_t words,
                                                            bool extra_tower) noexcept {
    const auto& profile = extra_tower ? continuation_extra_tower_profile : continuation_profile;
    const uint32_t towers = extra_tower ? 54 : 53;
    if (limbs == nullptr || words != 2 * profile.qp_limbs) {
        return 0;
    }
    try {
        const auto context = refresh_context(profile, composed_ring, refresh_slots, HEStd_128_classic, towers);
        check_continuation_scales(context, profile.scale_modulus);
        return copy_public_basis(context, limbs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int pllm_openfhe_inspect_refresh_plan(uint32_t* indices, std::size_t count, bool precision) noexcept {
    if (indices == nullptr || count != 18) {
        return 1;
    }
    try {
        inspect_refresh_plan(indices, count, precision);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_check_refresh_public_setup(bool precision) noexcept {
    try {
        check_refresh_public_setup(precision);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_stream_refresh_keys(std::size_t expected_automorphisms, bool discard,
                                               bool precision) noexcept {
    try {
        if (discard) {
            std::ofstream sink("/dev/null", std::ios::binary);
            require(sink.is_open(), "could not open the key measurement sink");
            stream_refresh_keys(sink, expected_automorphisms, precision);
            sink.close();
            require(!sink.fail(), "could not finish the key measurement sink");
        } else {
            stream_refresh_keys(std::cout, expected_automorphisms, precision);
            require(static_cast<bool>(std::cout.flush()), "could not finish the refresh key stream");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_check_refresh_key_import(std::size_t expected_automorphisms, bool precision) noexcept {
    try {
        // Use the binary file buffer for block reads from the inherited pipe.
        std::ifstream stream("/dev/stdin", std::ios::binary);
        require(stream.is_open(), "could not open the refresh key stream");
        check_refresh_key_import(stream, expected_automorphisms, precision);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" uint32_t pllm_openfhe_check_refresh_smoke(const double* slots, double* decoded, std::size_t count,
                                                    bool precision) noexcept {
    if (slots == nullptr || decoded == nullptr || count != refresh_smoke_slots) {
        return 0;
    }
    try {
        return check_refresh_smoke(slots, decoded, precision);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int pllm_openfhe_check_residual(
    const double* inputs, std::size_t input_words, double* output, std::size_t output_words) noexcept {
    if (inputs == nullptr || output == nullptr || input_words != 2 * residual_phases * residual_slots ||
        output_words != residual_phases * residual_slots) {
        return 1;
    }
    try {
        check_residual(inputs, output);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_refresh_client(
    const double* inputs, std::size_t input_words, double* output, std::size_t output_words,
    int send, int receive, bool reduced, int32_t projection_rotation, bool packed_inputs,
    bool resident_kv, std::size_t phases, uint32_t heads, uint32_t groups, bool evaluator_centered, uint8_t mode) noexcept {
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const auto unary = static_cast<UnaryMode>(mode);
    if (unary == UnaryMode::IdentityFloor42) {
        if (reduced || projection_rotation || packed_inputs || resident_kv || phases != residual_phases ||
            heads || groups || evaluator_centered || !inputs || !output ||
            input_words != identity_towers.size() * refresh_slots || output_words != input_words ||
            send <= 2 || receive <= 2 || send == receive) {
            return 1;
        }
        try {
            identity_client(inputs, output, send, receive);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        } catch (...) {
            return 1;
        }
    }
    const auto vectors = unary != UnaryMode::None ? 1 : (projection_rotation != 0 || packed_inputs ? 4 : 2);
    const PackedBlock block{heads, groups, evaluator_centered, unary == UnaryMode::Continuation};
    const bool composed = composed_attention(unary);
    const bool post_mlp = unary == UnaryMode::PostMlp42;
    if (!supported_unary(unary) || (post_mlp && phases != residual_phases) ||
        (block.continuation && (heads != 2 || groups != 1)) ||
        (composed && (!packed_inputs || !heads || !evaluator_centered)) ||
        (!composed && unary != UnaryMode::None &&
         (!packed_inputs || resident_kv || reduced || projection_rotation || heads))) {
        return 1;
    }
    if (heads ? (!block.valid() || !resident_kv || reduced || projection_rotation || phases != two_decode_phases)
              : (groups != 0 || evaluator_centered)) {
        return 1;
    }
    const auto expected = composed ? phases * (1 + block.tiles())
        : (heads ? block.inputs(phases) : vectors * phases + resident_kv);
    if (!valid_refresh_schedule(phases, packed_inputs, resident_kv) || inputs == nullptr || output == nullptr ||
        input_words != expected * slots ||
        output_words != phases * packed_output_count(block, unary) * slots ||
        send <= 2 || receive <= 2 || send == receive) {
        return 1;
    }
    try {
        if (post_mlp) {
            // Generated clear input only: refuse outside the fixed domain before context setup or keygen.
            constexpr auto stride = PackedBlock::feature_stride;
            constexpr auto rows = PackedBlock::max_rows;
            constexpr auto width = refresh_slots / stride;
            static_assert(std::numeric_limits<double>::is_iec559 && width == 128);
            const auto infinity = std::numeric_limits<double>::infinity();
            for (std::size_t phase = 0; phase < phases; ++phase) {
                for (uint32_t row = 0; row < stride; ++row) {
                    std::array<double, width> lower{}, upper{};
                    for (uint32_t feature = 0; feature < width; ++feature) {
                        const auto value = inputs[phase * slots + feature * stride + row];
                        require(std::isfinite(value) && (row < rows || value == 0),
                                "invalid generated post-MLP input");
                        if (row < rows) {
                            const double square = value * value;
                            lower[feature] = std::nextafter(square, -infinity);
                            upper[feature] = std::nextafter(square, infinity);
                        }
                    }
                    if (row >= rows) {
                        continue;
                    }
                    // Outward at each rounded step. Pairwise reduction
                    // avoids widening by 128 sequential additions.
                    for (uint32_t count = width; count > 1; count /= 2) {
                        for (uint32_t i = 0; i < count / 2; ++i) {
                            lower[i] = std::nextafter(lower[2 * i] + lower[2 * i + 1], -infinity);
                            upper[i] = std::nextafter(upper[2 * i] + upper[2 * i + 1], infinity);
                        }
                    }
                    const double low = std::nextafter(2 * lower[0] + 256 * 1e-6, -infinity);
                    const double high = std::nextafter(2 * upper[0] + 256 * 1e-6, infinity);
                    require(low >= 1.0 / 128 && high <= 5.0 / 32,
                            "generated post-MLP input energy outside or uncertain at the fixed domain");
                }
            }
        }
        if (block.continuation || post_mlp) {
            set_continuation_threads("client", 1);
        }
        refresh_client(inputs, output, send, receive, reduced, projection_rotation, packed_inputs, resident_kv, phases,
                       block, unary);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_refresh_evaluator(
    bool reduced, int32_t projection_rotation, int plan_fd, bool resident_kv, std::size_t phases,
    uint32_t heads, uint32_t groups, bool evaluator_centered, uint8_t mode, uint8_t evaluator_threads) noexcept {
    try {
        const auto unary = static_cast<UnaryMode>(mode);
        if (unary == UnaryMode::IdentityFloor42) {
            require(!reduced && !projection_rotation && plan_fd == -1 && !resident_kv &&
                        phases == residual_phases && !heads && !groups && !evaluator_centered && evaluator_threads == 1,
                    "invalid identity evaluator configuration");
            identity_evaluator();
            return 0;
        }
        const bool post_mlp = unary == UnaryMode::PostMlp42;
        const PackedBlock block{heads, groups, evaluator_centered, unary == UnaryMode::Continuation};
        require(heads ? (block.valid() && resident_kv && !reduced && !projection_rotation && phases == two_decode_phases)
                      : groups == 0 && !evaluator_centered, "invalid packed attention block");
        const bool composed = composed_attention(unary);
        require(supported_unary(unary) && (!post_mlp || phases == residual_phases) &&
                    (!block.continuation || (heads == 2 && groups == 1)) &&
                    (unary == UnaryMode::None ||
                     (composed ? (plan_fd >= 0 && heads && evaluator_centered)
                               : (plan_fd >= 0 && !resident_kv && !reduced && !projection_rotation && !heads))),
                "invalid unary packed plan");
        require(valid_refresh_schedule(phases, plan_fd >= 0, resident_kv), "invalid refresh phase schedule");
        if (post_mlp) {
            require(evaluator_threads == 1, "post-MLP control requires one evaluator thread");
        }
        if (block.continuation || post_mlp) {
            require(evaluator_threads == 1 || evaluator_threads == 4, "continuation evaluator threads must be 1 or 4");
            set_continuation_threads("evaluator", evaluator_threads);
        }
        std::cerr << "OpenFHE evaluator thread limit: " << OpenFHEParallelControls.GetNumThreads() << '\n';
        refresh_evaluator(reduced, projection_rotation, plan_fd, resident_kv, phases, block, unary);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_composed_gain_client(
    const double* inputs, std::size_t input_words, double* output, std::size_t output_words,
    int send, int receive, uint8_t arm) noexcept {
    try {
        const auto& gain = composed_gain(arm);
        require(inputs && output && input_words == gain.phases() * refresh_slots && output_words == 2 * input_words &&
                    send >= 3 && receive >= 3 && send != receive, "invalid generated composed gain client configuration");
        require(generated_digest(inputs, input_words) == gain.fixture_digest &&
                    std::all_of(inputs, inputs + input_words, [](double x) { return std::abs(x) <= 1.0 / 16; }),
                "input does not match the ordered generated composed gain fixture");
        set_continuation_threads("client", 1);
        refresh_client(inputs, output, send, receive, false, 0, true, false, gain.phases(), {},
                       UnaryMode::PostMlp42, &gain);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_composed_gain_evaluator(int plan_fd, int scratch_fd, uint8_t arm) noexcept {
    try {
        require(plan_fd >= 3 && scratch_fd >= 3 && plan_fd != scratch_fd,
                "invalid generated composed gain evaluator configuration");
        const auto& gain = composed_gain(arm);
        set_continuation_threads("evaluator", 1);
        refresh_evaluator(false, 0, plan_fd, false, gain.phases(), {}, UnaryMode::PostMlp42, &gain, scratch_fd);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_rms_stage_client(
    const double* inputs, std::size_t input_words, double* output, std::size_t output_words,
    int send, int receive, uint8_t phase, uint8_t record, uint8_t arm) noexcept {
    try {
        require(inputs && output && output_words == refresh_slots && send > 2 && receive > 2 && send != receive &&
                    phase < residual_phases,
                "invalid generated RMS client configuration");
        const GeneratedRms selected{static_cast<RmsStage>(record), phase, static_cast<RmsArm>(arm)};
        selected.validate();
        require(input_words == (residual_phases + (selected.identity() || selected.matched())) * refresh_slots,
                "invalid generated RMS client input count");
        rms_stage_client(inputs, output, send, receive, selected);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_rms_stage_evaluator(
    int plan_fd, int scratch_fd, uint8_t phase, uint8_t record, uint8_t arm) noexcept {
    try {
        require(plan_fd >= 3 && scratch_fd >= 3 && plan_fd != scratch_fd && phase < residual_phases,
                "invalid generated RMS evaluator configuration");
        const GeneratedRms selected{static_cast<RmsStage>(record), phase, static_cast<RmsArm>(arm)};
        selected.validate();
        rms_stage_evaluator(plan_fd, scratch_fd, selected);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}
#endif  // PLLM_OPENFHE_Q54_PARSER_TEST
