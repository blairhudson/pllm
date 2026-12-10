#include "eval_key_ingress.h"
#include "scheme/ckksrns/ckksrns-fhe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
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

CryptoContext<DCRTPoly> prepare_refresh_context(bool precision, bool reduced = false, bool bootstrap = true,
                                                bool composed = false) {
    auto context = composed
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

void write_refresh_keys(std::ostream& sink, const PrivateKey<DCRTPoly>& secret, const std::vector<uint32_t>& indices) {
    for (const auto index : indices) {
        pllm::openfhe::write_eval_key(sink, generate_automorphism_key(secret, index));
        require_no_evaluation_keys();
    }
    pllm::openfhe::write_eval_key(sink, secret->GetCryptoContext()->GetScheme()->EvalMultKeyGen(secret));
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

// The trusted local pipes have fixed request count, bases and shapes.
// Encode only scale and RNS coefficients: no deserialized context or length.
void write_refresh_ciphertext(std::ostream& wire, const CryptoContext<DCRTPoly>& context,
                              ConstCiphertext<DCRTPoly> ciphertext, uint32_t towers, uint32_t slots) {
    const auto scale = ciphertext->GetScalingFactor();
    require(ciphertext_towers(ciphertext) == towers && ciphertext->GetSlots() == slots &&
                ciphertext->GetNoiseScaleDeg() == 1 && scale >= 0x1p54 && scale <= 0x1p60,
            "unexpected refresh ciphertext state");
    write_f64(wire, scale);
    pllm::openfhe::write_polynomials(wire, ciphertext->GetElements(), ciphertext_basis(context, towers), 2);
}

Ciphertext<DCRTPoly> read_refresh_ciphertext(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                            const std::string& tag, uint32_t towers, uint32_t slots) {
    const auto scale = read_f64(wire, "short refresh ciphertext scale");
    require(scale >= 0x1p54 && scale <= 0x1p60, "refresh ciphertext scale outside the profile");
    auto ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(context, tag, CKKS_PACKED_ENCODING);
    ciphertext->SetElements(pllm::openfhe::read_polynomials(wire, ciphertext_basis(context, towers), 2));
    ciphertext->SetSlots(slots);
    ciphertext->SetLevel(context->GetCryptoParameters()->GetElementParams()->GetParams().size() - towers);
    ciphertext->SetNoiseScaleDeg(1);
    ciphertext->SetScalingFactor(scale);
    return ciphertext;
}

constexpr uint32_t entry_towers = 2;
constexpr uint32_t packed_input_towers = 16;
constexpr uint32_t packed_input_count = 3;
constexpr uint32_t unary_input_towers = 11;
constexpr uint32_t max_packed_operations = 128;
constexpr uint32_t max_live_packed_values = 24;
constexpr uint32_t unary_dense_live_towers = 184;
constexpr uint32_t composed_normalization_live_towers = 540;

enum class UnaryMode : uint8_t { None, Refresh, Dense, ComposedAttention };

uint32_t unary_towers(UnaryMode mode) {
    return mode == UnaryMode::ComposedAttention ? composed_towers : unary_input_towers + (mode == UnaryMode::Dense);
}

struct PackedBlock {
    uint32_t heads;
    uint32_t groups;
    bool evaluator_centered;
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

    uint32_t score_towers() const { return evaluator_centered ? wide_score_towers : packed_input_towers; }
    uint32_t value_towers() const { return evaluator_centered ? wide_value_towers : packed_input_towers; }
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
};

uint16_t read_u16(std::istream& wire) {
    const auto lo = wire.get();
    const auto hi = wire.get();
    require(lo != std::char_traits<char>::eof() && hi != std::char_traits<char>::eof(), "short packed plan");
    return static_cast<uint16_t>(lo | (hi << 8));
}

bool is_binary(PackedOp op) {
    return op == PackedOp::Add || op == PackedOp::Multiply;
}

PackedPlan read_packed_plan(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                            const std::vector<uint32_t>& indices, uint32_t slots, uint32_t retained_ciphertexts,
                            const PackedBlock& block, UnaryMode unary) {
    const auto count = read_u16(wire);
    const auto operation_cap = block.evaluator_centered ? 144 : max_packed_operations;
    require(count > 0 && count <= operation_cap, "packed plan operation limit exceeded");
    auto towers = unary == UnaryMode::None
        ? std::vector<uint32_t>{block.score_towers(), block.score_towers(), block.value_towers()}
        : std::vector<uint32_t>{unary_towers(unary)};
    if (block.heads && !block.evaluator_centered) {
        towers.push_back(PackedBlock::shift_towers);
    }
    const auto inputs = towers.size();
    PackedPlan plan{{}, std::vector<uint32_t>(inputs + count)};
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
            const auto index = context->FindAutomorphismIndex(rhs);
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
            require(value >= -2 && value <= 2, "packed coefficient outside the profile");
            step.coefficients.push_back(value);
        }
        towers.push_back(step.towers);
        plan.steps.push_back(std::move(step));
    }
    const auto output_towers = unary == UnaryMode::ComposedAttention ? PackedBlock::projected_towers + 1
        : (block.heads || unary == UnaryMode::Dense ? PackedBlock::context_towers : entry_towers);
    require(towers.back() == output_towers, block.heads ? "packed context differs from its scheduled tower count"
                                                       : "packed output did not reach the refresh entry");
    auto uses = plan.uses;
    require(std::all_of(uses.begin(), uses.end() - 1, [](uint32_t use) { return use > 0; }),
            "unused packed value");
    uint32_t live = inputs + retained_ciphertexts;
    auto live_towers = std::accumulate(towers.begin(), towers.begin() + inputs, 0U);
    const auto retire = [&](uint32_t operand) {
        if (--uses[operand] == 0) {
            live_towers -= towers[operand];
            --live;
        }
    };
    for (const auto& step : plan.steps) {
        require(++live <= max_live_packed_values, "packed plan live ciphertext limit exceeded");
        live_towers += step.towers;
        require(!block.evaluator_centered || live_towers <= PackedBlock::wide_live_towers,
                 "packed plan live RNS tower limit exceeded");
        require(unary != UnaryMode::Dense || live_towers <= unary_dense_live_towers,
                 "unary dense plan live RNS tower limit exceeded");
        require(unary != UnaryMode::ComposedAttention || live_towers <= composed_normalization_live_towers,
                 "composed normalization live RNS tower limit exceeded");
        retire(step.left);
        if (is_binary(step.op)) {
            retire(step.rhs);
        }
    }
    return plan;
}

Ciphertext<DCRTPoly> evaluate_packed_plan(const CryptoContext<DCRTPoly>& context, const PackedPlan& plan,
                                         std::vector<Ciphertext<DCRTPoly>> values) {
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto basis_size = crypto->GetElementParams()->GetParams().size();
    auto uses = plan.uses;
    values.reserve(uses.size());
    for (const auto& step : plan.steps) {
        const auto& left = values[step.left];
        Ciphertext<DCRTPoly> result;
        switch (step.op) {
            case PackedOp::Add: result = context->EvalAdd(left, values[step.rhs]); break;
            case PackedOp::Multiply: result = context->EvalMult(left, values[step.rhs]); break;
            case PackedOp::AddScalar: result = context->EvalAdd(left, step.coefficients.front()); break;
            case PackedOp::MultiplySlots:
                result = context->EvalMult(left, context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel()));
                break;
            case PackedOp::Negate: result = context->EvalNegate(left); break;
            case PackedOp::Rotate: result = context->EvalRotate(left, step.rhs); break;
            case PackedOp::AddSlots: {
                auto plaintext = context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel());
                result = context->EvalAdd(left, plaintext);
                break;
            }
        }
        if (step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots) {
            context->GetScheme()->ModReduceInternalInPlace(result, 1);
        }
        const auto level = basis_size - step.towers;
        const auto scale = crypto->GetScalingFactorReal(level);
        require(ciphertext_towers(result) == step.towers && result->GetLevel() == level &&
                    result->GetNoiseScaleDeg() == 1 && std::abs(result->GetScalingFactor() / scale - 1) < 1e-12,
                "packed operation differs from its scheduled CKKS state");
        result->SetScalingFactor(scale);
        if (--uses[step.left] == 0) {
            values[step.left].reset();
        }
        if (is_binary(step.op) && --uses[step.rhs] == 0) {
            values[step.rhs].reset();
        }
        values.push_back(std::move(result));
    }
    return std::move(values.back());
}

bool admitted_rotation(const CryptoContext<DCRTPoly>& context, const std::vector<uint32_t>& indices,
                        uint32_t rotation) {
    const auto index = context->FindAutomorphismIndex(rotation);
    return std::find(indices.begin(), indices.end(), index) != indices.end();
}

std::vector<double> read_block_diagonals(std::istream& wire, const PackedBlock& block,
                                         const CryptoContext<DCRTPoly>& context,
                                         const std::vector<uint32_t>& indices) {
    require(admitted_rotation(context, indices, PackedBlock::feature_stride) &&
                admitted_rotation(context, indices, PackedBlock::feature_stride * PackedBlock::baby_count),
            "dense projection rotation needs another key");
    const auto hidden = block.heads * PackedBlock::width;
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
                                        int32_t projection_rotation, UnaryMode unary) {
    if (unary != UnaryMode::Dense && unary != UnaryMode::ComposedAttention) {
        return refresh_role_indices(context, slots, reduced, projection_rotation);
    }
    // Keys for the interleaved RMSNorm axis and the dense baby/giant steps.
    std::vector<uint32_t> indices;
    for (auto rotation : {4, 16, 32, 64, 256, 512}) {
        indices.push_back(context->FindAutomorphismIndex(rotation));
    }
    if (unary == UnaryMode::ComposedAttention) {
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

void accumulate_dense_projection(const CryptoContext<DCRTPoly>& context, ConstCiphertext<DCRTPoly> input,
                                  const double* diagonals, uint32_t rows, uint32_t width, uint32_t stride,
                                  bool row_dependent,
                                  std::vector<Ciphertext<DCRTPoly>>& tiles) {
    constexpr auto baby_count = PackedBlock::baby_count;
    const auto tile_width = refresh_slots / stride;
    const auto coefficient_rows = row_dependent ? rows : 1;
    std::array<Ciphertext<DCRTPoly>, baby_count - 1> rotated;
    rotated[0] = context->EvalRotate(input, stride);
    for (uint32_t baby = 1; baby < rotated.size(); ++baby) {
        rotated[baby] = context->EvalRotate(rotated[baby - 1], stride);
    }
    std::vector<double> slots(refresh_slots);
    const auto towers = ciphertext_towers(input) - 1;
    for (auto& tile : tiles) {
        Ciphertext<DCRTPoly> sum;
        for (uint32_t giant = width / baby_count; giant-- > 0;) {
            if (sum) {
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
                auto term = context->EvalMult(baby == 0 ? input : rotated[baby - 1], plaintext);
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
    if (unary == UnaryMode::ComposedAttention) {
        return block.tiles();
    }
    return block.heads ? block.outputs() : (unary == UnaryMode::None ? 1 : 2);
}

uint32_t packed_output_towers(bool reduced, const PackedBlock& block, UnaryMode unary, std::size_t index) {
    if (unary == UnaryMode::Dense || unary == UnaryMode::ComposedAttention) {
        return entry_towers;
    }
    const auto signed_tiles = block.heads ? block.tiles() : static_cast<uint32_t>(unary == UnaryMode::Refresh);
    return terminal_towers(reduced) + (index % packed_output_count(block, unary) < signed_tiles);
}

char packed_admission(std::size_t phases, bool resident_kv, const PackedBlock& block, UnaryMode unary) {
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

void refresh_client(const double* inputs, double* decoded, int send, int receive, bool reduced,
                    int32_t projection_rotation, bool packed_inputs, bool resident_kv, std::size_t phases,
                    const PackedBlock& block, UnaryMode unary) {
    require_refresh_memory_limit(false, reduced);
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const bool composed = unary == UnaryMode::ComposedAttention;
    const auto context = prepare_refresh_context(true, reduced, unary != UnaryMode::Dense && !composed, composed);
    const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - entry_towers;
    const auto indices = operator_indices(context, slots, reduced, projection_rotation, unary);
    if (packed_inputs) {
        // A buffered read can wait for ciphertext bytes that are only written
        // after the client has seen this one-byte admission response.
        char admitted = 0;
        require(read(receive, &admitted, 1) == 1 && admitted == packed_admission(phases, resident_kv, block, unary),
                "evaluator did not admit the packed plan");
    }
    const auto keys = context->KeyGen();
    std::ofstream request("/dev/fd/" + std::to_string(send), std::ios::binary);
    require(request.is_open(), "could not open refresh request pipe");
    require(close(send) == 0, "could not close original refresh request descriptor");
    write_refresh_keys(request, keys.secretKey, indices);
    const auto encrypt_operand = [&](const double* start, uint32_t towers) {
        const auto plaintext = context->MakeCKKSPackedPlaintext(
            std::vector<double>(start, start + slots), 1, level + entry_towers - towers);
        write_refresh_ciphertext(request, context, context->Encrypt(keys.publicKey, plaintext), towers, slots);
    };
    const double* block_input = inputs;
    for (std::size_t phase = 0; phase < phases; ++phase) {
        if (composed) {
            encrypt_operand(block_input, composed_towers);
            block_input += slots;
            for (uint32_t tile = 0; tile < block.tiles(); ++tile) {
                encrypt_operand(block_input, entry_towers);
                block_input += slots;
            }
            continue;
        }
        if (unary != UnaryMode::None) {
            encrypt_operand(inputs + phase * slots, unary_towers(unary));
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

    std::ifstream reply("/dev/fd/" + std::to_string(receive), std::ios::binary);
    require(reply.is_open(), "could not open refresh reply pipe");
    require(close(receive) == 0, "could not close original refresh reply descriptor");
    const auto outputs_per_phase = packed_output_count(block, unary);
    const auto outputs = phases * outputs_per_phase;
    for (std::size_t i = 0; i < outputs; ++i) {
        // Block mode returns the signed residual and its square as two
        // terminal outputs. Neither is opened before the evaluator finishes.
        const auto towers = packed_output_towers(reduced, block, unary, i);
        const auto ciphertext = read_refresh_ciphertext(reply, context, keys.secretKey->GetKeyTag(),
                                                        towers, slots);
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
    }
    pllm::openfhe::require_end_of_key_stream(reply);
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
                                             uint32_t prefix) {
    constexpr auto stride = PackedBlock::feature_stride;
    constexpr auto row_stride = PackedBlock::max_rows;
    constexpr auto positions = stride / row_stride;
    constexpr auto half_slots = refresh_slots / 2;
    const bool query = operand == AttentionOperand::Query;
    const bool value = operand == AttentionOperand::Value;
    const auto towers = value ? PackedBlock::wide_value_towers : PackedBlock::wide_score_towers;
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto source_level = composed_towers - towers - 1;
    auto input = source->GetLevel() < source_level
        ? context->GetScheme()->LevelReduceInternal(source, source_level - source->GetLevel()) : source;
    require(input->GetLevel() == source_level && input->GetNoiseScaleDeg() == 1,
             "attention layout input differs from its scheduled basis");
    const auto nominal = crypto->GetScalingFactorReal(source_level);
    // Dropping towers leaves the encoded scale unchanged. FLEXIBLEAUTO
    // records the nominal scale on plaintext multiplication, so compensate
    // the encoded value in the mask rather than adjusting that metadata.
    const auto scale_correction = nominal / input->GetScalingFactor();
    require(std::abs(scale_correction - 1) < 1e-6, "attention layout input scale differs from its profile");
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
    return context->EvalAdd(result, context->EvalRotate(result, half_slots));
}

template <typename ReadInput>
void evaluate_packed_block(const CryptoContext<DCRTPoly>& context, const PackedBlock& block,
                           const PackedPlan& plan, const std::vector<double>& diagonals,
                           std::vector<ResidentKV>& cache, std::size_t phase, bool final_phase,
                           const ReadInput& read_input, Ciphertext<DCRTPoly>* results,
                           std::vector<Ciphertext<DCRTPoly>> qkv = {}) {
    const bool composed = !qkv.empty();
    const auto rows = phase == 0 ? PackedBlock::max_rows : 1;
    const auto prefix = PackedBlock::max_rows + phase;
    for (uint32_t group = 0; group < cache.size(); ++group) {
        auto key = composed ? repack_attention_operand(context, qkv[1], AttentionOperand::Key, group, 0, rows, prefix)
                            : read_input(block.score_towers());
        auto value = composed
            ? repack_attention_operand(context, qkv[1], AttentionOperand::Value, block.groups + group, 0, rows, prefix)
            : read_input(block.value_towers());
        auto anchor = phase == 0 && block.anchors() ? read_input(block.score_towers()) : nullptr;
        cache[group].append(context, std::move(key), std::move(value), anchor);
    }
    if (composed) {
        qkv[1].reset();
    }
    std::vector<Ciphertext<DCRTPoly>> tiles(block.tiles());
    const auto head_coefficients = block.heads * PackedBlock::width * PackedBlock::width;
    const auto heads_per_group = block.heads / block.groups;
    for (uint32_t group = 0; group < block.groups; ++group) {
        auto& state = cache[group];
        const auto key = state.negative_anchor ? context->EvalAdd(state.key, state.negative_anchor) : state.key;
        for (uint32_t head = group * heads_per_group; head < (group + 1) * heads_per_group; ++head) {
            constexpr auto lanes = PackedBlock::feature_stride / PackedBlock::max_rows;
            auto query = composed
                ? repack_attention_operand(context, qkv[0], AttentionOperand::Query, head % lanes, head / lanes,
                                           rows, prefix)
                : read_input(block.score_towers());
            std::vector<Ciphertext<DCRTPoly>> inputs{std::move(query), key, state.value};
            if (!block.evaluator_centered) {
                inputs.push_back(read_input(PackedBlock::shift_towers));
            }
            auto activation = evaluate_packed_plan(context, plan, std::move(inputs));
            accumulate_dense_projection(context, activation, diagonals.data() + head * head_coefficients, rows,
                                         PackedBlock::width, PackedBlock::feature_stride, false, tiles);
        }
        if (final_phase) {
            state = {};
        }
    }
    qkv.clear();
    for (uint32_t tile = 0; tile < block.tiles(); ++tile) {
        const auto residual = read_input(entry_towers);
        // Plaintext products share one level. Canonicalize the rescaled
        // accumulation before adding the independently encrypted residual.
        const auto scale = residual->GetScalingFactor();
        require(std::abs(tiles[tile]->GetScalingFactor() / scale - 1) < 1e-12,
                "dense projection differs from nominal residual scale");
        tiles[tile]->SetScalingFactor(scale);
        auto signed_output = context->EvalAdd(tiles[tile], residual);
        if (!composed) {
            signed_output = refresh_ciphertext(context, signed_output, true);
            results[block.tiles() + tile] = square_rescaled(context, signed_output);
        }
        results[tile] = std::move(signed_output);
        tiles[tile].reset();
    }
}

void refresh_evaluator(bool reduced, int32_t projection_rotation, int plan_fd,
                       bool resident_kv, std::size_t phases, const PackedBlock& block, UnaryMode unary) {
    using Clock = std::chrono::steady_clock;
    const auto setup_start = Clock::now();
    require_refresh_memory_limit(true, reduced);
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const bool composed = unary == UnaryMode::ComposedAttention;
    const auto context = prepare_refresh_context(true, reduced, unary != UnaryMode::Dense && !composed, composed);
    const auto indices = operator_indices(context, slots, reduced, projection_rotation, unary);
    const bool packed_inputs = plan_fd >= 0;
    std::vector<PackedPlan> plans;
    std::vector<PackedPlan> normalization_plans;
    std::vector<DenseProjectionPlan> unary_projections;
    std::vector<double> block_diagonals;
    if (packed_inputs) {
        std::ifstream plan("/dev/fd/" + std::to_string(plan_fd), std::ios::binary);
        require(plan.is_open() && close(plan_fd) == 0, "could not open packed plan");
        plans.reserve(phases);
        for (uint32_t phase = 0; phase < phases; ++phase) {
            // Reserve the residual, held replies and (if resident) raw K/V and anchor.
            const auto retained_ciphertexts = unary != UnaryMode::None ? 2 * phase : 1 + phase + (resident_kv ? 3 : 0);
            plans.push_back(read_packed_plan(plan, context, indices, slots, block.heads ? 2 : retained_ciphertexts,
                                              block, composed ? UnaryMode::None : unary));
        }
        if (block.heads) {
            block_diagonals = read_block_diagonals(plan, block, context, indices);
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
        pllm::openfhe::require_end_of_key_stream(plan);
        require(static_cast<bool>(std::cout.put(packed_admission(phases, resident_kv, block, unary)).flush()),
                "could not admit the packed plan");
    }
    if (unary != UnaryMode::Dense && !composed) {
        context->EvalBootstrapPrecompute(slots);
    }
    std::ifstream request("/dev/stdin", std::ios::binary);
    require(request.is_open(), "could not open refresh request pipe");
    auto keys = read_refresh_keys(request, context, indices, refresh_pipe_tag);
    Context::InsertEvalAutomorphismKey(std::move(keys.rotations), refresh_pipe_tag);
    Context::InsertEvalMultKey({std::move(keys.mult)}, refresh_pipe_tag);
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto entry_scale = crypto->GetScalingFactorReal(crypto->GetElementParams()->GetParams().size() - entry_towers);
    const auto setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    const bool projected = projection_rotation != 0;
    std::vector<double> evaluation_seconds(phases);
    const auto outputs_per_phase = packed_output_count(block, unary);
    std::vector<Ciphertext<DCRTPoly>> results(phases * outputs_per_phase);
    std::vector<ResidentKV> block_cache(block.groups);
    Ciphertext<DCRTPoly> cached_key, cached_value, negative_anchor;
    const auto read_packed_input = [&](uint32_t towers = packed_input_towers) {
        auto input = read_refresh_ciphertext(request, context, refresh_pipe_tag, towers, slots);
        require(input->GetScalingFactor() == crypto->GetScalingFactorReal(input->GetLevel()),
                "packed input differs from its nominal scale");
        return input;
    };
    for (std::size_t phase = 0; phase < phases; ++phase) {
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
                auto normalized = evaluate_packed_plan(context, normalization_plans[phase],
                                                       {read_packed_input(composed_towers)});
                qkv = evaluate_unary_dense(context, normalized, unary_projections[phase]);
                std::cerr << "composed attention: phase=" << phase << " rms_norm_qkv_seconds="
                          << std::chrono::duration<double>(Clock::now() - started).count() << '\n';
            }
            evaluate_packed_block(context, block, plans[phase], block_diagonals, block_cache, phase,
                                  phase + 1 == phases, read_packed_input, results.data() + phase * outputs_per_phase,
                                  std::move(qkv));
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
    pllm::openfhe::require_end_of_key_stream(request);
    Context::ClearEvalAutomorphismKeys(refresh_pipe_tag);
    Context::ClearEvalMultKeys(refresh_pipe_tag);
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto towers = packed_output_towers(reduced, block, unary, i);
        write_refresh_ciphertext(std::cout, context, results[i], towers, slots);
    }
    require(static_cast<bool>(std::cout.flush()), "could not finish refresh reply");
    if (projected || packed_inputs) {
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
        const auto request_bytes = composed ? frame_bytes(composed_towers) + block.tiles() * frame_bytes(entry_towers)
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
        return copy_public_basis(refresh_context(profile, composed_ring, refresh_slots, HEStd_128_classic, towers),
                                 limbs);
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
    const auto vectors = unary != UnaryMode::None ? 1 : (projection_rotation != 0 || packed_inputs ? 4 : 2);
    const PackedBlock block{heads, groups, evaluator_centered};
    const bool composed = unary == UnaryMode::ComposedAttention;
    if (unary > UnaryMode::ComposedAttention || (composed && (!packed_inputs || !heads || !evaluator_centered)) ||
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
    uint32_t heads, uint32_t groups, bool evaluator_centered, uint8_t mode) noexcept {
    try {
        const PackedBlock block{heads, groups, evaluator_centered};
        require(heads ? (block.valid() && resident_kv && !reduced && !projection_rotation && phases == two_decode_phases)
                      : groups == 0 && !evaluator_centered, "invalid packed attention block");
        const auto unary = static_cast<UnaryMode>(mode);
        const bool composed = unary == UnaryMode::ComposedAttention;
        require(unary <= UnaryMode::ComposedAttention &&
                    (unary == UnaryMode::None ||
                     (composed ? (plan_fd >= 0 && heads && evaluator_centered)
                               : (plan_fd >= 0 && !resident_kv && !reduced && !projection_rotation && !heads))),
                "invalid unary packed plan");
        require(valid_refresh_schedule(phases, plan_fd >= 0, resident_kv), "invalid refresh phase schedule");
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
