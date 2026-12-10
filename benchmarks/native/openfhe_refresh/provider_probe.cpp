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
                                        SecurityLevel security = HEStd_128_classic) {
    const auto bootstrap_depth = FHECKKSRNS::GetBootstrapDepth(refresh_budget, UNIFORM_TERNARY);
    require(bootstrap_depth == 20, "unexpected bootstrap depth");

    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(ring);
    params.SetBatchSize(slots);
    params.SetMultiplicativeDepth(bootstrap_depth + 4);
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
                crypto->GetElementParams()->GetParams().size() == 25 &&
                crypto->GetParamsQP()->GetParams().size() == profile.qp_limbs,
            "unexpected refresh basis shape");
    return context;
}

uint32_t inspect_refresh_profile(uint64_t* limbs, bool precision) {
    const auto context = refresh_context(refresh_profile(precision));
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& qp = crypto->GetParamsQP();
    size_t index = 0;
    for (const auto& limb : qp->GetParams()) {
        limbs[index++] = limb->GetModulus().ConvertToInt();
        limbs[index++] = limb->GetRootOfUnity().ConvertToInt();
    }
    return qp->GetModulus().GetMSB();
}

CryptoContext<DCRTPoly> prepare_refresh_context(bool precision, bool reduced = false) {
    auto context = reduced ? refresh_context(refresh_profile(precision), refresh_smoke_ring,
                                             refresh_smoke_slots, HEStd_NotSet)
                           : refresh_context(refresh_profile(precision));
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(FHE);
    context->EvalBootstrapSetup(refresh_budget, {4, 4}, reduced ? refresh_smoke_slots : refresh_slots, 0, false);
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

Ciphertext<DCRTPoly> refresh_then_square(const CryptoContext<DCRTPoly>& context,
                                         ConstCiphertext<DCRTPoly> depleted, bool correct_error = false) {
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
    auto squared = context->EvalSquare(refreshed);
    context->GetScheme()->ModReduceInternalInPlace(squared, 1);
    require(ciphertext_towers(squared) >= 2 && squared->GetNoiseScaleDeg() == 1,
            "square and rescale did not preserve another level");
    return squared;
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

void refresh_client(const double* inputs, double* decoded, int send, int receive, bool reduced,
                    int32_t projection_rotation) {
    require_refresh_memory_limit(false, reduced);
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const auto context = prepare_refresh_context(true, reduced);
    const auto level = context->GetCryptoParameters()->GetElementParams()->GetParams().size() - entry_towers;
    const auto indices = refresh_role_indices(context, slots, reduced, projection_rotation);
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
    for (std::size_t phase = 0; phase < residual_phases; ++phase) {
        const bool projected = projection_rotation != 0;
        const auto* start = inputs + phase * (projected ? 4 : 2) * slots;
        encrypt_operand(start, projected ? entry_towers + 1 : entry_towers);
        encrypt_operand(start + slots, entry_towers);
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
    for (std::size_t phase = 0; phase < residual_phases; ++phase) {
        const auto ciphertext = read_refresh_ciphertext(reply, context, keys.secretKey->GetKeyTag(),
                                                        terminal_towers(reduced), slots);
        Plaintext plaintext;
        require(context->Decrypt(keys.secretKey, ciphertext, &plaintext).isValid, "refresh terminal decryption failed");
        const auto actual = plaintext->GetRealPackedValue();
        require(actual.size() == slots, "wrong refresh terminal slot count");
        std::copy(actual.begin(), actual.end(), decoded + phase * slots);
    }
    pllm::openfhe::require_end_of_key_stream(reply);
}

void refresh_evaluator(bool reduced, int32_t projection_rotation) {
    using Clock = std::chrono::steady_clock;
    const auto setup_start = Clock::now();
    require_refresh_memory_limit(true, reduced);
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const auto context = prepare_refresh_context(true, reduced);
    const auto indices = refresh_role_indices(context, slots, reduced, projection_rotation);
    context->EvalBootstrapPrecompute(slots);
    std::ifstream request("/dev/stdin", std::ios::binary);
    require(request.is_open(), "could not open refresh request pipe");
    auto keys = read_refresh_keys(request, context, indices, refresh_pipe_tag);
    Context::InsertEvalAutomorphismKey(std::move(keys.rotations), refresh_pipe_tag);
    Context::InsertEvalMultKey({std::move(keys.mult)}, refresh_pipe_tag);
    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto entry_scale = crypto->GetScalingFactorReal(crypto->GetElementParams()->GetParams().size() - entry_towers);
    const auto setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    const bool projected = projection_rotation != 0;
    std::array<double, residual_phases> evaluation_seconds{};
    std::array<Ciphertext<DCRTPoly>, residual_phases> results;
    for (std::size_t phase = 0; phase < results.size(); ++phase) {
        const auto input_towers = projected ? entry_towers + 1 : entry_towers;
        auto projection = read_refresh_ciphertext(request, context, refresh_pipe_tag, input_towers, slots);
        const auto residual = read_refresh_ciphertext(request, context, refresh_pipe_tag, entry_towers, slots);
        const auto diagonals = projected ? read_projection_diagonals(request, slots) : ProjectionDiagonals{};
        const auto started = Clock::now();
        if (projected) {
            const auto input_scale = crypto->GetScalingFactorReal(projection->GetLevel());
            require(projection->GetScalingFactor() == input_scale, "projection input differs from its nominal scale");
            projection = packed_projection(context, projection, projection_rotation, diagonals);
        }
        require(projection->GetScalingFactor() == entry_scale && residual->GetScalingFactor() == entry_scale,
                "refresh inputs differ from the nominal entry scale");
        results[phase] = refresh_then_square(context, context->EvalAdd(projection, residual), !reduced);
        evaluation_seconds[phase] = std::chrono::duration<double>(Clock::now() - started).count();
    }
    pllm::openfhe::require_end_of_key_stream(request);
    Context::ClearEvalAutomorphismKeys(refresh_pipe_tag);
    Context::ClearEvalMultKeys(refresh_pipe_tag);
    for (const auto& result : results) {
        write_refresh_ciphertext(std::cout, context, result, terminal_towers(reduced), slots);
    }
    require(static_cast<bool>(std::cout.flush()), "could not finish refresh reply");
    if (projected) {
        std::cerr << "projected-refresh evaluator: setup_seconds=" << setup_seconds
                  << " prefill_seconds=" << evaluation_seconds[0]
                  << " decode_seconds=" << evaluation_seconds[1] << '\n';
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
        return inspect_refresh_profile(limbs, precision);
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
    int send, int receive, bool reduced, int32_t projection_rotation) noexcept {
    const auto slots = reduced ? refresh_smoke_slots : refresh_slots;
    const auto vectors = projection_rotation != 0 ? 4 : 2;
    if (inputs == nullptr || output == nullptr || input_words != vectors * residual_phases * slots ||
        output_words != residual_phases * slots || send <= 2 || receive <= 2 || send == receive) {
        return 1;
    }
    try {
        refresh_client(inputs, output, send, receive, reduced, projection_rotation);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_refresh_evaluator(bool reduced, int32_t projection_rotation) noexcept {
    try {
        refresh_evaluator(reduced, projection_rotation);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}
