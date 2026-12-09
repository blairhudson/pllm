#include "eval_key_ingress.h"
#include "scheme/ckksrns/ckksrns-fhe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

using namespace lbcrypto;
using Context = CryptoContextImpl<DCRTPoly>;

static_assert(NATIVEINT == 64);
static_assert(PARTIAL_SUM_RADIX == 4);
constexpr std::size_t residual_slots = 4096;
constexpr std::size_t residual_phases = 2;
constexpr uint32_t refresh_ring = 65536;
constexpr uint32_t refresh_slots = 4096;
const std::vector<uint32_t> refresh_budget = {3, 3};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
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
    auto context = GenCryptoContext(params);
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    auto keys = context->KeyGen();
    const auto tag = keys.secretKey->GetKeyTag();
    context->EvalMultKeyGen(keys.secretKey);
    context->EvalRotateKeyGen(keys.secretKey, {1});
    const std::vector<double> input(slots, slots + 8);
    auto encrypted = context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(input));
    auto control_rotated = context->EvalRotate(encrypted, 1);
    auto control_squared = context->Rescale(context->EvalMult(control_rotated, control_rotated));
    const auto rotation_index = context->FindAutomorphismIndex(1);
    auto rotation_bytes = export_key(Context::GetEvalAutomorphismKeyMap(tag).at(rotation_index));
    auto mult_bytes = export_key(Context::GetEvalMultKeyVector(tag).at(0));
    const auto coefficient = Context::GetEvalMultKeyVector(tag).at(0)->GetBVector().back()
                                 .GetAllElements().back().GetValues().GetLength() - 1;
    const auto final_word = Context::GetEvalMultKeyVector(tag).at(0)->GetBVector().back()
                                .GetAllElements().back()[coefficient];
    Context::ClearEvalAutomorphismKeys(tag);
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
    auto rotation = import_key(std::move(rotation_bytes), context, tag);
    require(mult->GetBVector().back().GetAllElements().back()[coefficient] == final_word,
            "last key coefficient changed");
    using Rotations = std::map<uint32_t, EvalKey<DCRTPoly>>;
    auto map = std::make_shared<Rotations>();
    map->emplace(rotation_index, std::move(rotation));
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
    std::copy(actual.begin(), actual.end(), decoded);
    Context::ClearEvalMultKeys(tag);
    Context::ClearEvalAutomorphismKeys(tag);
}

CryptoContext<DCRTPoly> refresh_context() {
    const auto bootstrap_depth = FHECKKSRNS::GetBootstrapDepth(refresh_budget, UNIFORM_TERNARY);
    require(bootstrap_depth == 20, "unexpected bootstrap depth");

    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(refresh_ring);
    params.SetBatchSize(refresh_slots);
    params.SetMultiplicativeDepth(bootstrap_depth + 4);
    params.SetFirstModSize(48);
    params.SetScalingModSize(40);
    params.SetScalingTechnique(FIXEDMANUAL);
    params.SetKeySwitchTechnique(HYBRID);
    params.SetNumLargeDigits(2);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetSecretKeyDist(UNIFORM_TERNARY);
    auto context = GenCryptoContext(params);
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    require(context->GetRingDimension() == refresh_ring && crypto->GetNumPartQ() == 2 &&
                crypto->GetElementParams()->GetParams().size() == 25 && crypto->GetParamsQP()->GetParams().size() == 34,
            "unexpected refresh basis shape");
    return context;
}

uint32_t inspect_refresh_profile(uint64_t* limbs) {
    const auto context = refresh_context();
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& qp = crypto->GetParamsQP();
    size_t index = 0;
    for (const auto& limb : qp->GetParams()) {
        limbs[index++] = limb->GetModulus().ConvertToInt();
        limbs[index++] = limb->GetRootOfUnity().ConvertToInt();
    }
    return qp->GetModulus().GetMSB();
}

void require_no_evaluation_keys() {
    require(Context::GetAllEvalAutomorphismKeys().empty() && Context::GetAllEvalMultKeys().empty(),
            "public setup unexpectedly populated evaluation-key registries");
}

CryptoContext<DCRTPoly> prepare_refresh_context() {
    auto context = refresh_context();
    context->Enable(FHE);
    context->EvalBootstrapSetup(refresh_budget, {4, 4}, refresh_slots, 0, false);
    require_no_evaluation_keys();
    return context;
}

void inspect_refresh_plan(uint32_t* indices, std::size_t count) {
    const auto context = prepare_refresh_context();
    const auto plan = context->GetScheme()->EvalBootstrapKeyMapIndices(context, refresh_slots);
    require(plan.size() == count, "unexpected refresh key map size");
    std::copy(plan.begin(), plan.end(), indices);
}

void check_refresh_public_setup() {
    const auto context = prepare_refresh_context();
    context->EvalBootstrapPrecompute(refresh_slots);
    require_no_evaluation_keys();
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
extern "C" uint32_t pllm_openfhe_inspect_refresh_profile(uint64_t* limbs, std::size_t words) noexcept {
    if (words != 2 * 34) {
        return 0;
    }
    try {
        return inspect_refresh_profile(limbs);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 0;
    } catch (...) {
        return 0;
    }
}

extern "C" int pllm_openfhe_inspect_refresh_plan(uint32_t* indices, std::size_t count) noexcept {
    if (indices == nullptr || count != 18) {
        return 1;
    }
    try {
        inspect_refresh_plan(indices, count);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
    }
}

extern "C" int pllm_openfhe_check_refresh_public_setup() noexcept {
    try {
        check_refresh_public_setup();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    } catch (...) {
        return 1;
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
