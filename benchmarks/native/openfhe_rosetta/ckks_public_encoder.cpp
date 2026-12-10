// Public artifacts only. Unit/zero carriers exercise the installed scalar and
// alignment operations without encrypting or creating any evaluation keys.
#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-leveledshe.h"

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace lbcrypto;
constexpr size_t kDegree = 65536;
constexpr size_t kSlots = 4;
constexpr size_t kStride = kDegree / (2 * kSlots);

template <typename Towers>
void basis(std::ostream& out, const char* name, const Towers& towers) {
    out << name;
    for (const auto& tower : towers)
        out << ' ' << tower->GetModulus() << ' ' << tower->GetRootOfUnity();
    out << '\n';
}

void words(std::ostream& out, const char* name, DCRTPoly artifact, size_t stride) {
    artifact.SetFormat(Format::COEFFICIENT);
    if (artifact.GetRingDimension() != kDegree)
        throw std::runtime_error("unexpected artifact degree");
    for (const auto& tower : artifact.GetAllElements()) {
        out << name << ' ' << tower.GetModulus() << ' ' << tower.GetRootOfUnity();
        for (size_t i = 0; i < kDegree; ++i) {
            const bool retained = stride ? i % stride == 0 : i == 0;
            if (retained)
                out << ' ' << tower[i];
            else if (tower[i] != 0)
                throw std::runtime_error("nonzero off-layout coefficient");
        }
        out << '\n';
    }
}

void packed(std::ostream& out, const CryptoContext<DCRTPoly>& context, const char* name,
            const std::vector<double>& lanes, unsigned level, size_t slots) {
    auto encoded = context->MakeCKKSPackedPlaintext(lanes, 1, level, nullptr, slots);
    out << name << "-meta " << encoded->GetLevel() << ' ' << encoded->GetNoiseScaleDeg()
        << ' ' << encoded->GetSlots() << ' ' << std::hexfloat << encoded->GetScalingFactor()
        << std::defaultfloat << '\n';
    words(out, name, encoded->GetElement<DCRTPoly>(), kStride);
}

Ciphertext<DCRTPoly> carrier(const CryptoContext<DCRTPoly>& context, unsigned level,
                            unsigned degree, double scale, bool unit) {
    auto value = std::make_shared<CiphertextImpl<DCRTPoly>>(context, "", CKKS_PACKED_ENCODING);
    DCRTPoly element(context->GetCryptoParameters()->GetElementParams(), Format::EVALUATION, true);
    if (unit)
        element = uint64_t{1};
    if (level)
        element.DropLastElements(level);
    value->SetElements(std::vector<DCRTPoly>{std::move(element)});
    value->SetLevel(level);
    value->SetNoiseScaleDeg(degree);
    value->SetScalingFactor(scale);
    value->SetSlots(kSlots);
    return value;
}

void observe(std::ostream& out) {
    CCParams<CryptoContextCKKSRNS> config;
    config.SetRingDim(kDegree);
    config.SetMultiplicativeDepth(20);
    config.SetScalingModSize(40);
    config.SetFirstModSize(60);
    config.SetBatchSize(kSlots);
    config.SetScalingTechnique(FLEXIBLEAUTO);
    config.SetKeySwitchTechnique(HYBRID);
    config.SetNumLargeDigits(2);
    config.SetSecretKeyDist(UNIFORM_TERNARY);
    config.SetSecurityLevel(HEStd_128_classic);
    auto context = GenCryptoContext(config);
    auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!params || context->GetRingDimension() != kDegree || params->GetBatchSize() != kSlots ||
        params->GetScalingTechnique() != FLEXIBLEAUTO || params->GetCompositeDegree() != 1 ||
        params->GetSecretKeyDist() != UNIFORM_TERNARY || params->GetKeySwitchTechnique() != HYBRID ||
        params->GetNumPartQ() != 2 || !params->GetParamsP())
        throw std::runtime_error("unexpected encoder profile");
    out << "pllm-rosetta-public-encoder-v1\n";
    basis(out, "Q", params->GetElementParams()->GetParams());
    basis(out, "P", params->GetParamsP()->GetParams());
    std::array<double, 4> small{}, big{};
    out << "scales" << std::hexfloat;
    for (size_t level = 0; level < small.size(); ++level) {
        small[level] = params->GetScalingFactorReal(level);
        big[level] = params->GetScalingFactorRealBig(level);
        out << ' ' << small[level] << ' ' << big[level];
    }
    out << std::defaultfloat << '\n';
    packed(out, context, "scores", {0., -0.25, -0.5, -0.75}, 0, kSlots);
    packed(out, context, "mask", {1., 0., 0., 0.}, 3, kSlots);

    LeveledSHECKKSRNS operations;
    auto coefficient = carrier(context, 0, 1, small[0], true);
    operations.EvalMultInPlace(coefficient, 1376.0 / (3 * 4096));
    words(out, "c3", coefficient->GetElements()[0], 0);
    const std::array<double, 3> constants{1944.0 / 4096, 12244.0 / (3 * 4096), 1.0};
    const std::array<const char*, 3> names{"c2", "c1", "c0"};
    for (unsigned level = 0; level < constants.size(); ++level) {
        auto zero = carrier(context, level, 2, big[level], false);
        operations.EvalAddInPlace(zero, constants[level]);
        words(out, names[level], zero->GetElements()[0], 0);
    }
    for (unsigned level = 0; level < 2; ++level) {
        auto input = carrier(context, 0, 1, small[0], true);
        auto horner = carrier(context, level, 2, big[level], false);
        // Capture the factor before the common rescale (separate ledger term).
        operations.AdjustLevelsAndDepthInPlace(horner, input);
        out << "align-meta " << input->GetLevel() << ' ' << input->GetNoiseScaleDeg()
            << ' ' << std::hexfloat << input->GetScalingFactor() << std::defaultfloat << '\n';
        words(out, "align", input->GetElements()[0], 0);
    }
    // S0 is odd: exactly 1/2 lands on a half-cell. These neighbors are
    // dyadic and far enough from the tie after scaling in binary64.
    for (double operand : {0.5 - 0x1p-42, 0.5, 0.5 + 0x1p-42}) {
        auto unit = carrier(context, 0, 1, small[0], true);
        operations.EvalMultInPlace(unit, operand);
        words(out, "half", unit->GetElements()[0], 0);
    }
}
}  // namespace

int main() {
    try {
        std::ostringstream transcript;
        observe(transcript);
        std::cout << transcript.str();
        return std::cout ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "public encoder probe refused: " << error.what() << '\n';
        return 1;
    }
}
