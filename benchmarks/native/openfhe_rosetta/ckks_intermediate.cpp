// Public context geometry only; scheme-switch setup itself generates a key.
#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-leveledshe.h"
#include "scheme/ckksrns/ckksrns-utils.h"

#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace lbcrypto;
using Context = CryptoContext<DCRTPoly>;
constexpr unsigned kDegree = 65536;
constexpr unsigned kSlots = 4;
constexpr unsigned kOutputBits = 25;

void basis(std::ostream& out, const char* label, const DCRTPoly::Params& params) {
    out << label;
    for (const auto& tower : params.GetParams())
        out << ' ' << tower->GetModulus() << ' ' << tower->GetRootOfUnity();
    out << '\n';
}

void geometry(std::ostream& out, const Context& context, ScalingTechnique scaling) {
    const auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!params || params->GetKeySwitchTechnique() != HYBRID || params->GetScalingTechnique() != scaling ||
        params->GetSecretKeyDist() != UNIFORM_TERNARY || context->GetCKKSDataType() != REAL ||
        params->GetCompositeDegree() != 1 || !params->GetParamsP() || !params->GetParamsQP())
        throw std::runtime_error("unexpected public context profile");
    out << "geometry " << context->GetRingDimension() << ' ' << context->GetCyclotomicOrder() << ' '
        << params->GetBatchSize() << ' ' << params->GetNumPartQ() << ' ' << params->GetNumPerPartQ() << '\n';
    basis(out, "Q", *params->GetElementParams());
    basis(out, "aux", *params->GetParamsP());
    basis(out, "QP", *params->GetParamsQP());
    const auto towers = params->GetElementParams()->GetParams().size();
    out << "scale1" << std::hexfloat;
    for (size_t level = 0; level < towers; ++level)
        out << ' ' << params->GetScalingFactorReal(level);
    out << "\nscale2";
    // FLEXIBLEAUTO only precomputes degree two where a rescale is possible.
    for (size_t level = 0; level < towers - (scaling == FLEXIBLEAUTO); ++level)
        out << ' ' << params->GetScalingFactorRealBig(level);
    out << std::defaultfloat << '\n';
}

void metadata(std::ostream& out, const char* label, const Ciphertext<DCRTPoly>& value) {
    out << label << ' ' << value->GetLevel() << ' ' << value->GetNoiseScaleDeg() << ' '
        << value->GetElements()[0].GetNumOfElements() << ' ' << std::hexfloat << value->GetScalingFactor()
        << std::defaultfloat << '\n';
}

void public_schedule(std::ostream& out, const Context& context, const SchSwchParams& sw) {
    const auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    auto carrier = std::make_shared<CiphertextImpl<DCRTPoly>>(context, "", CKKS_PACKED_ENCODING);
    DCRTPoly zero(params->GetElementParams(), Format::EVALUATION, true);
    zero.DropLastElements(3);
    carrier->SetElements(std::vector<DCRTPoly>{std::move(zero)});
    carrier->SetLevel(3);
    carrier->SetNoiseScaleDeg(2);
    carrier->SetScalingFactor(params->GetScalingFactorRealBig(3));
    carrier->SetSlots(kSlots);
    metadata(out, "carrier", carrier);

    // Same public leveled operations as the alignment before EvalLT; no keyed LT.
    LeveledSHECKKSRNS operations;
    auto compressed = operations.Compress(carrier, 3, 1);
    metadata(out, "compressed", compressed);
    const double target = params->GetScalingFactorReal(q.size() - 2);
    const double source = compressed->GetScalingFactor();
    const double adjustment = (target / source) * (q[2]->GetModulus().ConvertToDouble() / source);
    operations.EvalMultInPlace(compressed, adjustment);
    operations.ModReduceInternalInPlace(compressed, 1);
    metadata(out, "rescaled", compressed);
    out << "source-alignment " << std::hexfloat << adjustment << ' ' << target << std::defaultfloat << '\n';

    const auto slots = sw.GetNumSlotsCKKS();
    const auto step = getRatioBSGSLT(slots);
    out << "public-rotation " << slots << ' ' << sw.GetLevelLTrCKKStoFHEW() << ' ' << sw.GetBStepLTrCKKStoFHEW()
        << ' ' << step;
    for (auto index : FindLTRotationIndicesSwitch(step, context->GetCyclotomicOrder(), slots))
        out << ' ' << index;
    out << '\n';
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
    auto outer = GenCryptoContext(config);
    SchSwchParams sw;
    sw.SetSecurityLevelCKKS(HEStd_128_classic);
    sw.SetSecurityLevelFHEW(STD128);
    sw.SetNumSlotsCKKS(kSlots);
    sw.SetNumValues(kSlots);
    sw.SetCtxtModSizeFHEWLargePrec(kOutputBits);
    sw.SetUseDynamicModeFHEW(false);
    outer->SetParamsFromCKKSCryptocontext(sw);
    out << "pllm-rosetta-intermediate-v1\n";
    out << "switch-input " << sw.GetInitialCKKSModulus() << ' ' << sw.GetRingDimension() << ' '
        << sw.GetBatchSize() << ' ' << sw.GetScalingModSize() << ' ' << sw.GetCtxtModSizeFHEWLargePrec() << '\n';
    out << "outer\n";
    geometry(out, outer, FLEXIBLEAUTO);
    public_schedule(out, outer, sw);

    BinFHEContext binfhe;
    binfhe.GenerateBinFHEContext(sw.GetSecurityLevelFHEW(), sw.GetArbitraryFunctionEvaluation(),
                                 sw.GetCtxtModSizeFHEWLargePrec(), 0, GINX, sw.GetUseDynamicModeFHEW());
    const auto lwe = binfhe.GetParams()->GetLWEParams();
    out << "binfhe " << kOutputBits << ' ' << lwe->Getn() << ' ' << lwe->GetN() << ' ' << lwe->Getq() << ' '
        << lwe->GetQ() << ' ' << lwe->GetqKS() << ' ' << lwe->GetBaseKS() << ' ' << lwe->GetDigitCountKS() << '\n';

    for (unsigned setting : {27, 33, 34, 35}) {
        sw.SetCtxtModSizeFHEWIntermedSwch(setting);
        // Exact public CCParams block from SWITCHCKKSRNS::EvalCKKStoFHEWSetup.
        CCParams<CryptoContextCKKSRNS> intermediate;
        intermediate.SetMultiplicativeDepth(0);
        intermediate.SetFirstModSize(sw.GetCtxtModSizeFHEWIntermedSwch());
        intermediate.SetScalingModSize(sw.GetCtxtModSizeFHEWIntermedSwch());
        intermediate.SetScalingTechnique(FIXEDMANUAL);
        intermediate.SetSecurityLevel(sw.GetSecurityLevelCKKS());
        intermediate.SetRingDim(sw.GetRingDimension());
        intermediate.SetBatchSize(sw.GetBatchSize());
        intermediate.SetCKKSDataType(REAL);
        out << "setting " << setting << '\n';
        geometry(out, GenCryptoContext(intermediate), FIXEDMANUAL);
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
        std::cerr << "intermediate profile probe refused: " << error.what() << '\n';
        return 1;
    }
}
