// Explicit public artifacts and c0/zero-c1 arithmetic; no scheme-switch setup.
#include "openfhe.h"
#include "scheme/ckksrns/ckksrns-fhe.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace lbcrypto;
constexpr size_t kDegree = 65536;
constexpr size_t kSlots = 4;
constexpr size_t kPeriod = 8;
constexpr size_t kStride = kDegree / (2 * kPeriod);
constexpr unsigned kLevel = 19;
using Basis = std::vector<NativeInteger>;

void append_word(char* dst, uint64_t word) {
    for (unsigned byte = 0; byte < 8; ++byte)
        dst[byte] = static_cast<char>(word >> (8 * byte));
}

void word(std::ostream& out, uint64_t value) {
    char bytes[8];
    append_word(bytes, value);
    out.write(bytes, sizeof(bytes));
}

void metadata(std::ostream& out, size_t level, size_t degree, size_t slots, double scale) {
    uint64_t bits;
    static_assert(sizeof(bits) == sizeof(scale));
    std::memcpy(&bits, &scale, sizeof(bits));
    for (auto value : {uint64_t(level), uint64_t(degree), uint64_t(slots), bits})
        word(out, value);
}

template <typename Value>
void metadata(std::ostream& out, const Value& value) {
    metadata(out, value->GetLevel(), value->GetNoiseScaleDeg(), value->GetSlots(), value->GetScalingFactor());
}

template <typename Towers>
void basis(std::ostream& out, const Towers& towers) {
    word(out, towers.size());
    for (const auto& tower : towers) {
        word(out, tower->GetModulus().ConvertToInt());
        word(out, tower->GetRootOfUnity().ConvertToInt());
    }
}

void polynomial(std::ostream& out, DCRTPoly poly) {
    if (poly.GetRingDimension() != kDegree || poly.GetFormat() != Format::EVALUATION)
        throw std::runtime_error("unexpected polynomial format");
    basis(out, poly.GetParams()->GetParams());
    poly.SetFormat(Format::COEFFICIENT);
    std::vector<char> bytes(kDegree * 8);
    for (const auto& tower : poly.GetAllElements()) {
        for (size_t i = 0; i < kDegree; ++i)
            append_word(bytes.data() + i * 8, tower[i].ConvertToInt());
        out.write(bytes.data(), bytes.size());
    }
}

ReadOnlyPlaintext diagonal(const CryptoContext<DCRTPoly>& context, const std::shared_ptr<ILDCRTParams<DCRTPoly::Integer>>& qp,
                            size_t shift, double gain) {
    std::array<std::complex<double>, kPeriod> tile;
    const double angle = std::acos(-1.0) / 8;
    for (size_t row = 0; row < kPeriod; ++row) {
        // Cyclic diagonal: column = row + shift. The second four
        // columns multiply the corresponding U0 entry by i.
        const size_t column = (row + shift) % kPeriod;
        const size_t exponent = ((1 + 4 * (row % kSlots)) * (column % kSlots)) % 16;
        auto entry = std::polar(gain, angle * exponent);
        tile[row] = column < kSlots ? entry : std::complex<double>(-entry.imag(), entry.real());
    }
    std::vector<std::complex<double>> lanes(kDegree / 2);
    for (size_t i = 0; i < lanes.size(); ++i)
        lanes[i] = tile[i % kPeriod];
    return FHECKKSRNS::MakeAuxPlaintext(*context, qp, lanes, 1, kLevel, lanes.size());
}

Ciphertext<DCRTPoly> carrier(const CryptoContext<DCRTPoly>& context, double scale, bool impulse) {
    auto packed = context->MakeCKKSPackedPlaintext(std::vector<double>{11705.0 / 4096, 0, 0, 0},
                                                  1, kLevel, nullptr, kSlots);
    auto c0 = packed->GetElement<DCRTPoly>();
    if (impulse) {
        c0 = DCRTPoly(c0.GetParams(), Format::COEFFICIENT, true);
        for (auto& tower : c0.GetAllElements())
            tower[kStride] = tower.GetModulus() - NativeInteger(uint64_t{1} << 37);
        c0.SetFormat(Format::EVALUATION);
    }
    DCRTPoly c1(c0.GetParams(), Format::EVALUATION, true);
    auto ct = std::make_shared<CiphertextImpl<DCRTPoly>>(context, "", CKKS_PACKED_ENCODING);
    ct->SetElements(std::vector<DCRTPoly>{std::move(c0), std::move(c1)});
    ct->SetLevel(kLevel);
    ct->SetNoiseScaleDeg(1);
    ct->SetSlots(kSlots);
    ct->SetScalingFactor(scale);
    return ct;
}

Ciphertext<DCRTPoly> public_rotate(ConstCiphertext<DCRTPoly> input, unsigned automorphism) {
    auto rotated = input->Clone();
    for (auto& poly : rotated->GetElements())
        poly = poly.AutomorphismTransform(automorphism);
    return rotated;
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
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!params || context->GetRingDimension() != kDegree || params->GetBatchSize() != kSlots ||
        params->GetScalingTechnique() != FLEXIBLEAUTO || params->GetCompositeDegree() != 1 ||
        params->GetKeySwitchTechnique() != HYBRID || params->GetNumPartQ() != 2 || !params->GetParamsP())
        throw std::runtime_error("unexpected explicit StC profile");
    const auto& q = params->GetElementParams()->GetParams();
    const auto& p = params->GetParamsP()->GetParams();
    if (q.size() != 21 || p.size() != 8)
        throw std::runtime_error("unexpected basis size");
    Basis moduli, roots;
    auto append = [&](const auto& tower) {
        moduli.push_back(tower->GetModulus());
        roots.push_back(tower->GetRootOfUnity());
    };
    append(q[0]);
    append(q[1]);
    for (const auto& tower : p)
        append(tower);
    auto qp = std::make_shared<ILDCRTParams<DCRTPoly::Integer>>(2 * kDegree, moduli, roots);
    const double scale = params->GetScalingFactorReal(kLevel);
    const double gain = (q[0]->GetModulus().ConvertToDouble() / params->GetScalingFactorReal(kLevel + 1)) / 4096;
    const std::array<ReadOnlyPlaintext, 4> diagonals{
        diagonal(context, qp, 0, gain), diagonal(context, qp, 1, gain),
        diagonal(context, qp, 2, gain), diagonal(context, qp, 3, gain)};

    out << "pllm-rosetta-explicit-stc-v1\n";
    basis(out, q);
    basis(out, p);
    for (const auto& plain : diagonals) {
        metadata(out, plain);
        polynomial(out, plain->GetElement<DCRTPoly>());
    }
    for (bool impulse : {false, true}) {
        auto input = carrier(context, scale, impulse);
        metadata(out, input);
        polynomial(out, input->GetElements()[0]);
        auto extended = context->KeySwitchExt(input, true);
        auto sum = FHECKKSRNS::EvalMultExt(extended, diagonals[0]);
        for (size_t shift = 1, index = 5; shift < diagonals.size(); ++shift, index *= 5)
            FHECKKSRNS::EvalAddExtInPlace(sum, FHECKKSRNS::EvalMultExt(public_rotate(extended, index), diagonals[shift]));
        FHECKKSRNS::EvalAddExtInPlace(sum, public_rotate(sum, 625));
        metadata(out, sum);
        auto down = context->KeySwitchDown(sum);
        metadata(out, down);
        for (const auto& poly : down->GetElements())
            polynomial(out, poly);
        context->GetScheme()->ModReduceInternalInPlace(down, 1);
        metadata(out, down);
        for (const auto& poly : down->GetElements())
            polynomial(out, poly);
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
        std::cerr << "explicit StC probe refused: " << error.what() << '\n';
        return 1;
    }
}
