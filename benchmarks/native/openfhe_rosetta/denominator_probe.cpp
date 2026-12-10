// Local primitive probe. The evaluator accepts ciphertexts and evaluation
// material only; the process contains both the client and evaluator roles.
#include "openfhe.h"
#include "binfhecontext.h"

#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace lbcrypto;
using Context = CryptoContext<DCRTPoly>;
using Encrypted = Ciphertext<DCRTPoly>;
using Clock = std::chrono::steady_clock;
constexpr unsigned kSlots = 4;
constexpr unsigned kDegree = 65536;
constexpr unsigned kDepth = 20;
constexpr unsigned kLogLweModulus = 25;
constexpr double kSignGain = 32.0;
const std::vector<double> kThresholds{1.5, 2.0, 3.0, 0.0};
const std::vector<double> kSlopeJumps{1.0 / 3.0, 1.0 / 6.0, 1.0 / 12.0, 0.0};

struct Result {
    Encrypted denominator;
    Encrypted selectors;
    Encrypted seed;
    Encrypted reciprocal;
    Encrypted normalized;
    std::array<double, 3> switch_seconds;
};

double seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

Encrypted sum_slots(const Context& context, const Encrypted& value) {
    auto pairs = context->EvalAdd(value, context->EvalRotate(value, 1));
    return context->EvalAdd(pairs, context->EvalRotate(pairs, 2));
}

Result evaluate(const Context& context, const Encrypted& weights) {
    auto denominator = sum_slots(context, weights);
    auto thresholds = context->MakeCKKSPackedPlaintext(kThresholds, 1, denominator->GetLevel(), nullptr, kSlots);
    auto difference = context->EvalSub(denominator, thresholds);
    auto binfhe = context->GetBinCCForSchemeSwitch();
    const auto begin = Clock::now();
    auto lwe = context->EvalCKKStoFHEW(difference, kSlots);
    const auto after_forward = Clock::now();
    if (lwe.size() != kSlots)
        throw std::runtime_error("CKKS switch returned wrong slot count");
    for (auto& ct : lwe) {
        if (ct->GetModulus().ConvertToInt() != (1U << kLogLweModulus) ||
            ct->GetA().GetLength() != binfhe->GetParams()->GetLWEParams()->Getn())
            throw std::runtime_error("CKKS switch returned wrong LWE representation");
        ct = binfhe->EvalSign(ct, true);
        if (ct->GetModulus() != binfhe->GetParams()->GetLWEParams()->Getq())
            throw std::runtime_error("CGGI selector returned wrong LWE modulus");
    }
    const auto after_sign = Clock::now();
    auto selectors = context->EvalFHEWtoCKKS(lwe, kSlots, kSlots, 4, -1.0, 1.0);
    const auto after_return = Clock::now();
    auto jumps = context->MakeCKKSPackedPlaintext(kSlopeJumps, 1, selectors->GetLevel(), nullptr, kSlots);
    auto corrections = context->EvalMult(context->EvalMult(selectors, jumps), difference);
    auto last_line = context->EvalAdd(context->EvalMult(denominator, -1.0 / 12.0), 7.0 / 12.0);
    auto seed = context->EvalSub(last_line, sum_slots(context, corrections));
    auto reciprocal = seed;
    for (unsigned i = 0; i < 2; ++i) {
        auto residual = context->EvalSub(2.0, context->EvalMult(denominator, reciprocal));
        reciprocal = context->EvalMult(reciprocal, residual);
    }
    auto normalized = context->EvalMult(weights, reciprocal);
    return {denominator, selectors, seed, reciprocal, normalized,
            {seconds(begin, after_forward), seconds(after_forward, after_sign), seconds(after_sign, after_return)}};
}

void print_terminal(const Context& context, const PrivateKey<DCRTPoly>& secret, const Encrypted& ciphertext) {
    Plaintext plaintext;
    if (!context->Decrypt(secret, ciphertext, &plaintext).isValid)
        throw std::runtime_error("terminal CKKS decryption failed");
    plaintext->SetLength(kSlots);
    std::cout << ciphertext->GetElements()[0].GetNumOfElements() << ' ' << ciphertext->GetScalingFactor();
    for (const auto value : plaintext->GetRealPackedValue()) {
        if (!std::isfinite(value))
            throw std::runtime_error("non-finite terminal CKKS output");
        std::cout << ' ' << value;
    }
    std::cout << '\n';
}

void run() {
    std::vector<double> weights(kSlots);
    bool has_maximum = false;
    for (auto& weight : weights) {
        if (!(std::cin >> weight) || !std::isfinite(weight) || weight <= 0.0 || weight > 1.0)
            throw std::runtime_error("expected four positive maximum-shifted weights");
        has_maximum = has_maximum || weight == 1.0;
    }
    if (!has_maximum || (std::cin >> std::ws).peek() != std::char_traits<char>::eof())
        throw std::runtime_error("expected exactly four weights including one maximum");

    const auto setup_begin = Clock::now();
    CCParams<CryptoContextCKKSRNS> config;
    config.SetRingDim(kDegree);
    config.SetMultiplicativeDepth(kDepth);
    config.SetScalingModSize(40);
    config.SetFirstModSize(60);
    config.SetBatchSize(kSlots);
    config.SetScalingTechnique(FLEXIBLEAUTO);
    config.SetKeySwitchTechnique(HYBRID);
    config.SetNumLargeDigits(2);
    config.SetSecretKeyDist(UNIFORM_TERNARY);
    config.SetSecurityLevel(HEStd_128_classic);
    auto context = GenCryptoContext(config);
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(SCHEMESWITCH);

    SchSwchParams switch_config;
    switch_config.SetSecurityLevelCKKS(HEStd_128_classic);
    switch_config.SetSecurityLevelFHEW(STD128);
    switch_config.SetCtxtModSizeFHEWLargePrec(kLogLweModulus);
    switch_config.SetNumSlotsCKKS(kSlots);
    switch_config.SetNumValues(kSlots);
    switch_config.SetUseDynamicModeFHEW(false);
    auto keys = context->KeyGen();
    {
        auto lwe_secret = context->EvalSchemeSwitchingSetup(switch_config);
        const auto lwe_params = context->GetBinCCForSchemeSwitch()->GetParams()->GetLWEParams();
        if (lwe_params->GetN() != 2048 || lwe_params->Getn() != 1305 || lwe_params->Getq().ConvertToInt() != 4096 ||
            lwe_params->GetqKS().ConvertToInt() != (1ULL << 35) || lwe_params->GetBaseKS() != 32)
            throw std::runtime_error("unexpected BinFHE parameters; memory estimate invalid");
        context->EvalSchemeSwitchingKeyGen(keys, lwe_secret);
    }
    const auto beta = context->GetBinCCForSchemeSwitch()->GetBeta().ConvertToInt();
    context->EvalCompareSwitchPrecompute((1U << kLogLweModulus) / (2 * beta), kSignGain);
    const auto setup_end = Clock::now();

    auto plaintext = context->MakeCKKSPackedPlaintext(weights, 1, 0, nullptr, kSlots);
    auto input = context->Encrypt(keys.publicKey, plaintext);
    plaintext.reset();
    weights.clear();
    const auto eval_begin = Clock::now();
    const auto result = evaluate(context, input);
    const auto eval_end = Clock::now();

    std::cout << std::setprecision(17)
              << seconds(setup_begin, setup_end) << ' ' << seconds(eval_begin, eval_end);
    for (const auto duration : result.switch_seconds)
        std::cout << ' ' << duration;
    std::cout << '\n';
    print_terminal(context, keys.secretKey, result.denominator);
    print_terminal(context, keys.secretKey, result.selectors);
    print_terminal(context, keys.secretKey, result.seed);
    print_terminal(context, keys.secretKey, result.reciprocal);
    print_terminal(context, keys.secretKey, result.normalized);
}
}  // namespace

int main() {
    try {
        run();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
