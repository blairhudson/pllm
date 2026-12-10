// Local primitive probe. The evaluator accepts ciphertexts and evaluation
// material only; the process contains both the client and evaluator roles.
#include "openfhe.h"
#include "binfhecontext.h"
#include "binfhecontext-ser.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "rgsw-acc-common.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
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

Encrypted threshold_difference(const Context& context, const Encrypted& denominator) {
    auto thresholds = context->MakeCKKSPackedPlaintext(kThresholds, 1, denominator->GetLevel(), nullptr, kSlots);
    return context->EvalSub(denominator, thresholds);
}

Result evaluate(const Context& context, const Encrypted& weights, std::vector<Encrypted>* diagnostics) {
    auto denominator = sum_slots(context, weights);
    auto difference = threshold_difference(context, denominator);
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
    if (diagnostics) {
        diagnostics->push_back(denominator);
        diagnostics->push_back(selectors);
    }
    Encrypted reciprocal;
    {
        auto jumps = context->MakeCKKSPackedPlaintext(kSlopeJumps, 1, selectors->GetLevel(), nullptr, kSlots);
        auto corrections = context->EvalMult(context->EvalMult(selectors, jumps), difference);
        selectors.reset();
        difference.reset();
        auto last_line = context->EvalAdd(context->EvalMult(denominator, -1.0 / 12.0), 7.0 / 12.0);
        reciprocal = context->EvalSub(last_line, sum_slots(context, corrections));
    }
    if (diagnostics)
        diagnostics->push_back(reciprocal);
    for (unsigned i = 0; i < 2; ++i) {
        auto residual = context->EvalSub(2.0, context->EvalMult(denominator, reciprocal));
        reciprocal = context->EvalMult(reciprocal, residual);
    }
    if (diagnostics)
        diagnostics->push_back(reciprocal);
    auto normalized = context->EvalMult(weights, reciprocal);
    return {normalized,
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

Context make_context() {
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
    const auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (context->GetRingDimension() != kDegree || params->GetElementParams()->GetParams().size() != 21 ||
        params->GetParamsP()->GetParams().size() != 8 || params->GetNumPartQ() != 2)
        throw std::runtime_error("unexpected CKKS parameters; memory estimate invalid");
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(SCHEMESWITCH);
    return context;
}

void check_lwe_parameters(BinFHEContext& binfhe) {
    const auto params = binfhe.GetParams();
    const auto lwe = params->GetLWEParams();
    const auto rgsw = params->GetRingGSWParams();
    if (lwe->GetN() != 2048 || lwe->Getn() != 1305 || lwe->Getq().ConvertToInt() != 4096 ||
        lwe->GetqKS().ConvertToInt() != (1ULL << 35) || lwe->GetBaseKS() != 32 ||
        rgsw->GetBaseG() != (1U << 18) || rgsw->GetDigitsG() != 3 ||
        binfhe.GetBeta().ConvertToInt() != 128)
        throw std::runtime_error("unexpected BinFHE parameters; memory estimate invalid");
}

void check_parameters_without_keys() {
    auto context = make_context();
    BinFHEContext binfhe;
    // Same parameter-only constructor called by the switch setup. Calling the
    // switch setup itself would create an LWE secret key.
    binfhe.GenerateBinFHEContext(STD128, false, kLogLweModulus, 0, GINX, false);
    check_lwe_parameters(binfhe);
    std::cout << "CKKS N=65536 Q=21 P=8 partitions=2; CGGI N=2048 n=1305 q=4096 qKS=2^35 "
                 "baseKS=32 baseG=2^18 digitsG=3 beta=128; no keys generated\n";
}

#include "forward_export.h"
#include "ckks_denominator_control.h"

void run_synthetic(bool debug_opens) {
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
    auto context = make_context();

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
        check_lwe_parameters(*context->GetBinCCForSchemeSwitch());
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
    std::vector<Encrypted> diagnostics;
    const auto result = evaluate(context, input, debug_opens ? &diagnostics : nullptr);
    const auto eval_end = Clock::now();

    std::cout << std::setprecision(17)
              << seconds(setup_begin, setup_end) << ' ' << seconds(eval_begin, eval_end);
    for (const auto duration : result.switch_seconds)
        std::cout << ' ' << duration;
    std::cout << '\n';
    for (const auto& ciphertext : diagnostics)
        print_terminal(context, keys.secretKey, ciphertext);
    print_terminal(context, keys.secretKey, result.normalized);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        if (argc == 3 && mode == "--ckks-denominator-owner")
            denominator_owner(argv[2]);
        else if (argc == 5 && mode == "--ckks-denominator-evaluator")
            return denominator_evaluator(argv[2], argv[3], argv[4]);
        else if (argc == 5 && mode == "--forward-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::Export);
        else if (argc == 5 && mode == "--opaque-branch-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::OpaqueBranch);
        else if (argc == 5 && mode == "--selected-row-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::SelectedRows);
        else if (argc == 5 && mode == "--selected-return-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::SelectedReturn);
        else if (argc == 5 && mode == "--two-sign-return-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::TwoSignReturn);
        else if (argc == 5 && mode == "--rotation-batch-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::RotationBatch);
        else if (argc == 5 && mode == "--full-rotation-batch-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::FullRotationBatch);
        else if (argc == 5 && mode == "--full-rotation-return-client")
            forward_client(argv[2], forward_slot(argv[3]), argv[4], ForwardMode::FullRotationReturn);
        else if (argc == 3 && (mode == "--guarded-owner" || mode == "--guarded-accuracy-owner"))
            guarded_owner(argv[2], mode == "--guarded-accuracy-owner");
        else if (argc == 6 && std::string_view(argv[1]) == "--forward-evaluator")
            forward_evaluator(argv[2], forward_slot(argv[3]), argv[4], argv[5]);
        else if (argc == 2 && std::string_view(argv[1]) == "--parameters-only")
            check_parameters_without_keys();
        else if (argc == 2 && std::string_view(argv[1]) == "--synthetic-terminal-only")
            run_synthetic(false);
        else if (argc == 2 && std::string_view(argv[1]) == "--synthetic-debug-opens")
            run_synthetic(true);
        else
            throw std::runtime_error(
                "usage: pllm_openfhe_rosetta --parameters-only|--synthetic-terminal-only|--synthetic-debug-opens"
                "|--forward-client DIR SLOT BINDING|--opaque-branch-client DIR SLOT BINDING"
                 "|--selected-row-client DIR SLOT BINDING|--selected-return-client DIR SLOT BINDING"
                 "|--two-sign-return-client DIR SLOT BINDING"
                 "|--rotation-batch-client DIR SLOT BINDING"
                  "|--full-rotation-batch-client DIR SLOT BINDING"
                  "|--full-rotation-return-client DIR SLOT BINDING"
                  "|--guarded-owner BINDING"
                  "|--guarded-accuracy-owner BINDING"
                 "|--forward-evaluator DIR SLOT BINDING SOURCE"
                 "|--ckks-denominator-owner DIR|--ckks-denominator-evaluator DIR KEY FAULT");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
