#include "eval_key_ingress.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace lbcrypto;
using Context = pllm::openfhe::Q54CiphertextCustody::Context;

void require_empty_key_registries() {
    if (!Context::element_type::GetAllEvalAutomorphismKeys().empty() ||
        !Context::element_type::GetAllEvalMultKeys().empty()) {
        throw std::runtime_error("Q54 generated custody check populated evaluation keys");
    }
}

Context make_context() {
    // Same public parameters as provider_probe.cpp's Q54 continuation profile.
    // No feature enablement, bootstrap setup, key generation or encryption.
    CCParams<CryptoContextCKKSRNS> params;
    params.SetRingDim(131072);
    params.SetBatchSize(4096);
    params.SetMultiplicativeDepth(53);
    params.SetFirstModSize(60);
    params.SetScalingModSize(42);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    params.SetKeySwitchTechnique(HYBRID);
    params.SetNumLargeDigits(2);
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetSecretKeyDist(UNIFORM_TERNARY);
    auto context = GenCryptoContext(params);
    const auto crypto = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!crypto || context->GetRingDimension() != 131072 || crypto->GetBatchSize() != 4096 ||
        crypto->GetNumPartQ() != 2 || crypto->GetElementParams()->GetParams().size() != 54 ||
        crypto->GetParamsQP()->GetParams().size() != 74) {
        throw std::runtime_error("generated Q54 custody context differs");
    }
    return context;
}

}  // namespace

int main(int argc, char** argv) {
    constexpr std::string_view selector = "check_q54_ciphertext_custody";
    if (argc != 2 || std::string_view(argv[1]) != selector) {
        std::cerr << "usage: q54-custody " << selector << '\n';
        return 2;
    }
    try {
        std::cerr << "Q54 custody: generated N131072 Q54 QP74, no keys or checkpoint\n";
        require_empty_key_registries();
        {
            const auto context = make_context();
            pllm::openfhe::check_q54_ciphertext_custody(context, "0123456789abcdef0123456789abcdef");
        }
        require_empty_key_registries();
        CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
        std::cout << "PASS check_q54_ciphertext_custody\n";
        return 0;
    } catch (const std::exception& error) {
        CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
        std::cerr << "FAIL check_q54_ciphertext_custody: " << error.what() << '\n';
        return 1;
    }
}
