// Standalone dense-key CKKS diagnostic. No scheme-switch setup.
constexpr double kDenominatorTolerance = 0x1p-13;
constexpr unsigned kDenominatorOutputLevel = 3;

struct DenominatorMetadataRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void denominator_state(const Context& context, const Encrypted& value, const std::string& tag,
                       unsigned level, unsigned depth, double scale) {
    if (value->GetCryptoContext() != context || value->GetKeyTag() != tag ||
        value->GetSlots() != kSlots || value->GetLevel() != level ||
        value->GetNoiseScaleDeg() != depth || value->GetScalingFactor() != scale ||
        value->GetElements().size() != 2)
        throw DenominatorMetadataRefusal("denominator ciphertext binding or metadata mismatch");
    auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& towers = params->GetElementParams()->GetParams();
    for (const auto& poly : value->GetElements()) {
        if (poly.GetNumOfElements() != towers.size() - level || poly.GetRingDimension() != kDegree)
            throw std::runtime_error("denominator ciphertext geometry mismatch");
        for (size_t i = 0; i < poly.GetNumOfElements(); ++i) {
            if (poly.GetElementAtIndex(i).GetModulus() != towers[i]->GetModulus() ||
                poly.GetElementAtIndex(i).GetRootOfUnity() != towers[i]->GetRootOfUnity())
                throw std::runtime_error("denominator ciphertext tower mismatch");
        }
    }
}

void denominator_owner(const Path& directory) {
    auto context = make_context();
    auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    auto keys = context->KeyGen();
    if (!keys.good())
        throw std::runtime_error("denominator key generation failed");
    context->EvalMultKeyGen(keys.secretKey);
    context->EvalRotateKeyGen(keys.secretKey, {1, 2});
    auto input = context->Encrypt(keys.publicKey,
        context->MakeCKKSPackedPlaintext(std::vector<double>{0., -0.25, -0.5, -0.75}, 1, 0, nullptr, kSlots));
    const auto tag = keys.secretKey->GetKeyTag();
    denominator_state(context, input, tag, 0, 1, params->GetScalingFactorReal(0));
    forward_save(directory / "context", context);
    forward_save(directory / "source", input);
    {
        std::ofstream rotations(directory / "rotations", std::ios::binary);
        std::ofstream multiply(directory / "multiply", std::ios::binary);
        if (!context->SerializeEvalAutomorphismKey(rotations, SerType::BINARY, tag) ||
            !context->SerializeEvalMultKey(multiply, SerType::BINARY, tag))
            throw std::runtime_error("denominator evaluation key write failed");
        rotations.close();
        multiply.close();
        if (!rotations || !multiply)
            throw std::runtime_error("denominator evaluation key close failed");
    }
    CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys();
    CryptoContextImpl<DCRTPoly>::ClearEvalMultKeys();
    input.reset();
    keys.publicKey.reset();
    std::cout << tag << '\n' << std::flush;
    // The trusted launcher sends this only after evaluator exit, result binding,
    // and removal of the source and evaluation bundle. EOF burns the request.
    std::string command;
    if (!std::getline(std::cin, command) || command != "open" || std::cin.peek() != EOF)
        throw std::runtime_error("denominator terminal command refused");
    Encrypted output;
    forward_load(directory / "result", output);
    denominator_state(context, output, tag, kDenominatorOutputLevel, 2,
                      params->GetScalingFactorRealBig(kDenominatorOutputLevel));
    Plaintext decoded;
    if (!context->Decrypt(keys.secretKey, output, &decoded).isValid)
        throw std::runtime_error("denominator private diagnostic failed");
    decoded->SetLength(kSlots);
    const auto values = decoded->GetRealPackedValue();
    if (values.size() != kSlots)
        throw std::runtime_error("denominator private diagnostic failed");
    for (size_t lane = 0; lane < kSlots; ++lane) {
        const double expected = lane == 0 ? 11705.0 / 4096 : 0.;
        if (!std::isfinite(values[lane]) || std::abs(values[lane] - expected) > kDenominatorTolerance)
            throw std::runtime_error("denominator private diagnostic failed");
    }
    // Successful process exit is the private fixed status.
}

int denominator_evaluator(const Path& directory, const std::string& tag, const std::string& fault) {
    if (fault != "none" && fault != "level" && fault != "key" && fault != "scale" && fault != "slots")
        throw std::runtime_error("invalid denominator evaluator arm");
    Context context;
    Encrypted input;
    forward_load(directory / "context", context);
    forward_load(directory / "source", input);
    auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!params || params->GetScalingTechnique() != FLEXIBLEAUTO || params->GetCompositeDegree() != 1 ||
        params->GetSecretKeyDist() != UNIFORM_TERNARY || params->GetKeySwitchTechnique() != HYBRID ||
        params->GetBatchSize() != kSlots || !params->GetParamsP() ||
        params->GetElementParams()->GetParams().size() != 21 || context->GetRingDimension() != kDegree ||
        params->GetParamsP()->GetParams().size() != 8 || params->GetNumPartQ() != 2)
        throw std::runtime_error("denominator context refused");
    denominator_state(context, input, tag, 0, 1, params->GetScalingFactorReal(0));
    {
        std::ifstream rotations(directory / "rotations", std::ios::binary);
        std::ifstream multiply(directory / "multiply", std::ios::binary);
        if (!rotations || !multiply ||
            !context->DeserializeEvalAutomorphismKey(rotations, SerType::BINARY) ||
            !context->DeserializeEvalMultKey(multiply, SerType::BINARY))
            throw std::runtime_error("denominator evaluation key read failed");
    }
    // Horner form in s, not t=-4s: one scalar multiply, two ciphertext
    // products. FLEXIBLEAUTO consumes one tower before each ct product.
    auto weights = context->EvalAdd(context->EvalMult(input, 1376.0 / (3 * 4096)), 1944.0 / 4096);
    weights = context->EvalAdd(context->EvalMult(weights, input), 12244.0 / (3 * 4096));
    weights = context->EvalAdd(context->EvalMult(weights, input), 1.0);
    if (weights->GetLevel() != 2 || weights->GetNoiseScaleDeg() != 2)
        throw std::runtime_error("denominator Horner schedule mismatch");
    auto sum = sum_slots(context, weights);
    auto mask = context->MakeCKKSPackedPlaintext(std::vector<double>{1., 0., 0., 0.}, 1,
                                                kDenominatorOutputLevel, nullptr, kSlots);
    auto result = context->EvalMult(sum, mask);
    const auto scale = params->GetScalingFactorRealBig(kDenominatorOutputLevel);
    denominator_state(context, result, tag, kDenominatorOutputLevel, 2, scale);
    if (fault == "level")
        result->SetLevel(2);
    if (fault == "key")
        result->SetKeyTag("wrong");
    if (fault == "scale")
        result->SetScalingFactor(1);
    if (fault == "slots")
        result->SetSlots(2);
    try {
        denominator_state(context, result, tag, kDenominatorOutputLevel, 2, scale);
    } catch (const DenominatorMetadataRefusal&) {
        if (fault != "none")
            return 42;  // Refused the injected final metadata, before serialization.
        throw;
    }
    if (fault != "none")
        throw std::runtime_error("denominator injected fault unexpectedly survived");
    forward_save(directory / "result", result);
    return 0;
}
