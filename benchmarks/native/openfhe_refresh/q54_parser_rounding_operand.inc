Ciphertext<DCRTPoly> q54_rounding_operand(const CryptoContext<DCRTPoly>& context, const std::string& tag,
                                        unsigned source, unsigned target, unsigned serial) {
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    auto value = synthetic_q54_operand(context, tag, target + 1);
    value->SetNoiseScaleDeg(2);
    value->SetScalingFactor(params->GetScalingFactorRealBig(54 - source));
    for (unsigned c = 0; c < 2; ++c) {
        auto& limbs = value->GetElements()[c].GetAllElements();
        const auto q = limbs[target].GetModulus().ConvertToInt();
        // Opposite sides of the centered rounding boundary. A constant
        // has the same evaluation word at every odd root.
        const auto remainder = q / 2 + c;
        for (unsigned i = 0; i <= target; ++i) {
            const auto word = i == target ? remainder : 17 + 2 * serial + c;
            for (unsigned j = 0; j < composed_ring; ++j)
                limbs[i][j] = NativeInteger(word);
        }
    }
    return value;
}
