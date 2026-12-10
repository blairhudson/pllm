// One request per generated client process; validate its frame before any draw.
constexpr size_t kPilotRows = 256;
constexpr uint64_t kPilotQ = 1ULL << 35;

uint64_t pilot_q_to_switch(uint64_t word) {
    // Match pinned RoundqQ operation order, including binary64 half-cells.
    return static_cast<uint64_t>(
        std::floor(0.5 + double(word) * double(kPilotQ) / double(kBranchQ))) % kPilotQ;
}

template <class UInt>
void store_pilot_word(char* bytes, UInt word) {
    for (size_t j = 0; j < sizeof(word); ++j)
        bytes[j] = static_cast<char>((word >> (8 * j)) & 255);
}

void sample_selected_rows(BinFHEContext& binfhe, const LWEPrivateKey& forward_key,
                          const LWEPrivateKey& ring_key,
                          const std::array<uint64_t, kBranchN + 1>& extraction, bool full) {
    const auto& params = binfhe.GetParams()->GetLWEParams();
    const NativeInteger modulus(kPilotQ);
    if (params->GetqKS() != modulus || params->GetBaseKS() != 32 ||
        params->GetDigitCountKS() != 7 || params->GetN() != kBranchN ||
        params->Getn() != kForwardDimension)
        throw std::runtime_error("unexpected pilot switch geometry");
    // An integer half-up implementation yields 17179869184 for this word.
    if (pilot_q_to_switch(9007199254964224ULL) != 17179869185ULL)
        throw std::runtime_error("unexpected pilot binary64 half-cell conversion");

    struct Selection {
        uint32_t coordinate, position, digit, ordinal;
    };
    const size_t limit = full ? kBranchN * 7 : kPilotRows;
    std::vector<Selection> selected;
    selected.reserve(limit);
    for (uint32_t i = 0; i < kBranchN && selected.size() < limit; ++i) {
        const auto converted = pilot_q_to_switch(extraction[i]);
        for (uint32_t digit = 1; digit < 32 && selected.size() < limit; ++digit) {
            for (uint32_t position = 0; position < 7 && selected.size() < limit; ++position) {
                if (((converted >> (5 * position)) & 31) == digit)
                    selected.push_back({i, position, digit, i * 217 + (digit - 1) * 7 + position});
            }
        }
    }
    if (selected.size() < kPilotRows)
        throw std::runtime_error("insufficient selected rows");

    auto target = forward_key->GetElement();
    auto source = ring_key->GetElement();
    target.SwitchModulus(modulus);
    source.SwitchModulus(modulus);
    DiscreteUniformGeneratorImpl<NativeVector> uniform(modulus);
    const auto mu = modulus.ComputeMu();
    std::array<char, 4 + kForwardBytes> record{};
    for (const auto& row : selected) {
        const auto a = uniform.GenerateVector(kForwardDimension);
        auto b = params->GetDggKS().GenerateInteger(modulus).ModAdd(
            source[row.coordinate].ModMul(NativeInteger(uint64_t(row.digit) << (5 * row.position)), modulus),
            modulus);
        for (size_t j = 0; j < kForwardDimension; ++j) {
            b += a[j].ModMulFast(target[j], modulus, mu);
            store_pilot_word(record.data() + 4 + 8 * j, uint64_t(a[j].ConvertToInt()));
        }
        b.ModEq(modulus);
        store_pilot_word(record.data(), row.ordinal);
        store_pilot_word(record.data() + 4 + 8 * kForwardDimension, uint64_t(b.ConvertToInt()));
        std::cout.write(record.data(), record.size());
        if (!std::cout)
            throw std::runtime_error("selected pilot row write failed");
    }
    if (full)
        std::cout << "issued\n";
    std::cout.flush();
    if (!std::cout)
        throw std::runtime_error("selected pilot row flush failed");
}
