// Trusted, generated-only owner pipe. No CKKS bundle or terminal opening.
using GuardedWords = std::array<uint64_t, kForwardDimension + 1>;

std::string guarded_bytes(const GuardedWords& words) {
    std::string bytes(kForwardBytes, '\0');
    for (size_t i = 0; i < words.size(); ++i)
        for (size_t j = 0; j < 8; ++j)
            bytes[8 * i + j] = static_cast<char>(words[i] >> (8 * j));
    return bytes;
}

GuardedWords read_guarded_words() {
    std::array<unsigned char, kForwardBytes> bytes{};
    if (!std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("short guarded frame");
    GuardedWords words{};
    for (size_t i = 0; i < words.size(); ++i) {
        for (size_t j = 0; j < 8; ++j)
            words[i] |= uint64_t(bytes[8 * i + j]) << (8 * j);
        if (words[i] >= kForwardQ)
            throw std::runtime_error("noncanonical guarded frame");
    }
    return words;
}

uint64_t guarded_dot(const GuardedWords& words, const NativeVector& key) {
    uint64_t dot = 0;
    for (size_t i = 0; i < kForwardDimension; ++i) {
        const auto coefficient = key[i].ConvertToInt();
        if (coefficient == 1)
            dot += words[i];
        if (coefficient == kPilotQ - 1)
            dot -= words[i];
    }
    return dot % kForwardQ;
}

void guarded_owner(std::string_view binding, bool diagnostic) {
    if (!forward_hex(binding, 64))
        throw std::runtime_error("invalid guarded run/key binding");
    BinFHEContext binfhe;
    binfhe.GenerateBinFHEContext(STD128, false, kLogLweModulus, 0, GINX, false);
    check_lwe_parameters(binfhe);
    const auto key = binfhe.KeyGen();
    const auto& coefficients = key->GetElement();
    if (ternary_norm(coefficients, kForwardDimension, kPilotQ) > 1000)
        throw std::runtime_error("guarded forward norm refusal");
    constexpr uint64_t nominal = 2944 + 4096 * 17;
    constexpr uint64_t limit = 190;
    DiscreteUniformGeneratorImpl<NativeVector> uniform{NativeInteger(kForwardQ)};
    const auto masks = uniform.GenerateVector(kForwardDimension);
    GuardedWords input{};
    for (size_t i = 0; i < kForwardDimension; ++i)
        input[i] = masks[i].ConvertToInt();
    input.back() = (guarded_dot(input, coefficients) + nominal + limit) % kForwardQ;
    const auto ingress_residual = (input.back() - guarded_dot(input, coefficients) - nominal) % kForwardQ;
    if (ingress_residual > limit && ingress_residual < kForwardQ - limit)
        throw std::runtime_error("guarded ingress phase refusal");
    std::cout << "ready\n" << guarded_bytes(input) << std::flush;
    input.back() = (input.back() + 128) % kForwardQ;

    std::string predecessor(kForwardBytes, '\0');
    for (unsigned epoch = 1; epoch <= 2; ++epoch) {
        const bool terminal = diagnostic && epoch == 2;
        std::string request_id(terminal ? 32 : 0, '\0');
        const auto header = std::string(binding) + (epoch == 1 ? "1f1" : "2f2") +
            predecessor + guarded_bytes(input);
        if (std::cin.get() != 'B')
            throw std::runtime_error("invalid guarded begin opcode");
        expect_guarded_header(header);
        run_opaque_branch(binfhe, key, input, false, true, true, kForwardDimension, true, epoch, header,
                          terminal ? &request_id : nullptr);
        std::cout << "ring retired\n" << std::flush;
        if (std::cin.get() != 'R')
            throw std::runtime_error("invalid guarded return opcode");
        expect_guarded_header(header);
        if (terminal)
            expect_guarded_header(request_id);
        const auto returned = read_guarded_words();
        predecessor = guarded_bytes(returned);
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = (input[i] - returned[i]) % kForwardQ;
        if (terminal) {
            if (std::cin.get() != 'D')
                throw std::runtime_error("invalid guarded diagnostic opcode");
            expect_guarded_header(header);
            expect_guarded_header(request_id);
            if (read_guarded_words() != input)
                throw std::runtime_error("unverified guarded final ciphertext");
        }
    }
    if (std::cin.peek() != EOF)
        throw std::runtime_error("trailing guarded owner input");
    if (!diagnostic) {
        std::cout << guarded_bytes(input);
        return;
    }
    // Derive the exact target from the fixed nominal ingress, independently
    // of both LUT outputs and the observed final phase.
    constexpr uint64_t expected = nominal / kBranchGrid * kBranchGrid;
    const auto phase = (input.back() - guarded_dot(input, coefficients)) % kForwardQ;
    const auto terminal_residual = static_cast<int64_t>((phase + kForwardQ / 2 - expected) % kForwardQ)
        - static_cast<int64_t>(kForwardQ / 2);
    const auto nearest = ((phase + kBranchGrid / 2) / kBranchGrid * kBranchGrid) % kForwardQ;
    if (terminal_residual < -833 || terminal_residual > 833 || nearest != expected)
        throw std::runtime_error("guarded private accuracy refused");
    std::cout << "checked\n";
}
