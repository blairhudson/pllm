// Generated-only opaque accumulator and selected return controls.
constexpr size_t kBranchN = 2048;
constexpr uint64_t kBranchQ = 18014398509404161;
constexpr uint64_t kBranchGrid = 2 * kBranchN;
constexpr int64_t kBranchNoiseLimit = 1LL << 37;

#include "selected_rows.h"

template <class Poly>
void write_branch_poly(const Poly& poly) {
    std::array<char, kBranchN * 8> bytes{};
    for (size_t i = 0; i < kBranchN; ++i) {
        const auto word = poly[i].ConvertToInt();
        for (size_t j = 0; j < 8; ++j)
            bytes[8 * i + j] = static_cast<char>((word >> (8 * j)) & 255);
    }
    std::cout.write(bytes.data(), bytes.size());
}

uint64_t branch_lut(uint64_t index) {
    const auto value = index < kBranchN ? kForwardQ - kBranchGrid / 4 : kBranchGrid / 4;
    return (kBranchQ / kForwardQ) * value;
}

uint64_t guarded_lut(uint64_t index, unsigned epoch) {
    const auto i = static_cast<int64_t>(index);
    const int64_t value = epoch == 1 ? (i < 2048 ? -1024 : 1024) :
        (i < 1024 ? -2048 - i : i < 3072 ? i : 2048 - i);
    const auto scaled = value * static_cast<int64_t>(kBranchQ / kForwardQ);
    return scaled < 0 ? kBranchQ - static_cast<uint64_t>(-scaled) : static_cast<uint64_t>(scaled);
}

size_t ternary_norm(const NativeVector& key, size_t width, uint64_t modulus) {
    if (key.GetLength() != width || key.GetModulus().ConvertToInt() != modulus)
        throw std::runtime_error("unexpected guarded key geometry");
    size_t norm = 0;
    for (size_t i = 0; i < width; ++i) {
        const auto word = key[i].ConvertToInt();
        if (word != 0 && word != 1 && word != modulus - 1)
            throw std::runtime_error("non-ternary guarded key");
        norm += word != 0;
    }
    return norm;
}

void expect_guarded_header(const std::string& header) {
    std::string received(header.size(), '\0');
    if (!std::cin.read(received.data(), received.size()) || received != header)
        throw std::runtime_error("guarded epoch binding mismatch");
}

void run_opaque_branch(BinFHEContext& binfhe, const LWEPrivateKey& forward_key,
                       const std::array<uint64_t, kForwardDimension + 1>& words,
                       bool pilot, bool full, bool two_sign, size_t batch_coordinates, bool opaque_return,
                       unsigned guarded_epoch = 0, const std::string& epoch_header = {},
                       std::string* diagnostic_request = nullptr) {
    const bool batch = batch_coordinates != 0;
    const size_t coordinates = batch ? batch_coordinates : 1;
    const auto& forward_secret = forward_key->GetElement();
    for (size_t i = 0; i < coordinates; ++i) {
        const auto coefficient = forward_secret[i].ConvertToInt();
        if (coefficient != 0 && coefficient != 1 && coefficient != kPilotQ - 1)
            throw std::runtime_error("invalid opaque branch key geometry");
    }
    const auto projected_mask = words[0] % kBranchGrid;
    const auto projected_body = (words.back() + (guarded_epoch ? 0 : 128)) % kBranchGrid;
    if (!batch && !projected_mask)
        throw std::runtime_error("zero opaque branch shift");
    const auto& ring = binfhe.GetParams()->GetRingGSWParams();
    if (ring->GetQ().ConvertToInt() != kBranchQ || ring->GetN() != kBranchN ||
        ring->GetBaseGParams(0).baseG != (1U << 18) || ring->GetBaseGParams(0).digitsG != 3)
        throw std::runtime_error("unexpected opaque ring geometry");
    const auto& params = ring->GetPolyParams();
    const auto secret = binfhe.KeyGenN();
    if (guarded_epoch && ternary_norm(secret->GetElement(), kBranchN, kBranchQ) > 1500)
        throw std::runtime_error("guarded ring norm refusal");
    NativePoly key(params);
    key.SetValues(secret->GetElement(), Format::COEFFICIENT);
    key.SetFormat(Format::EVALUATION);
    {
        DiscreteUniformGeneratorImpl<NativeVector> uniform;
        NativePoly a(uniform, params, Format::COEFFICIENT);
        NativePoly b(ring->GetDgg(), params, Format::COEFFICIENT);
        auto product = a;
        product.SetFormat(Format::EVALUATION);
        product *= key;
        product.SetFormat(Format::COEFFICIENT);
        b += product;
        for (size_t i = 0; i < kBranchN; ++i) {
            const auto index = (kBranchGrid + projected_body - i) % kBranchGrid;
            b[i].ModAddFastEq(guarded_epoch ? guarded_lut(index, guarded_epoch) : branch_lut(index), kBranchQ);
        }
        write_branch_poly(a);
        write_branch_poly(b);
    }
    std::chrono::steady_clock::duration sampling{};
    const auto write_indicator = [&](bool bit) {
        const auto start = std::chrono::steady_clock::now();
        auto rows = RGSWEncrypt(ring, params, key, ring->GetDgg(), 0,
                                GadgetMonomial{0, bit ? GadgetTerm::ADD : GadgetTerm::NONE});
        sampling += std::chrono::steady_clock::now() - start;
        if (rows.size() != 4)
            throw std::runtime_error("wrong opaque branch row count");
        for (auto& row : rows) {
            for (auto& poly : row) {
                poly.SetFormat(Format::COEFFICIENT);
                write_branch_poly(poly);
            }
        }
    };
    for (size_t i = 0; i < coordinates; ++i) {
        const auto coefficient = forward_secret[i].ConvertToInt();
        write_indicator(coefficient == 1);
        if (two_sign || batch)
            write_indicator(coefficient == kPilotQ - 1);
    }
    if (batch) {
        const auto elapsed = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(sampling).count());
        for (size_t i = 0; i < 8; ++i)
            std::cout.put(static_cast<char>((elapsed >> (8 * i)) & 255));
    }
    std::cout.flush();
    if (!std::cout)
        throw std::runtime_error("opaque branch write failed");
    if (batch && !opaque_return) {
        if (std::cin.peek() != EOF)
            throw std::runtime_error("rotation batch does not accept terminal frames");
        return;
    }

    // One exact extraction from the trusted launcher. Selected modes
    // never open it. Full mode uses a distinct request opcode and keeps the
    // pipe open for at most one fixed-size terminal frame.
    std::array<unsigned char, (kBranchN + 1) * 8> bytes{};
    if (std::cin.peek() == EOF)
        return;
    if (full && std::cin.get() != 'I')
        throw std::runtime_error("invalid selected issuance opcode");
    if (guarded_epoch)
        expect_guarded_header(epoch_header);
    if (diagnostic_request && !std::cin.read(diagnostic_request->data(), diagnostic_request->size()))
        throw std::runtime_error("short guarded diagnostic request");
    if (!std::cin.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
        std::cin.get() != (full ? '\n' : EOF))
        throw std::runtime_error("invalid opaque terminal length");
    std::array<uint64_t, kBranchN + 1> extraction{};
    for (size_t i = 0; i <= kBranchN; ++i) {
        uint64_t word = 0;
        for (size_t j = 0; j < 8; ++j)
            word |= uint64_t(bytes[i * 8 + j]) << (8 * j);
        if (word >= kBranchQ)
            throw std::runtime_error("noncanonical opaque terminal word");
        extraction[i] = word;
    }
    if (opaque_return) {
        sample_selected_rows(binfhe, forward_key, secret, extraction, true);
        if (!guarded_epoch && std::cin.peek() != EOF)
            throw std::runtime_error("opaque full return does not accept terminal frames");
        return;
    }
    const auto coefficient = forward_secret[0].ConvertToInt();
    const auto offset = coefficient == 1 ? projected_mask :
        (two_sign && coefficient == kPilotQ - 1 ? kBranchGrid - projected_mask : 0);
    const auto index = (kBranchGrid + projected_body - offset % kBranchN) % kBranchGrid;
    const auto value = branch_lut(index);
    const auto ideal = offset < kBranchN ? value : kBranchQ - value;
    if (pilot || full)
        sample_selected_rows(binfhe, forward_key, secret, extraction, full);
    if (pilot)
        return;
    if (full) {
        if (std::cin.peek() == EOF)
            return;
        std::array<unsigned char, kForwardBytes> terminal{};
        if (std::cin.get() != 'T' ||
            !std::cin.read(reinterpret_cast<char*>(terminal.data()), terminal.size()) ||
            std::cin.get() != EOF)
            throw std::runtime_error("invalid selected terminal frame");
        const NativeInteger modulus(kForwardQ);
        auto target = forward_key->GetElement();
        target.SwitchModulus(modulus);
        NativeInteger phase(0), product(0);
        for (size_t i = 0; i <= kForwardDimension; ++i) {
            uint64_t word = 0;
            for (size_t j = 0; j < 8; ++j)
                word |= uint64_t(terminal[8 * i + j]) << (8 * j);
            if (word >= kForwardQ)
                throw std::runtime_error("noncanonical selected terminal word");
            if (i < kForwardDimension)
                product.ModAddFastEq(NativeInteger(word).ModMul(target[i], modulus), modulus);
            else
                phase = word;
        }
        // Compute exact half-up without overflowing the 64-bit ring word.
        const auto scaled = static_cast<unsigned __int128>(ideal) * kForwardQ;
        const NativeInteger expected(static_cast<uint64_t>((scaled + kBranchQ / 2) / kBranchQ) % kForwardQ);
        const auto residual = phase.ModSub(product, modulus).ModSub(expected, modulus).ConvertToInt();
        constexpr uint64_t noise_limit = 2048;
        if (residual > noise_limit && residual < kForwardQ - noise_limit)
            throw std::runtime_error("selected return exceeded private noise bound");
        std::cout << "checked\n";
        return;
    }
    const NativeInteger modulus(kBranchQ);
    NativeInteger product(0), terminal(extraction.back());
    for (size_t i = 0; i < kBranchN; ++i)
        product.ModAddFastEq(NativeInteger(extraction[i]).ModMul(secret->GetElement()[i], modulus), modulus);
    const auto residual = terminal.ModSub(product, modulus).ModSub(ideal, modulus).ConvertToInt();
    if (residual > kBranchNoiseLimit && residual < kBranchQ - kBranchNoiseLimit)
        throw std::runtime_error("opaque branch exceeded private noise bound");
    std::cout << "checked\n";
}
