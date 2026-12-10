// Included inside the standalone denominator probe's private namespace.
constexpr uint64_t kForwardQ = 1ULL << kLogLweModulus;
constexpr size_t kForwardDimension = 1305;
constexpr size_t kForwardBytes = (kForwardDimension + 1) * 8;
constexpr double kForwardScale = kSignGain / (kForwardQ / 256);
static_assert(kForwardScale == 1.0 / 4096);
constexpr std::string_view kForwardSchema = "pllm/openfhe-1.6.1/rosetta-forward-q25/v1";

using Path = std::filesystem::path;

unsigned forward_slot(std::string_view slot) {
    if (slot.size() != 1 || slot.front() < '0' || slot.front() >= '0' + kSlots)
        throw std::runtime_error("invalid forward slot");
    return slot.front() - '0';
}

bool forward_hex(std::string_view word, size_t length) {
    return word.size() == length && word.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

std::string forward_header(unsigned slot, std::string_view binding, std::string_view source) {
    // Binding is the one-use epoch nonce followed by the client-assigned LWE key ID.
    if (!forward_hex(binding, 64) || !forward_hex(source, 64))
        throw std::runtime_error("invalid forward binding");
    return std::string(kForwardSchema) + " " + std::to_string(slot) + " " +
           std::string(binding) + " " + std::string(source) + "\n";
}

template <class Value>
void forward_save(const Path& path, const Value& value) {
    if (!Serial::SerializeToFile(path.string(), value, SerType::BINARY))
        throw std::runtime_error("forward bundle write failed: " + path.filename().string());
}

template <class Value>
void forward_load(const Path& path, Value& value) {
    if (!Serial::DeserializeFromFile(path.string(), value, SerType::BINARY) || !value)
        throw std::runtime_error("forward bundle read failed: " + path.filename().string());
}

#include "opaque_branch.h"
#include "guarded_owner.h"

enum class ForwardMode {
    Export, OpaqueBranch, SelectedRows, SelectedReturn, TwoSignReturn, RotationBatch, FullRotationBatch,
    FullRotationReturn
};

void forward_client(const Path& directory, unsigned slot, std::string_view binding, ForwardMode mode) {
    const bool two_sign = mode == ForwardMode::TwoSignReturn;
    const bool opaque_return = mode == ForwardMode::FullRotationReturn;
    const bool full = mode == ForwardMode::SelectedReturn || two_sign || opaque_return;
    const size_t batch_coordinates = (mode == ForwardMode::FullRotationBatch || opaque_return) ? kForwardDimension :
        mode == ForwardMode::RotationBatch ? 32 : 0;
    if ((full || batch_coordinates) && slot != 1)
        throw std::runtime_error("selected return requires slot 1");
    const bool opaque_branch = mode != ForwardMode::Export;
    if (!forward_hex(binding, 64))
        throw std::runtime_error("invalid forward binding");
    auto context = make_context();
    SchSwchParams config;
    config.SetSecurityLevelCKKS(HEStd_128_classic);
    config.SetSecurityLevelFHEW(STD128);
    config.SetCtxtModSizeFHEWIntermedSwch(27);
    config.SetCtxtModSizeFHEWLargePrec(kLogLweModulus);
    config.SetNumSlotsCKKS(kSlots);
    config.SetNumValues(kSlots);
    config.SetUseDynamicModeFHEW(false);
    auto keys = context->KeyGen();
    auto secret = context->EvalCKKStoFHEWSetup(config);
    auto binfhe = context->GetBinCCForSchemeSwitch();
    check_lwe_parameters(*binfhe);
    context->EvalCKKStoFHEWKeyGen(keys, secret);

    // All values are generated, maximum shifted, and exactly representable.
    const std::vector<double> weights{1.0, 0.5, 0.5, 0.25};
    auto input = context->Encrypt(keys.publicKey, context->MakeCKKSPackedPlaintext(weights, 1, 0, nullptr, kSlots));
    forward_save(directory / "context", context);
    forward_save(directory / "binfhe", binfhe);
    forward_save(directory / "source", input);
    {
        std::ofstream rotations(directory / "rotations", std::ios::binary);
        if (!rotations || !context->SerializeEvalAutomorphismKey(rotations, SerType::BINARY, keys.secretKey->GetKeyTag()))
            throw std::runtime_error("forward automorphism key write failed");
        rotations.close();
        if (!rotations)
            throw std::runtime_error("forward automorphism key close failed");
    }
    // FLEXIBLEAUTO's scale adjustment in this forward path multiplies by
    // a scalar. Retire all setup eval keys and CKKS objects before the peer runs.
    CryptoContextImpl<DCRTPoly>::ClearEvalAutomorphismKeys();
    CryptoContextImpl<DCRTPoly>::ClearEvalMultKeys();
    input.reset();
    keys.publicKey.reset();
    keys.secretKey.reset();
    if (!opaque_branch)
        binfhe.reset();
    context.reset();
    CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
    std::cout << "ready\n" << std::flush;

    std::array<char, 65> source{};
    std::cin.read(source.data(), source.size());
    if (!std::cin || source.back() != '\n')
        throw std::runtime_error("invalid forward source commitment");
    const auto expected = forward_header(slot, binding, std::string_view(source.data(), source.size() - 1));
    std::string header(expected.size(), '\0');
    std::cin.read(header.data(), header.size());
    if (!std::cin || header != expected)
        throw std::runtime_error("forward descriptor mismatch");
    std::array<unsigned char, kForwardBytes> body{};
    if (!std::cin.read(reinterpret_cast<char*>(body.data()), body.size()) ||
        (!opaque_branch && std::cin.get() != EOF))
        throw std::runtime_error("wrong forward payload length");

    std::array<uint64_t, kForwardDimension + 1> words{};
    for (size_t i = 0; i < words.size(); ++i) {
        for (size_t j = 0; j < 8; ++j)
            words[i] |= uint64_t(body[i * 8 + j]) << (8 * j);
        if (words[i] >= kForwardQ)
            throw std::runtime_error("noncanonical forward word");
    }
    const auto& s = secret->GetElement();
    constexpr uint64_t kSwitchQ = 1ULL << 35;
    if (s.GetLength() != kForwardDimension || s.GetModulus().ConvertToInt() != kSwitchQ)
        throw std::runtime_error("unexpected forward secret geometry");
    if (opaque_branch) {
        run_opaque_branch(*binfhe, secret, words,
                          mode == ForwardMode::SelectedRows, full, two_sign, batch_coordinates, opaque_return);
        return;
    }
    int64_t phase = words.back();
    for (size_t i = 0; i < kForwardDimension; ++i) {
        const auto coefficient = s[i].ConvertToInt();
        if (coefficient != 0 && coefficient != 1 && coefficient != kSwitchQ - 1)
            throw std::runtime_error("non-ternary forward secret");
        phase -= int64_t(words[i]) * (coefficient == kSwitchQ - 1 ? -1 : int64_t(coefficient));
    }
    std::cout << (uint64_t(phase) & (kForwardQ - 1)) << '\n';
}

void forward_evaluator(const Path& directory, unsigned slot, std::string_view binding, std::string_view source) {
    const auto header = forward_header(slot, binding, source);
    Context context;
    std::shared_ptr<BinFHEContext> binfhe;
    Encrypted input;
    forward_load(directory / "context", context);
    forward_load(directory / "binfhe", binfhe);
    check_lwe_parameters(*binfhe);
    context->SetBinCCForSchemeSwitch(binfhe);
    std::ifstream rotations(directory / "rotations", std::ios::binary);
    if (!rotations || !context->DeserializeEvalAutomorphismKey(rotations, SerType::BINARY))
        throw std::runtime_error("forward automorphism key read failed");
    rotations.close();
    forward_load(directory / "source", input);
    context->EvalCKKStoFHEWPrecompute(kForwardScale);
    const auto difference = threshold_difference(context, sum_slots(context, input));
    const auto samples = context->EvalCKKStoFHEW(difference, kSlots);
    if (samples.size() != kSlots)
        throw std::runtime_error("unexpected forward slot count");
    const auto& sample = samples.at(slot);
    if (!sample || sample->GetModulus().ConvertToInt() != kForwardQ ||
        sample->GetA().GetLength() != kForwardDimension)
        throw std::runtime_error("unexpected forward sample geometry");

    std::array<char, kForwardBytes> body{};
    for (size_t i = 0; i <= kForwardDimension; ++i) {
        const auto word = (i == kForwardDimension ? sample->GetB() : sample->GetA()[i]).ConvertToInt();
        if (word >= kForwardQ)
            throw std::runtime_error("noncanonical exported word");
        for (size_t j = 0; j < 8; ++j)
            body[i * 8 + j] = static_cast<char>((word >> (8 * j)) & 255);
    }
    std::cout.write(header.data(), header.size());
    std::cout.write(body.data(), body.size());
    if (!std::cout)
        throw std::runtime_error("forward frame write failed");
}
