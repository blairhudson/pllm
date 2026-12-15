// Standalone fixture for the generated K4 PRE64 provider wire. Decoding
// retains only public inputs for the RMS rounding and allocation checks.
constexpr char q54_k4_sealed_manifest[] = "pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-sealed/v1";
constexpr std::size_t q54_k4_sealed_bytes = 107290886;
constexpr char q54_k4_sealed_pin[] = "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c";
constexpr char q54_k4_sealed_operand[] =
    "\x98\x77\x7c\x56\x8b\x7c\x45\x91\xdd\x09\x6c\xb4\x46\xe9\x14\x6e"
    "\xce\x01\x73\x6c\x30\x1d\xab\xca\x83\x29\x97\x7e\x03\xda\x3e\x41";
constexpr auto q54_k4_output_width = q54_block.heads * PackedBlock::width;
constexpr std::size_t q54_k4_output_bytes = q54_k4_output_width * q54_k4_output_width * sizeof(double);
constexpr char q54_k4_output_pin[] = "d14c7b812aeb8f24fb0328159b2192f7ffb8b14c0cfb30d0817f3c5c333852cf";
constexpr std::size_t q54_k4_tail_bytes = 3640018;
constexpr char q54_k4_tail_pin[] = "c9762290c2c7d11c16899e3fba3135fcefd1faa5c35b2cb02b8c54ad9b1c2c79";

// C++17 istringstream would copy the entire verified 107 MB wire.
class Q54K4SealedBuffer : public std::streambuf {
public:
    explicit Q54K4SealedBuffer(std::string& bytes) {
        setg(bytes.data(), bytes.data(), bytes.data() + bytes.size());
    }
};

std::string read_q54_k4_pinned_slice(std::istream& wire, std::size_t size, const char* pin, const char* error) {
    std::string bytes(size, '\0');
    require(static_cast<bool>(wire.read(bytes.data(), bytes.size())) && generated_digest(bytes) == pin, error);
    return bytes;
}

struct Q54K4RmsInputs {
    PackedPlan norm;
    std::vector<double> diagonals;
};

auto decode_q54_k4_sealed_fixture(std::istream& wire, const CryptoContext<DCRTPoly>& context) {
    char manifest[sizeof(q54_k4_sealed_manifest)]{};
    require(static_cast<bool>(wire.read(manifest, sizeof(manifest))) &&
                std::memcmp(manifest, q54_k4_sealed_manifest, sizeof(manifest)) == 0,
            "wrong sealed K4 Q54 manifest");
    for (const auto word : {uint32_t{q54_source_towers}, uint32_t{q54_skip_towers},
                            continuation_extra_tower_profile.scale_modulus, 0U}) {
        require(read_u16(wire) == word, "wrong sealed K4 Q54 profile");
    }
    char operand[sizeof(q54_k4_sealed_operand) - 1]{};
    require(static_cast<bool>(wire.read(operand, sizeof(operand))) &&
                std::memcmp(operand, q54_k4_sealed_operand, sizeof(operand)) == 0,
            "wrong sealed K4 Q54 operand binding");

    std::array<Q54K4RmsInputs, two_decode_phases> inputs;
    Q54RefinedRmsAlignments first{};
    for (uint16_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto [rows, prefix, append] = q54_phase_shape(phase);
        require(read_u16(wire) == phase && read_u16(wire) == rows && read_u16(wire) == prefix &&
                    read_u16(wire) == append, "wrong sealed K4 Q54 phase or append");
        for (uint16_t pos = append; pos < prefix; ++pos) {
            require(read_u16(wire) == pos, "wrong sealed K4 Q54 position");
        }
        for (const auto towers : {uint32_t{q54_norm_towers}, uint32_t{q54_qkv_towers}, q54_block.score_towers(),
                                  q54_block.value_towers(), q54_block.residual_towers() + 1,
                                  q54_block.residual_towers()}) {
            require(read_u16(wire) == towers, "wrong sealed K4 Q54 tower cut");
        }
        {
            const auto rms = read_q54_k4_pinned_slice(wire, q54_refined_k4.rms_bytes, q54_refined_k4.rms_pins.at(phase),
                                                      "wrong sealed K4 Q54 RMS slice");
            Q54RefinedRmsAlignments events{};
            auto& norm = inputs[phase].norm;
            norm = read_q54_refined_program(rms, context, q54_refined_k4, true, &events);
            check_q54_k4_rms_payload(norm, phase);  // Includes the shared gamma pin.
            if (phase == 0) {
                first = events;
            } else {
                require(events == first, "wrong sealed K4 Q54 cross-phase RMS alignments");
            }
        }
        {
            auto dense = read_unary_dense(wire, rows);
            const auto digest = q54_rms::detail::digest(dense.diagonals.data(), dense.diagonals.size() * sizeof(double));
            require(q54_rms::detail::matches(digest, q54_rms::detail::diagonal_pins.at(phase)),
                    "wrong sealed K4 Q54 diagonal pin");
            inputs[phase].diagonals = std::move(dense.diagonals);
        }
        const auto attention = read_q54_k4_pinned_slice(wire, q54_refined_attention_bytes,
            q54_refined_attention_pins.at(phase), "wrong sealed K4 Q54 attention slice");
        read_q54_refined_program(attention, context, q54_refined_k4, false);
    }

    constexpr auto mode = UnaryMode::Continuation;
    const auto indices = operator_indices(context, refresh_slots, false, 0, mode);
    {
        std::istringstream output(read_q54_k4_pinned_slice(wire, q54_k4_output_bytes, q54_k4_output_pin,
                                  "wrong sealed K4 Q54 output projection"), std::ios::binary);
        read_block_diagonals(output, q54_k4_output_width, context, indices);
        pllm::openfhe::require_end_of_key_stream(output);
    }
    std::istringstream tail(read_q54_k4_pinned_slice(wire, q54_k4_tail_bytes, q54_k4_tail_pin,
                           "wrong sealed K4 Q54 PRE64 tail"), std::ios::binary);
    std::vector<PackedPlan> post_norm;
    PackedPlan silu;
    MlpDiagonals mlp;
    read_leveled_tail(tail, context, indices, two_decode_phases, mode, post_norm, silu, mlp, 114, true);
    pllm::openfhe::require_end_of_key_stream(tail);
    pllm::openfhe::require_end_of_key_stream(wire);
    return inputs;
}

std::string read_q54_k4_sealed_wire(std::istream& file, const CryptoContext<DCRTPoly>& context) {
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto p = params->GetParamsP();
    require(context->GetRingDimension() == composed_ring && params->GetBatchSize() == refresh_slots &&
                params->GetScalingTechnique() == FLEXIBLEAUTO && params->GetCompositeDegree() == 1 &&
                params->GetKeySwitchTechnique() == HYBRID && params->GetCKKSDataType() == REAL &&
                params->GetStdLevel() == HEStd_128_classic && params->GetSecretKeyDist() == UNIFORM_TERNARY &&
                params->GetPlaintextModulus() == 42 && q.size() == q54_source_towers &&
                p && p->GetParams().size() == 20 &&
                generated_digest(q54_basis_words(q) + q54_basis_words(p->GetParams())) == q54_ordered_basis_digest,
            "wrong sealed K4 Q54 context or ordered basis");
    check_continuation_scales(context, 42);
    check_no_keys(context);

    return read_generated_payload(file, q54_k4_sealed_bytes, q54_k4_sealed_pin,
                                  "generated sealed K4 Q54 provider plan pin differs");
}

auto read_q54_k4_rms_inputs(const char* path, const CryptoContext<DCRTPoly>& context) {
    auto file = open_fixture(path);
    auto bytes = read_q54_k4_sealed_wire(file, context);
    Q54K4SealedBuffer buffer(bytes);
    std::istream wire(&buffer);
    return decode_q54_k4_sealed_fixture(wire, context);
}

void check_q54_k4_sealed_parser(const char* path, const CryptoContext<DCRTPoly>& context) {
    auto file = open_fixture(path);
    auto bytes = read_q54_k4_sealed_wire(file, context);
    const auto decode = [&] {
        Q54K4SealedBuffer buffer(bytes);
        std::istream wire(&buffer);
        decode_q54_k4_sealed_fixture(wire, context);
    };
    decode();
    check_no_keys(context);

    const auto reject_pin = [&] {
        Q54K4SealedBuffer buffer(bytes);
        std::istream wire(&buffer);
        expect_refusal(context, "generated sealed K4 Q54 provider plan pin differs",
                       [&] { read_q54_k4_sealed_wire(wire, context); });
    };
    constexpr auto header = sizeof(q54_k4_sealed_manifest);
    constexpr auto phase = header + (4 * sizeof(uint16_t)) + sizeof(q54_k4_sealed_operand) - 1;
    constexpr auto rms = phase + (4 + q54_phase_shape(0).rows + 6) * sizeof(uint16_t);
    constexpr auto qkv = rms + q54_refined_k4.rms_bytes;
    constexpr auto attention = qkv + unary_dense_tiles *
        (unary_dense_width * unary_dense_width * q54_phase_shape(0).rows + refresh_slots) * sizeof(double);
    const auto flip = [&](std::size_t offset, const char* diagnostic) {
        bytes.at(offset) ^= 1;
        expect_refusal(context, diagnostic, decode);
        bytes.at(offset) ^= 1;
    };
    bytes.back() ^= 1;
    reject_pin();
    bytes.back() ^= 1;
    const auto last = bytes.back();
    bytes.pop_back();
    reject_pin();
    expect_refusal(context, "wrong sealed K4 Q54 PRE64 tail", decode);
    bytes.push_back(last);
    bytes.push_back('\0');
    reject_pin();
    expect_refusal(context, "evaluation key record did not end at the expected length", decode);
    bytes.pop_back();

    // Inner negatives bypass the immutable whole-plan pin to isolate checks.
    flip(header, "wrong sealed K4 Q54 profile");
    flip(header + 4 * sizeof(uint16_t), "wrong sealed K4 Q54 operand binding");
    flip(phase + 3 * sizeof(uint16_t), "wrong sealed K4 Q54 phase or append");
    flip(phase + 4 * sizeof(uint16_t), "wrong sealed K4 Q54 position");
    flip(rms - sizeof(uint16_t), "wrong sealed K4 Q54 tower cut");
    flip(qkv - sizeof(double), "wrong sealed K4 Q54 RMS slice");
    flip(qkv, "wrong sealed K4 Q54 diagonal pin");
    flip(attention, "wrong sealed K4 Q54 attention slice");
    flip(bytes.size() - q54_k4_tail_bytes - q54_k4_output_bytes, "wrong sealed K4 Q54 output projection");

    const auto rms_wire = bytes.substr(rms, q54_refined_k4.rms_bytes);
    expect_refusal(context, "generated packed operation count differs", [&] {
        read_q54_refined_program(rms_wire, context, q54_refined_k1, true);
    });
    auto wrong_gamma = read_q54_refined_program(rms_wire, context, q54_refined_k4, true);
    wrong_gamma.steps.back().coefficients.front() += 0.125;
    expect_refusal(context, "wrong generated K4 input RMS gamma payload", [&] {
        check_q54_k4_rms_payload(wrong_gamma, 0);
    });
    for (const std::string_view manifest : {"pllm/ckks-fixed-continuation-pre64-sealed/v1",
                                           "pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-clear/v1",
                                           "pllm/ckks-fixed-continuation-pre64-refined-rms-k4-descriptor-clear/v1",
                                           q54_refined_k4_manifest}) {
        std::string wrong(manifest);
        wrong.resize(header, '\0');
        std::istringstream wire(wrong, std::ios::binary);
        expect_refusal(context, "wrong sealed K4 Q54 manifest", [&] { decode_q54_k4_sealed_fixture(wire, context); });
    }
    Q54K4SealedBuffer buffer(bytes);
    std::istream legacy(&buffer);
    expect_refusal(context, "generated Q54 provider plan pin differs", [&] { read_generated_q54_plan(legacy, context); });
}
