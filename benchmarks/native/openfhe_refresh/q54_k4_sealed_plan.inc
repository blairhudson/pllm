// PRE64 wire framing shared by separately pinned K4 profiles.
constexpr char q54_compact_k4_pin[] = "dec0b8c56ca0b4ab513f76d25669e9dc29ba1661fdfa49882d8a23bb45e80359";
constexpr char q54_compact_ordered_basis_digest[] = "d0f82159528407e75a9583030b4473c5db5f5be2122a121b66252b3c20d5f318";
constexpr char q54_k4_sealed_manifest[] = "pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-sealed/v1";
constexpr char q54_trained_k4_manifest[] = "pllm/ckks-fixed-continuation-pre64-refined-rms-k4-descriptor-sealed/v1";
static_assert(q54_trained_k4_bytes ==
              q54_k4_sealed_bytes - sizeof(q54_k4_sealed_manifest) + sizeof(q54_trained_k4_manifest));
constexpr auto q54_k4_output_width = q54_block.heads * PackedBlock::width;
constexpr std::size_t q54_k4_output_bytes = q54_k4_output_width * q54_k4_output_width * sizeof(double);
constexpr char q54_k4_output_pin[] = "d14c7b812aeb8f24fb0328159b2192f7ffb8b14c0cfb30d0817f3c5c333852cf";
constexpr std::size_t q54_k4_tail_bytes = 3640018;
constexpr std::size_t q54_k4_tail_phase_bytes = 983908;
constexpr char q54_k4_tail_pin[] = "c9762290c2c7d11c16899e3fba3135fcefd1faa5c35b2cb02b8c54ad9b1c2c79";

std::string read_q54_k4_pinned_slice(std::istream& wire, std::size_t size, const char* pin, const char* error) {
    std::string bytes(size, '\0');
    require(static_cast<bool>(wire.read(bytes.data(), bytes.size())) && (!pin || generated_digest(bytes) == pin), error);
    return bytes;
}

// Takes the already authenticated wire. Fourfold is applied only by the
// checked reader, after this function has verified the complete plan and EOF.
GeneratedQ54Plan decode_generated_q54_k4_plan(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                             const Q54TrainedLaunch* launch = nullptr,
                                             RotationBasis basis = RotationBasis::Standard) {
    require(basis == RotationBasis::Standard || (!launch && basis == RotationBasis::Compact),
            "wrong sealed K4 Q54 rotation profile");
    const std::string_view expected_manifest = launch
        ? std::string_view(q54_trained_k4_manifest, sizeof(q54_trained_k4_manifest))
        : std::string_view(q54_k4_sealed_manifest, sizeof(q54_k4_sealed_manifest));
    char manifest[sizeof(q54_trained_k4_manifest)]{};
    require(static_cast<bool>(wire.read(manifest, expected_manifest.size())) &&
                std::string_view(manifest, expected_manifest.size()) == expected_manifest,
            "wrong sealed K4 Q54 manifest");
    for (const auto word : {uint32_t{q54_source_towers}, uint32_t{q54_skip_towers},
                            q54_profile(basis).scale_modulus, 0U}) {
        require(read_u16(wire) == word, "wrong sealed K4 Q54 profile");
    }
    char operand[sizeof(q54_generated_operand_binding) - 1]{};
    const void* expected_operand = launch ? static_cast<const void*>(launch->operand.data())
                                          : static_cast<const void*>(q54_generated_operand_binding);
    require(static_cast<bool>(wire.read(operand, sizeof(operand))) &&
                std::memcmp(operand, expected_operand, sizeof(operand)) == 0,
            "wrong sealed K4 Q54 operand binding");

    GeneratedQ54Plan result;
    result.attention_profile = Q54AttentionProfile::RefinedPre64;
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
            auto rms = read_q54_k4_pinned_slice(wire, q54_refined_k4_rms_bytes,
                launch ? nullptr : q54_refined_k4_rms_pins.at(phase), "wrong sealed K4 Q54 RMS slice");
            Q54PlanBuffer buffer(rms);
            std::istream program(&buffer);
            Q54RefinedRmsAlignments events{};
            auto norm = read_q54_refined_k4_rms(program, context, &events, basis);
            check_q54_k4_rms_payload(norm, phase, launch != nullptr);
            if (phase == 0) {
                first = events;
            } else {
                require(events == first, "wrong sealed K4 Q54 cross-phase RMS alignments");
            }
            result.normalization.push_back(std::move(norm));
        }
        auto dense = read_unary_dense(wire, rows);
        if (!launch) {
            const auto digest = q54_rms::detail::digest(dense.diagonals.data(), dense.diagonals.size() * sizeof(double));
            require(q54_rms::detail::matches(digest, q54_rms::detail::diagonal_pins.at(phase)),
                    "wrong sealed K4 Q54 diagonal pin");
        }
        result.qkv.push_back(std::move(dense));  // The whole-wire pin also binds the biases.

        auto attention = read_q54_k4_pinned_slice(wire, q54_refined_attention_bytes,
            q54_refined_attention_pins.at(phase), "wrong sealed K4 Q54 attention slice");
        Q54PlanBuffer buffer(attention);
        std::istream program(&buffer);
        result.attention.push_back(read_q54_refined_attention(program, context, basis));
    }

    constexpr auto mode = UnaryMode::Continuation;
    const auto indices = q54_key_indices(context, false, basis);
    {
        auto bytes = read_q54_k4_pinned_slice(wire, q54_k4_output_bytes, launch ? nullptr : q54_k4_output_pin,
                                              "wrong sealed K4 Q54 output projection");
        Q54PlanBuffer buffer(bytes);
        std::istream output(&buffer);
        result.output_projection = read_block_diagonals(output, q54_k4_output_width, context, indices);
        pllm::openfhe::require_end_of_key_stream(output);
    }
    {
        auto bytes = read_q54_k4_pinned_slice(wire, q54_k4_tail_bytes, launch ? nullptr : q54_k4_tail_pin,
                                              "wrong sealed K4 Q54 PRE64 tail");
        Q54PlanBuffer buffer(bytes);
        std::istream tail(&buffer);
        read_leveled_tail(tail, context, indices, two_decode_phases, mode, result.residual_normalization, result.silu,
                          result.mlp, 114, true, false, basis);
        pllm::openfhe::require_end_of_key_stream(tail);
        if (launch) {
            // The serialized tail fixes each phase's span independently.
            const auto packed_bytes = [](const PackedPlan& plan) {
                std::size_t size = sizeof(uint16_t);
                for (const auto& step : plan.steps) {
                    size += 3 * sizeof(uint16_t) + step.coefficients.size() * sizeof(double);
                }
                return size;
            };
            require(std::all_of(result.residual_normalization.begin(), result.residual_normalization.end(),
                                [&](const PackedPlan& norm) { return packed_bytes(norm) == q54_k4_tail_phase_bytes; }),
                    "wrong trained sealed K4 Q54 tail phase extent");
        }
    }
    pllm::openfhe::require_end_of_key_stream(wire);
    return result;
}

void check_generated_q54_k4_context(const CryptoContext<DCRTPoly>& context,
                                    RotationBasis basis = RotationBasis::Standard) {
    constexpr auto error = "wrong sealed K4 Q54 context or ordered basis";
    require(basis == RotationBasis::Standard || basis == RotationBasis::Compact, error);
    const auto& profile = q54_profile(basis);
    const std::size_t part_size = q54_source_towers / profile.digits;
    constexpr std::size_t limb_bytes = 2 * sizeof(uint64_t);
    static_assert(q54_source_towers % continuation_extra_tower_profile.digits == 0 &&
                  q54_source_towers % q54_precision48_profile.digits == 0);
    const auto params = check_generated_q54_context(context, error, profile);
    const auto& p = params->GetParamsP();
    require(params->GetCompositeDegree() == 1 && params->GetPlaintextModulus() == profile.scale_modulus &&
                params->GetNumberOfQPartitions() == profile.digits && params->GetNumPerPartQ() == part_size &&
                p && p->GetParams().size() == profile.qp_limbs - q54_source_towers,
            error);
    const auto q_words = q54_basis_words(params->GetElementParams()->GetParams());
    const auto ordered = q_words + q54_basis_words(p->GetParams());
    const auto pin = basis == RotationBasis::Compact ? q54_compact_ordered_basis_digest : q54_ordered_basis_digest;
    require(generated_digest(ordered) == pin &&
                q54_basis_words(params->GetParamsQP()->GetParams()) == ordered,
            error);
    for (uint32_t digit = 0; digit < profile.digits; ++digit) {
        const auto& part = params->GetParamsPartQ(digit);
        require(part && q54_basis_words(part->GetParams()) ==
                            q_words.substr(digit * part_size * limb_bytes, part_size * limb_bytes),
                error);
    }
    check_continuation_scales(context, profile.scale_modulus);
}

GeneratedQ54Plan read_generated_q54_k4_plan(std::istream& file, const CryptoContext<DCRTPoly>& context,
                                            RotationBasis basis = RotationBasis::Standard) {
    check_generated_q54_k4_context(context, basis);
    check_q54_modeled_attention_profile(context, 1, basis);
    require_no_evaluation_keys();
    const auto pin = basis == RotationBasis::Compact ? q54_compact_k4_pin : digest_hex(q54_k4_sealed_digest);
    auto bytes = read_generated_payload(file, q54_k4_sealed_bytes, pin,
                                        "generated sealed K4 Q54 provider plan pin differs");
    Q54PlanBuffer buffer(bytes);
    std::istream wire(&buffer);
    auto plan = decode_generated_q54_k4_plan(wire, context, nullptr, basis);
    fourfold_generated_q54_plan(plan, context, false, basis);
    return plan;
}

GeneratedQ54Plan read_trained_q54_k4_plan(std::istream& file, const CryptoContext<DCRTPoly>& context,
                                         const Q54TrainedLaunch& launch) {
    check_generated_q54_k4_context(context);
    check_q54_modeled_attention_profile(context);
    require_no_evaluation_keys();
    auto bytes = read_generated_payload(file, q54_trained_k4_bytes, digest_hex(launch.provider),
                                        "trained sealed K4 Q54 provider plan digest differs");
    Q54PlanBuffer buffer(bytes);
    std::istream wire(&buffer);
    auto plan = decode_generated_q54_k4_plan(wire, context, &launch);
    fourfold_generated_q54_plan(plan, context, true);
    return plan;
}
