// Standalone checks and compact inputs for the public RMS replay fixtures.
struct Q54K4RmsInputs {
    PackedPlan norm;
    std::vector<double> diagonals;
};

auto read_q54_k4_rms_inputs(const char* path, const CryptoContext<DCRTPoly>& context) {
    check_no_keys(context);
    auto file = open_fixture(path);
    auto plan = read_generated_q54_k4_plan(file, context);
    std::array<Q54K4RmsInputs, two_decode_phases> inputs;
    for (std::size_t phase = 0; phase < inputs.size(); ++phase) {
        inputs[phase] = {std::move(plan.normalization.at(phase)), std::move(plan.qkv.at(phase).diagonals)};
    }
    check_no_keys(context);
    return inputs;
}

constexpr auto q54_k4_header_bytes = sizeof(q54_k4_sealed_manifest) + 4 * sizeof(uint16_t) +
                                     sizeof(q54_generated_operand_binding) - 1;

constexpr std::size_t q54_k4_phase_header_bytes(uint32_t rows) {
    return (4 + rows + 6) * sizeof(uint16_t);
}

void check_q54_k4_retained_program(const PackedPlan& retained, const PackedPlan& original, std::size_t removed = 0) {
    require(retained.steps.size() + removed == original.steps.size(), "wrong sealed K4 Q54 retained program length");
    auto uses = original.uses;
    if (removed) {
        uses.erase(uses.begin(), uses.begin() + removed);
    }
    require(retained.uses == uses, "wrong sealed K4 Q54 retained use ledger");
    for (std::size_t i = 0; i < retained.steps.size(); ++i) {
        const auto& step = retained.steps[i];
        const auto& raw = original.steps[i + removed];
        require(step.op == raw.op && step.towers == raw.towers && step.left == raw.left - removed &&
                    step.rhs == (is_binary(raw.op) ? raw.rhs - removed : raw.rhs) &&
                    step.coefficients.size() == raw.coefficients.size() &&
                    (raw.coefficients.empty() ||
                        std::memcmp(step.coefficients.data(), raw.coefficients.data(),
                                    raw.coefficients.size() * sizeof(double)) == 0),
                "wrong sealed K4 Q54 retained packed step");
    }
}

void check_q54_k4_retained_words(const std::vector<double>& retained, const std::vector<double>& original,
                                double factor) {
    require(retained.size() == original.size(), "wrong sealed K4 Q54 retained coefficient extent");
    for (std::size_t i = 0; i < retained.size(); ++i) {
        const double expected = original[i] * factor;
        require(std::memcmp(&retained[i], &expected, sizeof(double)) == 0,
                "wrong sealed K4 Q54 retained coefficient");
    }
}

void check_q54_k4_evaluator_schedule(const PackedPlan& canonical, Q54AttentionProfile profile,
                                     const CryptoContext<DCRTPoly>& context) {
    const bool compact = canonical.rotation_basis == RotationBasis::Compact;
    check_q54_modeled_attention_profile(context, 1, canonical.rotation_basis);
    const auto schedule = Q54ModeledAttentionSchedule::admit(canonical, profile);
    const auto& program = schedule.program();
    require(program.plan.uses == canonical.uses && program.modeled.size() == 143 &&
                program.plan.rotation_basis == canonical.rotation_basis,
            "wrong sealed K4 Q54 evaluator schedule shape");
    std::set<unsigned> shifts;
    unsigned physical_calls = 0;
    for (std::size_t i = 0; i < program.modeled.size(); ++i) {
        const auto& record = program.modeled[i];
        const auto& step = program.plan.steps.at(i);
        const auto& original = canonical.steps.at(i);
        require(record.ssa == i + 3 && step.op == original.op && step.left == original.left &&
                    step.rhs == original.rhs && step.coefficients == original.coefficients,
                "wrong sealed K4 Q54 evaluator SSA identity");
        if (step.op == PackedOp::Rotate) {
            require(record.rotation_count * record.rotation_shift == step.rhs,
                    "wrong sealed K4 Q54 evaluator rotation chain");
            shifts.insert(record.rotation_shift);
            physical_calls += record.rotation_count;
        }
    }
    require(compact ? shifts == std::set<unsigned>{4, 32, 256} && physical_calls == 49
                    : shifts == std::set<unsigned>{4, 32, 64, 256, 512} && physical_calls == 43,
            "wrong sealed K4 Q54 evaluator stage-key calls");
    const auto& fork = program.post_drops.at(110 - 3);
    const auto& weight_value = program.modeled.at(129 - 3);
    for (unsigned ssa = 136; ssa < 143; ++ssa) {
        const auto& sum = program.modeled.at(ssa - 3);
        require(sum.raw == Q54AttentionState{24, 2} && sum.output == sum.raw,
                "premature sealed K4 Q54 value drop");
    }
    const auto& value_cut = program.modeled.at(143 - 3);
    const auto& terminal = program.modeled.back();
    require(fork.operand == 103 && fork.clone && weight_value.left == Q54AttentionState{27, 1} &&
                weight_value.right == Q54AttentionState{24, 1} && weight_value.output == Q54AttentionState{24, 2} &&
                value_cut.raw == Q54AttentionState{24, 2} && value_cut.output == Q54AttentionState{23, 1} &&
                terminal.ssa == 145 && terminal.raw == Q54AttentionState{22, 2} &&
                terminal.output == terminal.raw && program.plan.steps.back().towers == 22,
            "wrong sealed K4 Q54 evaluator cut");

    expect_refusal(context, "wrong generated Q54 value length", [&] {
        Q54ModeledAttentionSchedule::admit(canonical, Q54AttentionProfile::LegacyK1);
    });
    auto extra_use = canonical;
    ++extra_use.uses.at(103);
    expect_refusal(context, "wrong Q54 reordered attention uses", [&] {
        Q54ModeledAttentionSchedule::admit(extra_use, profile);
    });
    auto wrong_terminal = canonical;
    std::swap(wrong_terminal.steps.back().left, wrong_terminal.steps.back().rhs);
    expect_refusal(context, "wrong refined Q54 terminal operands", [&] {
        Q54ModeledAttentionSchedule::admit(wrong_terminal, profile);
    });
}

void check_q54_k4_compact_keys(const CryptoContext<DCRTPoly>& context) {
    constexpr auto compact = RotationBasis::Compact;
    const auto index = [&](int32_t shift) { return context->FindAutomorphismIndex(shift); };
    const auto indices = q54_key_indices(context, false, compact);
    require(indices == std::vector<uint32_t>{index(-32), index(1), index(4), index(32), index(256)},
            "wrong compact K4 key stream order");
    const std::array<std::set<uint32_t>, static_cast<unsigned>(KeyStage::Count)> expected{{
        {0, index(4), index(32), index(256)},
        {index(4), index(32)},
        {index(-32), index(1), index(4), index(256)},
        {0, index(4), index(32), index(256)},
        {0, index(32), index(256)},
    }};
    std::set<uint32_t> previous, seen;
    unsigned imports = 0;
    for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
        for (unsigned stage = 0; stage < expected.size(); ++stage) {
            const auto keys = continuation_stage_keys(context, static_cast<KeyStage>(stage), compact);
            require(keys == expected[stage], "wrong compact K4 stage keys");
            for (const auto id : keys) {
                if (!previous.count(id)) ++imports;
                seen.insert(id);
            }
            previous = keys;
        }
    }
    require(seen.size() == 6 && imports == 21, "wrong compact K4 spool import budget");
    require(physical_rotation_count(2048, true, compact) == 8 &&
                physical_shift(2048, RotationBasis::Standard) == 2048 &&
                physical_shift(2048, RotationBasis::Composed) == 2048,
            "wrong K4 repack rotation chain");
}

void check_q54_k4_retained_plan(const GeneratedQ54Plan& plan, const char* path,
                              const CryptoContext<DCRTPoly>& context) {
    require(plan.normalization.size() == two_decode_phases && plan.qkv.size() == two_decode_phases &&
                plan.attention.size() == two_decode_phases && plan.residual_normalization.size() == two_decode_phases &&
                plan.output_projection.size() == q54_k4_output_width * q54_k4_output_width,
            "wrong sealed K4 Q54 retained plan shape");
    // Read small reference pieces directly from disk, skipping the large QKV
    // diagonal tables; their pins can be checked on the retained vectors.
    auto wire = open_fixture(path);
    wire.seekg(q54_k4_header_bytes);
    const auto wide = refresh_context(q54_precision48_profile, composed_ring, refresh_slots, HEStd_128_classic, 54);
    wide->Enable(LEVELEDSHE);
    check_q54_k4_compact_keys(wide);
    constexpr auto compact = RotationBasis::Compact;
    for (const auto& ctx : {context, wide}) {
        expect_refusal(ctx, "wrong Q54 modeled attention delayed prime or scale", [&] {
            check_q54_modeled_attention_scales(ctx, ctx == context ? compact : RotationBasis::Standard);
        });
    }
    for (uint16_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto rows = q54_phase_shape(phase).rows;
        check_program(plan.normalization[phase], 102, 45, {4, 32, 64, 256, 512, 2048});
        check_q54_k4_rms_payload(plan.normalization[phase], phase);
        const auto& dense = plan.qkv[phase];
        require(dense.rows == rows && dense.diagonals.size() == unary_dense_tiles * unary_dense_width *
                    unary_dense_width * rows && dense.biases.size() == unary_dense_tiles * refresh_slots,
                "wrong sealed K4 Q54 retained QKV shape");
        const auto diagonal_bytes = dense.diagonals.size() * sizeof(double);
        const auto digest = q54_rms::detail::digest(dense.diagonals.data(), diagonal_bytes);
        require(q54_rms::detail::matches(digest, q54_rms::detail::diagonal_pins.at(phase)),
                "wrong sealed K4 Q54 retained QKV diagonals");
        wire.seekg(q54_k4_phase_header_bytes(rows), std::ios::cur);
        {
            auto rms = read_q54_k4_pinned_slice(wire, q54_refined_k4_rms_bytes, q54_refined_k4_rms_pins.at(phase),
                                                "wrong sealed K4 Q54 RMS reference");
            Q54PlanBuffer buffer(rms);
            std::istream norm(&buffer);
            check_q54_k4_retained_program(plan.normalization[phase], read_q54_refined_k4_rms(norm, context, nullptr));
            std::istringstream compact_norm(rms);
            const auto norm48 = read_q54_refined_k4_rms(compact_norm, wide, nullptr, compact);
            require(norm48.rotation_basis == compact, "wrong compact K4 RMS rotation basis");
            check_q54_k4_retained_program(plan.normalization[phase], norm48);
        }
        wire.seekg(diagonal_bytes, std::ios::cur);
        for (const auto& bias : dense.biases) {
            const auto original = read_f64(wire, "short sealed K4 Q54 QKV bias reference");
            require(std::memcmp(&bias, &original, sizeof(double)) == 0, "wrong sealed K4 Q54 retained QKV bias");
        }
        auto bytes = read_q54_k4_pinned_slice(wire, q54_refined_attention_bytes, q54_refined_attention_pins.at(phase),
                                              "wrong sealed K4 Q54 attention reference");
        Q54PlanBuffer buffer(bytes);
        std::istream attention(&buffer);
        check_program(plan.attention[phase], 143, 21, {4, 16, 32, 64, 256, 512, 1024});
        check_q54_k4_retained_program(plan.attention[phase], read_q54_refined_attention(attention, context));
        check_q54_k4_evaluator_schedule(plan.attention[phase], plan.attention_profile, context);
        std::istringstream compact_attention(bytes);
        const auto attention48 = read_q54_refined_attention(compact_attention, wide, compact);
        check_q54_k4_retained_program(plan.attention[phase], attention48);
        check_q54_k4_evaluator_schedule(attention48, plan.attention_profile, wide);
    }
    constexpr auto mode = UnaryMode::Continuation;
    const auto indices = operator_indices(context, refresh_slots, false, 0, mode);
    check_q54_k4_retained_words(plan.output_projection, read_block_diagonals(wire, q54_k4_output_width, context, indices),
                                4.0);
    std::vector<PackedPlan> original_rms;
    PackedPlan original_silu;
    MlpDiagonals original_mlp;
    read_leveled_tail(wire, context, indices, two_decode_phases, mode, original_rms, original_silu, original_mlp,
                      114, true);
    pllm::openfhe::require_end_of_key_stream(wire);
    for (std::size_t phase = 0; phase < original_rms.size(); ++phase) {
        check_program(original_rms[phase], 123, 10, {32, 64, 256, 512, 2048});
        check_program(plan.residual_normalization[phase], 121, 10, {32, 64, 256, 512, 2048});
        check_q54_k4_retained_program(plan.residual_normalization[phase], original_rms[phase], 2);
    }
    check_program(plan.silu, 26, 4, {});
    check_q54_k4_retained_program(plan.silu, original_silu);
    for (std::size_t branch = 0; branch < original_mlp.size(); ++branch) {
        check_q54_k4_retained_words(plan.mlp[branch], original_mlp[branch], branch == 1 ? 4.0 : 1.0);
    }
}

void check_q54_k4_prefix_binding(GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    constexpr auto role = Q54RoleProfile::RefinedK4Pre64;
    const std::string tag(32, 'a');
    Q54RmsAudit audit(context, tag, q54_modeled_rms_profile(role));
    expect_refusal(context, "wrong Q54 modeled prefix profile or phase", [&] {
        begin_q54_modeled_prefix(context, tag, Q54RoleProfile::DelayedK1, audit, plan, 0);
    });
    plan.attention_profile = Q54AttentionProfile::LegacyK1;
    expect_refusal(context, "wrong Q54 modeled prefix profile or phase", [&] {
        begin_q54_modeled_prefix(context, tag, role, audit, plan, 0);
    });
    plan.attention_profile = Q54AttentionProfile::RefinedPre64;
    expect_refusal(context, "wrong Q54 RMS rounding phase order", [&] {
        begin_q54_modeled_prefix(context, tag, role, audit, plan, 1);
    });
    auto& norm = plan.normalization[0];
    auto& dense = plan.qkv[0];
    auto& gamma = norm.steps.back().coefficients;
    const auto gamma_word = gamma.front();
    gamma.front() += 0.125;
    expect_refusal(context, "wrong Q54 RMS rounding gamma or V route", [&] {
        begin_q54_modeled_prefix(context, tag, role, audit, plan, 0);
    });
    gamma.front() = gamma_word;
    const auto diagonal_word = dense.diagonals.front();
    dense.diagonals.front() += 0.125;
    expect_refusal(context, "wrong Q54 RMS rounding gamma or V route", [&] {
        begin_q54_modeled_prefix(context, tag, role, audit, plan, 0);
    });
    dense.diagonals.front() = diagonal_word;
    --norm.steps.back().towers;
    expect_refusal(context, "wrong Q54 modeled prefix RMS terminal or QKV extent", [&] {
        begin_q54_modeled_prefix(context, tag, role, audit, plan, 0);
    });
    ++norm.steps.back().towers;
    const auto bound = begin_q54_modeled_prefix(context, tag, role, audit, plan, 0);
    require(bound.phase == 0 && &bound.audit == &audit && audit.profile() == Q54RmsProfile::GeneratedK4,
            "wrong sealed K4 Q54 prefix binding");
    expect_refusal(context, "wrong Q54 RMS rounding bound phase", [&] {
        audit.require_phase(context, std::string(32, 'b'), 0, gamma);
    });
    expect_refusal(context, "incomplete Q54 RMS rounding phase", [&] { audit.finish_phase(); });
    expect_refusal(context, "incomplete Q54 RMS rounding audit", [&] { audit.finish(); });
}

void check_q54_k4_role_binding(const CryptoContext<DCRTPoly>& context) {
    constexpr auto k4 = Q54RoleProfile::RefinedK4Pre64;
    constexpr auto k1 = Q54RoleProfile::DelayedK1;
    const std::string tag(32, 'a');
    const auto session = check_q54_private_delayed_admission(context, tag, k4);
    const auto transcript = q54_reply_transcript(context, session, tag, false, false, true, false, k4);
    const auto legacy = q54_reply_transcript(context, session, tag, false, false, true, false, k1);
    const auto expected = pllm::openfhe::ReplyTranscript::with_residual(
        "pllm/openfhe/q54-private-refined-k4-pre64-reply/v1:"
        "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c" + digest_hex(session),
        tag, {ciphertext_basis(context, 20), ciphertext_basis(context, 10), ciphertext_basis(context, 2)});
    require(transcript.frame_count() == 9 && transcript.bytes() == legacy.bytes() &&
                transcript.root() == expected.root() && transcript.root() != legacy.root(),
            "wrong sealed K4 Q54 reply transcript");
    const pllm::openfhe::ReplyTranscript::Inputs inputs{session, session, session};
    {
        OwnedProbeFd receive(q54_delayed_fixture_reader([&](std::ostream& reply) {
            auto writer = transcript;
            const std::array<char, 65536> zeros{};
            for (uint32_t index = 0; index < writer.frame_count(); ++index) {
                writer.write(reply, index, inputs[index / 3], [&](std::ostream& frame, uint32_t) {
                    for (auto remaining = writer.frame_bytes(index); remaining > 0;) {
                        const auto size = std::min<uint64_t>(remaining, zeros.size());
                        frame.write(zeros.data(), size);
                        remaining -= size;
                    }
                });
            }
            writer.write_commit(reply);
        }));
        pllm::openfhe::PipeInputBuffer buffer(receive.get());
        std::istream reply(&buffer);
        bool accepted = false;
        bool decoded = false;
        expect_refusal(context, "private reply commit mismatch", [&] {
            stage_generated_q54_reply(reply, legacy, inputs, [&] { accepted = true; },
                [&](std::istream&, uint32_t) {
                    decoded = true;
                    return std::vector<double>(refresh_slots);
                }, true);
        });
        require(!accepted && !decoded, "cross-profile Q54 reply reached acceptance or decode");
    }

    std::istringstream short_fixture;
    OwnedProbeFd send(-1), receive(-1);
    Q54DecodeDiagnostics diagnostics{};
    expect_refusal(context, "generated Q54 client fixture pin differs", [&] {
        generated_q54_client(short_fixture, send, receive, false, &diagnostics, false, false, true, false, k4);
    });

    constexpr auto raw = Q54Custody::Kind::RawKv;
    const auto binding = q54_role_custody_binding(k4, false, tag, 0, raw);
    const auto old_binding = q54_role_custody_binding(k1, false, tag, 0, raw);
    require(binding.plan == q54_k4_sealed_digest && old_binding.plan == q54_generated_plan_digest &&
                binding.source_prefix == 4 && binding.target_prefix == 5 &&
                q54_role_custody_binding(k4, false, tag, 2, Q54Custody::Kind::Residual).plan == binding.plan,
            "wrong sealed K4 Q54 custody binding");
    Q54Custody slot(context, binding, raw);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto make_raw = [&](uint32_t towers) {
        auto value = synthetic_q54_operand(context, tag, towers);
        value->SetNoiseScaleDeg(2);
        value->SetScalingFactor(params->GetScalingFactorRealBig(q54_source_towers - towers));
        return value;
    };
    slot.seal_raw_kv(make_raw(44), make_raw(25));
    expect_refusal(context, "Q54 custody binding differs", [&] { slot.take_raw_kv(old_binding); });
    expect_refusal(context, "wrong, empty or spent Q54 custody load", [&] { slot.take_raw_kv(binding); });
}

void check_q54_k4_sealed_parser(const char* path, const CryptoContext<DCRTPoly>& context) {
    constexpr auto role = Q54RoleProfile::RefinedK4Pre64;
    const auto read_role_plan = [&](std::istream& wire, const CryptoContext<DCRTPoly>& crypto) {
        return read_generated_q54_role_plan(wire, crypto, false, false, false, true, false, role);
    };
    check_no_keys(context);
#ifdef __APPLE__
    {
        OwnedProbeFd file(open(path, O_RDONLY));
        require_generated_q54_plan_fd(file.get(), false, role);
        expect_refusal(context, "invalid generated Q54 provider plan length or offset", [&] {
            require_generated_q54_plan_fd(file.get(), false, Q54RoleProfile::DelayedK1);
        });
    }
#endif
    {
        auto file = open_fixture(path);
        expect_refusal(context, "wrong sealed K4 Q54 context or ordered basis",
                       [&] { read_role_plan(file, {}); });
        require(file.tellg() == std::streampos(0), "sealed K4 Q54 read before context validation");
        auto plan = read_role_plan(file, context);
        require(file.eof() && !file.bad(), "sealed K4 Q54 reader did not consume exact EOF");
        check_q54_k4_retained_plan(plan, path, context);
        check_q54_k4_prefix_binding(plan, context);
    }
    check_q54_k4_role_binding(context);
    check_no_keys(context);

    auto file = open_fixture(path);
    // Leave room for the trailing-byte negative without growing a 107 MB buffer.
    std::string bytes(q54_k4_sealed_bytes + 1, '\0');
    require(static_cast<bool>(file.read(bytes.data(), q54_k4_sealed_bytes)), "short sealed K4 Q54 fixture");
    pllm::openfhe::require_end_of_key_stream(file);
    bytes.pop_back();
    {
        constexpr auto compact = RotationBasis::Compact;
        const auto wide = refresh_context(q54_precision48_profile, composed_ring, refresh_slots, HEStd_128_classic, 54);
        wide->Enable(LEVELEDSHE);
        constexpr auto role = Q54RoleProfile::CompactK4Pre64;
        const std::string tag(32, 'a');
        const auto session = check_q54_private_delayed_admission(wide, tag, role);
        const auto transcript = q54_reply_transcript(wide, session, tag, false, false, true, false, role);
        require(transcript.root() == pllm::openfhe::ReplyTranscript::with_residual(
                    "pllm/openfhe/q54-compact48-k4-pre64-reply/v1:" + digest_hex(q54_compact_k4_digest) +
                    digest_hex(session), tag, {ciphertext_basis(wide, 20), ciphertext_basis(wide, 10),
                                              ciphertext_basis(wide, 2)}).root() &&
                    q54_modeled_rms_profile(role) == Q54RmsProfile::GeneratedK4Compact48,
                "wrong compact K4 transcript or RMS profile");
        Q54DecodeDiagnostics diagnostics{};
        StagedQ54Result staged(9 * refresh_slots);
        for (unsigned i = 0; i < diagnostics.size(); ++i) {
            auto& entry = diagnostics[i];
            entry.level = i % 2 ? 52 : 44;
            entry.actual_scale = nominal_scale(wide, entry.level);
        }
        std::ostringstream result;
        constexpr auto invalid = "invalid staged generated Q54 delayed diagnostic";
        expect_refusal(wide, invalid, [&] { write_generated_q54_delayed_result(result, staged, diagnostics); });
        diagnostics.back().log_error = -1027;
        expect_refusal(wide, invalid, [&] { write_generated_q54_delayed_result(result, staged, diagnostics, compact); });
        require(result.str().empty(), "compact K4 published rejected diagnostics");
        diagnostics.back().log_error = 1071;
        write_generated_q54_delayed_result(result, staged, diagnostics, compact);
        require(result.str().size() == 295008, "wrong compact K4 result size");
        const auto read = [&](const CryptoContext<DCRTPoly>& ctx, RotationBasis basis) {
            Q54PlanBuffer buffer(bytes);
            std::istream stream(&buffer);
            return read_generated_q54_role_plan(stream, ctx, false, false, false, true, false,
                basis == compact ? role : Q54RoleProfile::RefinedK4Pre64);
        };
        constexpr auto wrong_context = "wrong sealed K4 Q54 context or ordered basis";
        constexpr auto wrong_pin = "generated sealed K4 Q54 provider plan pin differs";
        expect_refusal(context, wrong_context, [&] { read(context, compact); });
        expect_refusal(wide, wrong_context, [&] { read(wide, RotationBasis::Standard); });
        expect_refusal(wide, wrong_pin, [&] { read(wide, compact); });
        auto& scale = bytes.at(sizeof(q54_k4_sealed_manifest) + 2 * sizeof(uint16_t));
        require(scale == 42, "wrong K4 control scale");
        scale = 48;
        expect_refusal(context, wrong_pin, [&] { read(context, RotationBasis::Standard); });
        const auto plan = read(wide, compact);
        for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
            require(plan.normalization.at(phase).rotation_basis == compact &&
                        plan.attention.at(phase).rotation_basis == compact &&
                        plan.residual_normalization.at(phase).rotation_basis == compact &&
                        plan.silu.rotation_basis == compact,
                    "lost compact K4 rotation basis");
            check_q54_k4_evaluator_schedule(plan.attention.at(phase), plan.attention_profile, wide);
            check_program(plan.residual_normalization.at(phase), 121, 10, {32, 64, 256, 512, 2048});
        }
        scale = 42;
        check_no_keys(wide);
    }
    const auto decode = [&] {
        Q54PlanBuffer buffer(bytes);
        std::istream wire(&buffer);
        decode_generated_q54_k4_plan(wire, context);
    };
    const auto reject_pin = [&] {
        Q54PlanBuffer buffer(bytes);
        std::istream wire(&buffer);
        expect_refusal(context, "generated sealed K4 Q54 provider plan pin differs",
                        [&] { read_role_plan(wire, context); });
    };
    constexpr auto header = sizeof(q54_k4_sealed_manifest);
    constexpr auto phase = q54_k4_header_bytes;
    constexpr auto rms = phase + q54_k4_phase_header_bytes(q54_phase_shape(0).rows);
    constexpr auto qkv = rms + q54_refined_k4_rms_bytes;
    constexpr auto biases = qkv + unary_dense_tiles * unary_dense_width * unary_dense_width *
        q54_phase_shape(0).rows * sizeof(double);
    constexpr auto attention = biases + unary_dense_tiles * refresh_slots * sizeof(double);
    const auto flip = [&](std::size_t offset, const char* diagnostic) {
        bytes.at(offset) ^= 1;
        expect_refusal(context, diagnostic, decode);
        bytes.at(offset) ^= 1;
    };
    bytes.back() ^= 1;
    reject_pin();
    bytes.back() ^= 1;
    bytes[biases] ^= 1;
    reject_pin();
    bytes[biases] ^= 1;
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
    flip(bytes.size() - 1, "wrong sealed K4 Q54 PRE64 tail");

    const auto rms_wire = bytes.substr(rms, q54_refined_k4_rms_bytes);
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
        expect_refusal(context, "wrong sealed K4 Q54 manifest", [&] { decode_generated_q54_k4_plan(wire, context); });
    }
    Q54PlanBuffer buffer(bytes);
    std::istream legacy(&buffer);
    expect_refusal(context, "generated Q54 provider plan pin differs", [&] {
        read_generated_q54_role_plan(legacy, context, false, false, false, true, false, Q54RoleProfile::DelayedK1);
    });
}
