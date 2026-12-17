// Public, key-free replay of the generated K4 RMS pre/post-drop observer.
void replay_q54_k4_rms_rounding(const std::array<Q54K4RmsInputs, two_decode_phases>& inputs,
                               const CryptoContext<DCRTPoly>& context, Q54RmsProfile profile) {
    require(OpenFHEParallelControls.GetNumThreads() == 1, "wrong Q54 RMS rounding thread profile");
    check_no_keys(context);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    Q54RmsAudit audit(context, tag, profile);
    unsigned serial = 0;
    for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
        const auto& input = inputs.at(phase);
        const auto& norm = input.norm;
        const auto schedule = check_q54_delayed_rms_plan(norm, *params, profile);
        require(schedule.size == 55 && (schedule.end() - 1)->ssa == 101 &&
                    (schedule.end() - 1)->edge == Q54RmsDropEdge::Output,
                "wrong generated K4 RMS pre-gamma drop schedule");
        const auto begin = [&](Q54RmsAudit& observer) {
            observer.begin_phase(phase, norm.steps.back().coefficients, input.diagonals);
            observer.require_phase(context, tag, phase, norm.steps.back().coefficients);
        };
        const auto drop = [&](const Q54DelayedRms& replay, const Q54RmsSite& site, unsigned index) {
            auto value = q54_rounding_operand(context, tag, site.source, site.target, index);
            replay.drop(context, *params, value, site, value->GetScalingFactor(), tag);
        };
        begin(audit);
        const Q54DelayedRms replay{phase, audit};
        for (const auto& site : schedule)
            drop(replay, site, serial++);
        audit.finish_phase();

        if (phase != 0)
            continue;
        const auto right = std::find_if(schedule.begin(), schedule.end(), [](const Q54RmsSite& site) {
            return site.edge == Q54RmsDropEdge::Right;
        });
        require(right != schedule.end() && right->ssa == 45 && right->owner() == 36,
                "missing generated K4 RMS right drop");
        const auto replay_to_right = [&](Q54RmsAudit& observer) {
            begin(observer);
            const Q54DelayedRms prefix{phase, observer};
            unsigned index = 0;
            for (auto site = schedule.begin(); site != right; ++site)
                drop(prefix, *site, index++);
            return q54_rounding_operand(context, tag, right->source, right->target, index);
        };
        const auto reject_right = [&](Q54RmsDropEdge edge, unsigned source_ssa) {
            Q54RmsAudit wrong(context, tag, profile);
            auto value = replay_to_right(wrong);
            expect_refusal(context, "wrong Q54 RMS rounding site order", [&] {
                wrong.observe(phase, right->ssa, edge, source_ssa, true, *value);
            });
            expect_refusal(context, "incomplete Q54 RMS rounding phase", [&] { wrong.finish_phase(); });
        };
        reject_right(Q54RmsDropEdge::Right, right->left);
        reject_right(Q54RmsDropEdge::Left, right->owner());

        Q54RmsAudit corrupt(context, tag, profile);
        auto value = replay_to_right(corrupt);
        corrupt.observe(phase, right->ssa, right->edge, right->owner(), true, *value);
        context->GetScheme()->ModReduceInternalInPlace(value, 1);
        auto& word = value->GetElements()[1].GetAllElements()[0][0];
        word = word == NativeInteger(0) ? NativeInteger(1) : NativeInteger(0);
        expect_refusal(context, "wrong Q54 RMS rounding retained component quotient", [&] {
            corrupt.observe(phase, right->ssa, right->edge, right->owner(), false, *value);
        });
        expect_refusal(context, "incomplete Q54 RMS rounding phase", [&] { corrupt.finish_phase(); });
    }
    require(serial == 165, "wrong generated K4 RMS rounding event count");
    audit.finish();
    check_no_keys(context);
}

void check_q54_k4_rms_rounding(const char* path, const CryptoContext<DCRTPoly>& context) {
    // Authenticate the source program once under its own wire profile.
    const auto inputs = read_q54_k4_rms_inputs(path, context);
    constexpr auto original = Q54RmsProfile::GeneratedK4;
    constexpr auto compact = Q54RmsProfile::GeneratedK4Compact48;
    replay_q54_k4_rms_rounding(inputs, context, original);
    const auto wide = refresh_context(q54_precision48_profile, composed_ring, refresh_slots, HEStd_128_classic, 54);
    wide->Enable(LEVELEDSHE);
    const auto reject_mismatch = [&](const CryptoContext<DCRTPoly>& ctx, Q54RmsProfile wrong) {
        expect_refusal(ctx, "wrong Q54 RMS rounding ordered basis", [&] { Q54RmsAudit audit(ctx, "test", wrong); });
        const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(ctx->GetCryptoParameters());
        expect_refusal(ctx, "wrong Q54 input RMS alignment scalar", [&] {
            check_q54_delayed_rms_plan(inputs.front().norm, *params, wrong);
        });
    };
    reject_mismatch(context, compact);
    reject_mismatch(wide, original);
    replay_q54_k4_rms_rounding(inputs, wide, compact);
}
