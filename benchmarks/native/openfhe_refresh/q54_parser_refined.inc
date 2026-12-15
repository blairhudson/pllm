// Standalone generated RMS/attention fixture. Only the explicit RMS parity
// selectors replay arithmetic, using synthetic operands without keys.
constexpr char q54_refined_manifest[] = "pllm/q54-refined-parser/v1";
constexpr uint32_t q54_refined_rms_bytes = 721584, q54_refined_attention_bytes = 164972;
constexpr std::array<const char*, 3> q54_refined_k1_rms_pins{{
    "f46602c93bdf96b05ea7980391d01da2dc42498e83fe5945f1262f716553e08f",
    "d6c9b99e87b1bfbfc0dadf00a1355764a505df1d265bc40c0d11a37f4fc50837",
    "d6c9b99e87b1bfbfc0dadf00a1355764a505df1d265bc40c0d11a37f4fc50837",
}};
// K4 changes only input RMS; both profiles have the same attention programs.
constexpr std::array<const char*, 3> q54_refined_attention_pins{{
    "196ada714d459d094aecf0dea36a44ed62a1d36b0c0f9add89eec34922928525",
    "80e2c3421ed4219b9205ecfd8de8f9943aed737fb44cd8e9b98af5ce333bcc38",
    "b58a3b1301c3209eb3a2798d256657077471337a4b0bc6b539e10cd2f0c34f9b",
}};
constexpr char q54_refined_rms_drop_pin[] = "7129fe3da0ee22453e28cfce8c950dc5ebc29f360c338e20d0cef05c0cf56043";
constexpr char q54_refined_attention_graph_pin[] =
    "d2694092a8fc73a10009ede8866bda947c1bc04d7516e5b082917e3d049195ae";
constexpr char q54_refined_k4_manifest[] = "pllm/q54-refined-parser-k4/v1";
constexpr std::array<const char*, 3> q54_refined_k4_rms_pins{{
    "3fa5704f1b60342ca7bc062608d2ce03eed3ad55b5079a8bed317df451695be3",
    "f18766b3e987193c43c3f06b9b0e198a4a45f7a45f7cf43f027446f81f8541bb",
    "f18766b3e987193c43c3f06b9b0e198a4a45f7a45f7cf43f027446f81f8541bb",
}};
constexpr char q54_refined_k4_rms_drop_pin[] = "dee5622c1ad443d2c338fcd8498cc8e29bf557e4879ac9ef214b74b131658806";

struct Q54RefinedProfile {
    std::string_view manifest;
    uint32_t rms_bytes;
    uint16_t rms_operations, rms_product_source;
    const std::array<const char*, 3>& rms_pins;
    const char* rms_drop_pin;
    std::optional<Q54RmsProfile> rms_profile = std::nullopt;
};

constexpr Q54RefinedProfile q54_refined_k1{
    {q54_refined_manifest, sizeof(q54_refined_manifest)}, q54_refined_rms_bytes, 101, 6,
    q54_refined_k1_rms_pins, q54_refined_rms_drop_pin,
};
constexpr Q54RefinedProfile q54_refined_k4{
    {q54_refined_k4_manifest, sizeof(q54_refined_k4_manifest)}, 721598,
    q54_rms::detail::schedule_for(Q54RmsProfile::GeneratedK4).terminal,
    q54_rms::detail::schedule_for(Q54RmsProfile::GeneratedK4).product_source,
    q54_refined_k4_rms_pins, q54_refined_k4_rms_drop_pin, Q54RmsProfile::GeneratedK4,
};

constexpr std::array<unsigned, 3> q54_refined_rms_drop_counts{32, 22, 1};  // Output, left, right.

struct Q54RefinedRmsAlignment {
    uint16_t ssa;
    PackedOp op;
    Q54RmsAlignmentSide side;
    uint16_t owner, left, right, source, drop_input, target;
    uint64_t word;

    bool operator==(const Q54RefinedRmsAlignment& other) const {
        const auto fields = [](const Q54RefinedRmsAlignment& event) {
            return std::tie(event.ssa, event.op, event.side, event.owner, event.left, event.right,
                            event.source, event.drop_input, event.target, event.word);
        };
        return fields(*this) == fields(other);
    }
};

using Q54RefinedRmsAlignments =
    std::array<Q54RefinedRmsAlignment, q54_refined_rms_drop_counts[1] + q54_refined_rms_drop_counts[2]>;

void append_refined_u16(std::string& bytes, uint16_t word) {
    bytes.push_back(static_cast<char>(word & 0xff));
    bytes.push_back(static_cast<char>(word >> 8));
}

void check_q54_refined_rms(const PackedPlan& plan, const CryptoContext<DCRTPoly>& context,
                           const Q54RefinedProfile& profile, Q54RefinedRmsAlignments* alignments) {
    using Op = PackedOp;
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& align = plan.steps.at(45 - 1);
    require(align.op == Op::Add && align.left == 44 && align.rhs == 36, "wrong refined Q54 RMS SSA45 operands");
    const auto gamma_ssa = profile.rms_operations;
    const auto product_ssa = gamma_ssa - 1;
    const auto& final_product = plan.steps.at(product_ssa - 1);
    require(final_product.op == Op::Multiply && final_product.left == profile.rms_product_source &&
                final_product.rhs == product_ssa - 1,
            "wrong refined Q54 RMS final product operands");
    std::array<unsigned, 3> drops{};  // Output, left clone, right clone.
    std::size_t alignment_count = 0;
    std::string events;
    const auto record_drop = [&](uint16_t ssa, uint16_t edge, uint16_t owner, const PackedStep& step,
                                 uint16_t source, uint16_t drop_input, uint16_t target, uint64_t word) {
        require(++drops.at(edge) <= q54_refined_rms_drop_counts.at(edge),
                "wrong refined Q54 RMS ordered drop census");
        for (const auto field : {ssa, edge, owner, step.left, step.rhs, source, drop_input, target}) {
            append_refined_u16(events, field);
        }
        append_q54_le_word(events, word);
    };
    const auto record_alignment = [&](uint16_t ssa, const PackedStep& step, Q54RmsAlignmentSide side,
                                      uint16_t owner, uint16_t source, uint16_t drop_input, uint16_t target,
                                      uint64_t word) {
        record_drop(ssa, static_cast<uint16_t>(side), owner, step, source, drop_input, target, word);
        if (alignments) {
            alignments->at(alignment_count++) =
                {ssa, step.op, side, owner, step.left, step.rhs, source, drop_input, target, word};
        }
    };
    const auto check_census = [&] {
        require(drops == q54_refined_rms_drop_counts && generated_digest(events) == profile.rms_drop_pin,
                "wrong refined Q54 RMS ordered drop census");
    };
    if (profile.rms_profile) {
        const auto schedule = check_q54_delayed_rms_plan(plan, *params, *profile.rms_profile);
        for (const auto& site : schedule) {
            const auto& step = plan.steps.at(site.ssa - 1);
            if (site.edge == Q54RmsDropEdge::Output) {
                record_drop(site.ssa, 0, site.owner(), step, site.source, site.drop_input(), site.target, site.scalar);
            } else {
                const auto side = site.edge == Q54RmsDropEdge::Right ? Q54RmsAlignmentSide::Right
                                                                    : Q54RmsAlignmentSide::Left;
                record_alignment(site.ssa, step, side, site.owner(), site.source, site.drop_input(), site.target,
                                 site.scalar);
            }
        }
        check_census();
        return;
    }
    std::vector<Q54AttentionState> owners{{54, 1}};
    for (uint16_t ssa = 1; ssa <= plan.steps.size(); ++ssa) {
        const auto& step = plan.steps[ssa - 1];
        auto state = owners.at(step.left);
        if (is_binary(step.op)) {
            const auto rhs = owners.at(step.rhs);
            require(state.degree == rhs.degree && (state.towers == rhs.towers || state.degree == 1),
                    "wrong refined Q54 RMS operand state");
            if (state.towers != rhs.towers) {
                const bool right = rhs.towers > state.towers;
                const auto owner = right ? step.rhs : step.left;
                const auto source = static_cast<uint16_t>(owners.at(owner).towers);
                const auto target = static_cast<uint16_t>(std::min(state.towers, rhs.towers));
                const auto scale = nominal_scale(context, 54 - source);
                const auto operand = params->GetScalingFactorRealBig(53 - target) / scale / scale;
                const volatile double product = operand * scale;
                require(product > 0x1p41 && product < 0x1p43, "wrong refined Q54 RMS lift range");
                const auto word = static_cast<uint64_t>(product + 0.5);
                require(word == static_cast<uint64_t>(std::fma(operand, scale, 0.5)),
                        "ambiguous refined Q54 RMS lift word");
                // Lift the edge copy at source Q, trim it to Q(target+1), then drop.
                // Shared SSA owners stay immutable.
                const auto side = right ? Q54RmsAlignmentSide::Right : Q54RmsAlignmentSide::Left;
                const auto drop_input = static_cast<uint16_t>(target + 1);
                record_alignment(ssa, step, side, owner, source, drop_input, target, word);
                state.towers = target;
                if (ssa == 45) {
                    require(right && owner == 36 && source == 52 && drop_input == 51 && target == 50 &&
                                word == 4398048608319ULL, "wrong refined Q54 RMS SSA45 right clone");
                }
                if (ssa == product_ssa) {
                    require(!right && owner == profile.rms_product_source && source == 54 && drop_input == 48 &&
                                target == 47 && word == 4398112834714ULL,
                            "wrong refined Q54 RMS final product clone");
                }
            }
        }
        const bool product = step.op == Op::Multiply || step.op == Op::MultiplySlots;
        if (product) {
            require(state.degree == 1, "wrong refined Q54 RMS product input");
            ++state.degree;
        }
        const bool energy = 7 <= ssa && ssa <= 33;
        require(!energy || state == Q54AttentionState{54, 2}, "wrong refined Q54 RMS energy run");
        if (ssa == 33 || (product && !energy && ssa != gamma_ssa)) {
            record_drop(ssa, 0, ssa, step, state.towers, state.towers, state.towers - 1, 0);
            --state.towers;
            --state.degree;
        }
        const bool raw = (energy && ssa != 33) || ssa == gamma_ssa;
        require(state == (raw ? Q54AttentionState{step.towers + 1, 2} : Q54AttentionState{step.towers, 1}),
                "wrong refined Q54 RMS output state");
        owners.push_back(state);
    }
    const auto& gamma = plan.steps.back();
    require(owners[36] == Q54AttentionState{52, 1} && owners[45] == Q54AttentionState{50, 1} &&
                owners[profile.rms_product_source] == Q54AttentionState{54, 1} &&
                owners[product_ssa] == Q54AttentionState{46, 1} &&
                gamma.op == Op::MultiplySlots && gamma.left == product_ssa && gamma.towers == 45 &&
                owners[gamma_ssa] == Q54AttentionState{46, 2},
             "wrong refined Q54 RMS source or gamma cut");
    check_census();
}

using Q54K4AttentionOrder = std::array<uint16_t, 143>;

Q54K4AttentionOrder q54_k4_attention_order() {
    // The refined quadratic factors fit in serialized order; the legacy
    // peak-shaving permutation applies to a different branch.
    Q54K4AttentionOrder order{};
    std::iota(order.begin(), order.end(), 3);
    return order;
}

constexpr std::array<Q54AttentionAlignment, 8> q54_k4_attention_alignments{{
    {25, 16, 42, 41}, {36, 28, 40, 39}, {69, 66, 36, 35}, {76, 74, 34, 33},
    {90, 86, 32, 31}, {103, 101, 30, 28}, {117, 113, 27, 26}, {129, 103, 27, 24},
}};
constexpr std::array<Q54AttentionRotation, 27> q54_k4_attention_rotations{{
    {4, 1, 32}, {6, 1, 64}, {8, 1, 64}, {9, 1, 64}, {11, 1, 256}, {13, 1, 512}, {15, 2, 512},
    {17, 1, 4}, {19, 1, 4}, {20, 1, 4}, {22, 4, 4}, {57, 1, 4}, {59, 1, 4}, {60, 1, 4}, {62, 4, 4},
    {77, 1, 4}, {79, 1, 4}, {80, 1, 4}, {82, 4, 4}, {104, 1, 4}, {106, 1, 4}, {107, 1, 4},
    {109, 4, 4}, {130, 1, 4}, {132, 1, 4}, {133, 1, 4}, {135, 4, 4},
}};

void check_q54_refined_attention(const PackedPlan& plan) {
    using Op = PackedOp;
    require(plan.steps.size() == Q54K4AttentionOrder{}.size() && plan.uses.size() == plan.steps.size() + 3,
            "wrong refined Q54 attention shape");
    const auto step_at = [&](uint16_t ssa) -> const PackedStep& { return plan.steps.at(ssa - 3); };
    const auto require_node = [&](uint16_t ssa, Q54AttentionNode expected, const char* diagnostic) {
        const auto& step = step_at(ssa);
        require(Q54AttentionNode{step.op, step.left, step.rhs} == expected, diagnostic);
    };
    std::vector<std::vector<uint16_t>> consumers(plan.uses.size());
    std::string graph;
    for (uint16_t ssa = 3; ssa < plan.uses.size(); ++ssa) {
        const auto& step = step_at(ssa);
        consumers.at(step.left).push_back(ssa);
        if (is_binary(step.op)) {
            consumers.at(step.rhs).push_back(ssa);
        }
        for (const auto field : {ssa, static_cast<uint16_t>(step.op), step.left, step.rhs,
                                 static_cast<uint16_t>(step.towers)}) {
            append_refined_u16(graph, field);
        }
    }
    require(consumers[2] == std::vector<uint16_t>{129}, "wrong refined Q54 resident V consumer");
    const auto value = consumers[2].front();
    require_node(value, {Op::Multiply, 103, 2}, "wrong refined Q54 W*V operands");
    const auto weight = step_at(value).left;
    require(consumers[weight] == std::vector<uint16_t>{104, 105, value} &&
                consumers[110] == std::vector<uint16_t>{111},
            "wrong refined Q54 weight fork consumers");
    require(consumers[16] == std::vector<uint16_t>{17, 18, 25} &&
                consumers[23] == std::vector<uint16_t>{24},
            "wrong refined Q54 score post-drop consumers");
    for (uint16_t ssa = 137; ssa <= 143; ++ssa) {
        const auto prior = static_cast<uint16_t>(ssa - 1);
        require_node(ssa, {Op::Add, prior, prior}, "wrong refined Q54 value doubling");
        require(consumers[prior] == std::vector<uint16_t>{ssa, ssa}, "wrong refined Q54 value window consumers");
    }
    require_node(144, {Op::MultiplySlots, 143, 0}, "wrong refined Q54 value scalar");
    require_node(145, {Op::Multiply, 144, 128}, "wrong refined Q54 terminal operands");
    const auto& plain = step_at(144).coefficients;
    require(plain.size() == refresh_slots &&
                std::all_of(plain.begin(), plain.end(), [](double v) { return v == 1.8795172847491508; }),
            "wrong refined Q54 value scalar payload");
    require(generated_digest(graph) == q54_refined_attention_graph_pin,
             "wrong refined Q54 attention SSA schedule");
}

Q54ReorderedAttention remap_q54_k4_delayed_attention(const PackedPlan& canonical, const Q54K4AttentionOrder& order) {
    require(order == q54_k4_attention_order(), "wrong refined Q54 attention execution order");
    check_q54_refined_attention(canonical);
    return remap_q54_attention_schedule(canonical, order, 129, true,
                                        q54_k4_attention_alignments, q54_k4_attention_rotations);
}

void admit_q54_k4_delayed_attention(const Q54ReorderedAttention& attention) {
    const auto order = q54_k4_attention_order();
    require(attention.modeled.size() == order.size(), "wrong refined Q54 modeled attention admission layout");
    require(admit_q54_attention_schedule(attention, order, 0, {1, 2}, q54_block.score_towers()) == 313 &&
                admit_q54_attention_schedule(attention, order, 1, {1, 2}, q54_block.residual_towers()) == 290,
            "wrong refined Q54 modeled attention tower peak");
}

PackedPlan read_q54_refined_program(const std::string& bytes, const CryptoContext<DCRTPoly>& context,
                                     const Q54RefinedProfile& profile, bool rms,
                                     Q54RefinedRmsAlignments* alignments = nullptr) {
    std::vector<uint32_t> indices;
    for (const uint16_t rotation : {4, 32, 64, 256, 512, 2048}) {
        if (rms || rotation != 2048) {
            indices.push_back(context->FindAutomorphismIndex(rotation));
        }
    }
    constexpr PackedBlock unary_block{0, 0, false, true, true};
    std::istringstream wire(bytes, std::ios::binary);
    auto plan = rms
        ? read_packed_plan(wire, context, indices, refresh_slots, 0, unary_block, UnaryMode::Continuation,
                           54, 45, 0, 114, {profile.rms_operations, 671})
        : read_packed_plan(wire, context, indices, refresh_slots, 2, q54_block, UnaryMode::None,
                           0, 21, 0, 114, {143});
    pllm::openfhe::require_end_of_key_stream(wire);
    if (rms) {
        check_q54_refined_rms(plan, context, profile, alignments);
    } else {
        // Both refined fixtures pin identical attention; K4 changes only RMS.
        admit_q54_k4_delayed_attention(remap_q54_k4_delayed_attention(plan, q54_k4_attention_order()));
    }
    return plan;
}

void decode_q54_refined_fixture(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                 const Q54RefinedProfile& profile, Q54RefinedRmsAlignments* alignments = nullptr) {
    std::string manifest(profile.manifest.size(), '\0');
    require(static_cast<bool>(wire.read(manifest.data(), manifest.size())) &&
                std::string_view(manifest) == profile.manifest,
            "wrong refined Q54 manifest");
    std::array<Q54RefinedRmsAlignments, q54_refined_attention_pins.size()> phases{};
    for (uint16_t phase = 0; phase < phases.size(); ++phase) {
        const auto [rows, prefix, append] = q54_phase_shape(phase);
        require(read_u16(wire) == phase && read_u16(wire) == rows && read_u16(wire) == prefix &&
                    read_u16(wire) == append,
                "wrong refined Q54 phase shape");
        const auto read_size = [&] {
            const uint32_t low = read_u16(wire);
            return low | (uint32_t{read_u16(wire)} << 16);
        };
        require(read_size() == profile.rms_bytes && read_size() == q54_refined_attention_bytes,
                "wrong refined Q54 program sizes");
        for (const bool rms : {true, false}) {
            std::string bytes(rms ? profile.rms_bytes : q54_refined_attention_bytes, '\0');
            require(static_cast<bool>(wire.read(bytes.data(), bytes.size())), "short refined Q54 program");
            const auto pin = rms ? profile.rms_pins[phase] : q54_refined_attention_pins[phase];
            require(generated_digest(bytes) == pin,
                    "wrong refined Q54 phase program digest");
            const auto plan = read_q54_refined_program(bytes, context, profile, rms,
                                                       alignments && rms ? &phases[phase] : nullptr);
            if (rms && profile.rms_profile == Q54RmsProfile::GeneratedK4) {
                check_q54_k4_rms_payload(plan, phase);
            }
        }
    }
    pllm::openfhe::require_end_of_key_stream(wire);
    if (alignments) {
        for (std::size_t phase = 1; phase < phases.size(); ++phase) {
            require(phases[phase] == phases.front(), "wrong refined Q54 RMS cross-phase alignment schedule");
        }
        *alignments = phases.front();
    }
}

void check_q54_refined_rms_alignment(const char* path, const CryptoContext<DCRTPoly>& context,
                                     const Q54RefinedProfile& profile) {
    check_q54_rms_alignment_profile();
    Q54RefinedRmsAlignments alignments{};
    auto fixture = open_fixture(path);
    decode_q54_refined_fixture(fixture, context, profile, &alignments);

    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto p = params->GetParamsP();
    require(q.size() == 54 && p && p->GetParams().size() == 20 &&
                generated_digest(q54_basis_words(q) + q54_basis_words(p->GetParams())) == q54_ordered_basis_digest,
            "wrong refined Q54 RMS alignment ordered basis");
    check_no_keys(context);
    for (const auto& event : alignments) {
        const auto& divisor = q.at(event.drop_input - 1);
        check_q54_rms_alignment_edge(context,
            {event.ssa, event.op, event.left, event.right, event.source, event.target,
             divisor->GetModulus().ConvertToInt(), divisor->GetRootOfUnity().ConvertToInt(), event.word},
            true, event.side);
    }
}

void check_q54_refined_parser(const char* path, const CryptoContext<DCRTPoly>& context, bool rescaled) {
    const auto& profile = rescaled ? q54_refined_k4 : q54_refined_k1;
    const auto& other = rescaled ? q54_refined_k1 : q54_refined_k4;
    const auto header = profile.manifest.size();
    constexpr auto phase_header = 4 * sizeof(uint16_t) + 2 * sizeof(uint32_t);
    const auto phase_bytes = phase_header + profile.rms_bytes + q54_refined_attention_bytes;
    auto fixture = open_fixture(path);
    std::string bytes(header + 3 * phase_bytes, '\0');
    require(static_cast<bool>(fixture.read(bytes.data(), bytes.size())), "short refined Q54 fixture");
    pllm::openfhe::require_end_of_key_stream(fixture);
    const auto decode = [&](const std::string& input) {
        std::istringstream wire(input, std::ios::binary);
        decode_q54_refined_fixture(wire, context, profile);
    };
    decode(bytes);
    std::istringstream wrong_profile(bytes, std::ios::binary);
    expect_refusal(context, "wrong refined Q54 manifest",
                   [&] { decode_q54_refined_fixture(wrong_profile, context, other); });
    std::istringstream relabeled(std::string(other.manifest) + bytes.substr(header), std::ios::binary);
    expect_refusal(context, "wrong refined Q54 program sizes",
                   [&] { decode_q54_refined_fixture(relabeled, context, other); });
    auto changed = bytes;
    changed[header + 2] ^= 1;
    expect_refusal(context, "wrong refined Q54 phase shape", [&] { decode(changed); });
    changed = bytes;
    changed[header + 8] ^= 1;
    expect_refusal(context, "wrong refined Q54 program sizes", [&] { decode(changed); });
    changed = bytes;
    std::swap_ranges(changed.begin() + header, changed.begin() + header + phase_bytes,
                     changed.begin() + header + phase_bytes);
    expect_refusal(context, "wrong refined Q54 phase shape", [&] { decode(changed); });
    changed = bytes;
    // Same row count and RMS bytes in phases 1 and 2. Swapping only their
    // structurally equivalent attention programs must still fail phase pins.
    std::swap_ranges(changed.begin() + header + 2 * phase_bytes - q54_refined_attention_bytes,
                     changed.begin() + header + 2 * phase_bytes, changed.end() - q54_refined_attention_bytes);
    expect_refusal(context, "wrong refined Q54 phase program digest", [&] { decode(changed); });
    changed = bytes;
    // Flip a low bit of the last gamma coefficient in phase 1; shape and cuts still pass.
    changed[header + phase_bytes + phase_header + profile.rms_bytes - 8] ^= 1;
    expect_refusal(context, "wrong refined Q54 phase program digest", [&] { decode(changed); });
    expect_refusal(context, "short refined Q54 program", [&] { decode(bytes.substr(0, bytes.size() - 1)); });
    constexpr auto eof_error = "evaluation key record did not end at the expected length";
    expect_refusal(context, eof_error, [&] { decode(bytes + '\0'); });

    const auto check_operands = [&](bool rms, uint16_t ssa, std::string_view diagnostic) {
        const auto start = header + phase_header + (rms ? 0 : profile.rms_bytes);
        auto program = bytes.substr(start, rms ? profile.rms_bytes : q54_refined_attention_bytes);
        const auto parse = [&] { return read_q54_refined_program(program, context, profile, rms); };
        const auto plan = parse();
        std::size_t offset = 2;  // Count, then three LE u16 fields and any f64 payload per step.
        for (uint16_t node = rms ? 1 : 3; node < ssa; ++node) {
            offset += 6 + 8 * plan.steps.at(node - (rms ? 1 : 3)).coefficients.size();
        }
        std::swap_ranges(program.begin() + offset + 2, program.begin() + offset + 4,
                         program.begin() + offset + 4);
        expect_refusal(context, diagnostic, parse);
        program[offset + 4] = static_cast<char>(ssa);
        program[offset + 5] = 0;
        expect_refusal(context, "invalid packed right operand", parse);
    };
    // The two raw energy operands have the same state. Swapping them
    // still changes the ordered SSA33 output-drop event.
    check_operands(true, 33, rescaled ? "wrong Q54 input RMS ordered drop site"
                                     : "wrong refined Q54 RMS ordered drop census");
    check_operands(true, 45, "wrong refined Q54 RMS SSA45 operands");
    check_operands(true, profile.rms_operations - 1, "wrong refined Q54 RMS final product operands");
    check_operands(false, 129, "wrong refined Q54 W*V operands");
    const auto rms = bytes.substr(header + phase_header, profile.rms_bytes);
    expect_refusal(context, "generated packed operation count differs",
                   [&] { read_q54_refined_program(rms, context, other, true); });
    auto attention = bytes.substr(header + phase_header + profile.rms_bytes, q54_refined_attention_bytes);
    if (rescaled) {
        const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
        const auto norm = read_q54_refined_program(rms, context, profile, true);
        const auto check_schedule = [&](const PackedPlan& plan, Q54RmsProfile schedule = Q54RmsProfile::GeneratedK4) {
            return check_q54_delayed_rms_plan(plan, *params, schedule);
        };
        expect_refusal(context, "wrong Q54 input RMS plan shape", [&] {
            check_schedule(norm, Q54RmsProfile::LegacyDelayed);
        });
        auto wrong = norm;
        ++wrong.uses.at(4);
        expect_refusal(context, "wrong Q54 input RMS use ledger", [&] { check_schedule(wrong); });
        wrong = norm;
        --wrong.uses.at(6);
        expect_refusal(context, "wrong Q54 input RMS operand use", [&] { check_schedule(wrong); });
        wrong = norm;
        std::swap(wrong.steps.at(44).left, wrong.steps.at(44).rhs);
        expect_refusal(context, "wrong Q54 input RMS ordered drop site", [&] { check_schedule(wrong); });
        wrong = norm;
        wrong.steps.at(7).rhs = 16;  // Physical key 4 is legal only for the pinned rotation.
        expect_refusal(context, "wrong Q54 input RMS rotation", [&] { check_schedule(wrong); });
        wrong.steps.at(7).rhs = 32;  // Allowed key, wrong pinned rotation.
        check_schedule(wrong);
        expect_refusal(context, "wrong generated K4 input RMS phase payload", [&] {
            check_q54_k4_rms_payload(wrong, 0);
        });
        wrong = norm;
        --wrong.steps.at(7).towers;  // The rotation must preserve the 54-tower raw owner.
        expect_refusal(context, "wrong Q54 input RMS output state", [&] { check_schedule(wrong); });
        wrong = norm;
        wrong.steps.back().towers = 46;
        expect_refusal(context, "wrong Q54 input RMS gamma operation", [&] { check_schedule(wrong); });
        wrong = norm;
        wrong.steps.back().coefficients.front() += 0.125;
        expect_refusal(context, "wrong generated K4 input RMS gamma payload", [&] {
            check_q54_k4_rms_payload(wrong, 0);
        });
        expect_refusal(context, "wrong generated K4 input RMS phase payload", [&] {
            auto mixed = norm;
            const auto decode = read_q54_refined_program(
                bytes.substr(header + phase_bytes + phase_header, profile.rms_bytes), context, profile, true);
            mixed.steps.back().coefficients = decode.steps.back().coefficients;
            check_q54_k4_rms_payload(mixed, 1);
        });
        const auto canonical = read_q54_refined_program(attention, context, profile, false);
        const auto order = q54_k4_attention_order();
        auto wrong_order = order;
        std::rotate(wrong_order.begin() + 31, wrong_order.begin() + 43, wrong_order.begin() + 45);
        expect_refusal(context, "wrong refined Q54 attention execution order", [&] {
            remap_q54_k4_delayed_attention(canonical, wrong_order);
        });
        expect_refusal(context, "wrong generated Q54 value length", [&] {
            remap_q54_delayed_attention(canonical, q54_reordered_attention_order(), true);
        });
        auto extra_use = canonical;
        ++extra_use.uses.at(103);
        expect_refusal(context, "wrong Q54 reordered attention uses", [&] {
            remap_q54_k4_delayed_attention(extra_use, order);
        });
        auto wrong_rotation = q54_k4_attention_rotations;
        wrong_rotation.back() = {135, 1, 16};
        expect_refusal(context, "wrong Q54 modeled attention physical rotation", [&] {
            remap_q54_attention_schedule(canonical, order, 129, true, q54_k4_attention_alignments, wrong_rotation);
        });
        auto wrong_alignment = q54_k4_attention_alignments;
        wrong_alignment.back() = {129, 103, 28, 24};
        expect_refusal(context, "wrong Q54 modeled attention alignment", [&] {
            remap_q54_attention_schedule(canonical, order, 129, true, wrong_alignment, q54_k4_attention_rotations);
        });
        auto missing_fork = remap_q54_k4_delayed_attention(canonical, order);
        missing_fork.post_drops.at(110 - 3).clone = false;
        expect_refusal(context, "wrong Q54 modeled attention admission drop schedule", [&] {
            admit_q54_k4_delayed_attention(missing_fork);
        });
    }
    expect_refusal(context, eof_error, [&] { read_q54_refined_program(attention + '\0', context, profile, false); });
    attention.pop_back();
    expect_refusal(context, "short packed plan", [&] { read_q54_refined_program(attention, context, profile, false); });
}
