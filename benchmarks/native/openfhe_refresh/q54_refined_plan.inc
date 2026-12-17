// Refined plan checks shared by the generated sealed reader and parser fixtures.
constexpr uint32_t q54_refined_k4_rms_bytes = 721598, q54_refined_attention_bytes = 164972;
constexpr std::array<const char*, two_decode_phases> q54_refined_k4_rms_pins{{
    "3fa5704f1b60342ca7bc062608d2ce03eed3ad55b5079a8bed317df451695be3",
    "f18766b3e987193c43c3f06b9b0e198a4a45f7a45f7cf43f027446f81f8541bb",
    "f18766b3e987193c43c3f06b9b0e198a4a45f7a45f7cf43f027446f81f8541bb",
}};
// Both refined profiles use the same attention programs.
constexpr std::array<const char*, two_decode_phases> q54_refined_attention_pins{{
    "196ada714d459d094aecf0dea36a44ed62a1d36b0c0f9add89eec34922928525",
    "80e2c3421ed4219b9205ecfd8de8f9943aed737fb44cd8e9b98af5ce333bcc38",
    "b58a3b1301c3209eb3a2798d256657077471337a4b0bc6b539e10cd2f0c34f9b",
}};
constexpr char q54_refined_k4_rms_drop_pin[] = "dee5622c1ad443d2c338fcd8498cc8e29bf557e4879ac9ef214b74b131658806";
constexpr char q54_compact_k4_rms_drop_pin[] = "c986219a0f5f569c90b76666bc06a6986aab07561dfd81e624a5850c106d99bd";
constexpr char q54_refined_attention_graph_pin[] = "d2694092a8fc73a10009ede8866bda947c1bc04d7516e5b082917e3d049195ae";
constexpr auto q54_refined_k4_rms_schedule = q54_rms::detail::schedule_for(Q54RmsProfile::GeneratedK4);
constexpr std::array<unsigned, 3> q54_refined_rms_drop_counts{32, 22, 1};  // Output, left, right.

enum class Q54RmsAlignmentSide : uint16_t { Left = 1, Right = 2 };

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

class Q54RefinedRmsCensus {
public:
    explicit Q54RefinedRmsCensus(Q54RefinedRmsAlignments* alignments) : alignments_(alignments) {}

    void record_drop(uint16_t ssa, uint16_t edge, uint16_t owner, const PackedStep& step,
                     uint16_t source, uint16_t drop_input, uint16_t target, uint64_t word) {
        require(++drops_.at(edge) <= q54_refined_rms_drop_counts.at(edge),
                "wrong refined Q54 RMS ordered drop census");
        for (const auto field : {ssa, edge, owner, step.left, step.rhs, source, drop_input, target}) {
            append_u16_le(events_, field);
        }
        append_q54_le_word(events_, word);
    }

    void record_alignment(uint16_t ssa, const PackedStep& step, Q54RmsAlignmentSide side,
                          uint16_t owner, uint16_t source, uint16_t drop_input, uint16_t target, uint64_t word) {
        record_drop(ssa, static_cast<uint16_t>(side), owner, step, source, drop_input, target, word);
        if (alignments_) {
            alignments_->at(alignment_count_++) =
                {ssa, step.op, side, owner, step.left, step.rhs, source, drop_input, target, word};
        }
    }

    void check(const char* pin) const {
        require(drops_ == q54_refined_rms_drop_counts && generated_digest(events_) == pin,
                "wrong refined Q54 RMS ordered drop census");
    }

private:
    Q54RefinedRmsAlignments* alignments_;
    std::array<unsigned, 3> drops_{};
    std::size_t alignment_count_ = 0;
    std::string events_;
};

void check_q54_refined_rms_operands(const PackedPlan& plan, uint16_t terminal, uint16_t product_source) {
    const auto& align = plan.steps.at(45 - 1);
    require(align.op == PackedOp::Add && align.left == 44 && align.rhs == 36,
            "wrong refined Q54 RMS SSA45 operands");
    const auto& product = plan.steps.at(terminal - 2);
    require(product.op == PackedOp::Multiply && product.left == product_source && product.rhs == terminal - 2,
            "wrong refined Q54 RMS final product operands");
}

using Q54K4AttentionOrder = std::array<uint16_t, 143>;

Q54K4AttentionOrder q54_k4_attention_order() {
    // Refined quadratic factors fit in serialized order. The legacy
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

constexpr auto q54_compact_k4_attention_rotations = [] {
    auto rotations = q54_k4_attention_rotations;
    for (auto& [ssa, count, shift] : rotations) {
        if (shift == 64 || shift == 512) {
            count *= 2;
            shift /= 2;
        }
    }
    return rotations;
}();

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
            append_u16_le(graph, field);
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
    require(generated_digest(graph) == q54_refined_attention_graph_pin, "wrong refined Q54 attention SSA schedule");
}

Q54ReorderedAttention remap_q54_k4_delayed_attention(const PackedPlan& canonical, const Q54K4AttentionOrder& order) {
    require(order == q54_k4_attention_order(), "wrong refined Q54 attention execution order");
    check_q54_refined_attention(canonical);
    // Keep the window sum at product scale through all seven exact
    // doublings. Dropping at SSA136 would amplify its rounding by 128.
    const auto& rotations = canonical.rotation_basis == RotationBasis::Compact
        ? q54_compact_k4_attention_rotations : q54_k4_attention_rotations;
    return remap_q54_attention_schedule(canonical, order, 129, 143, true,
                                        q54_k4_attention_alignments, rotations, true);
}

void admit_q54_k4_delayed_attention(const Q54ReorderedAttention& attention) {
    const auto order = q54_k4_attention_order();
    require(attention.modeled.size() == order.size(), "wrong refined Q54 modeled attention admission layout");
    require(admit_q54_attention_schedule(attention, order, 0, {1, 2}, q54_block.score_towers()) == 313 &&
                admit_q54_attention_schedule(attention, order, 1, {1, 2}, q54_block.residual_towers()) == 290,
            "wrong refined Q54 modeled attention tower peak");
}

std::vector<uint32_t> q54_refined_indices(const CryptoContext<DCRTPoly>& context, bool rms,
                                          RotationBasis basis = RotationBasis::Standard) {
    std::vector<uint32_t> indices;
    for (const uint16_t rotation : {4, 32, 64, 256, 512, 2048}) {
        if ((rms || rotation != 2048) && physical_rotation_count(rotation, true, basis) == 1) {
            indices.push_back(context->FindAutomorphismIndex(rotation));
        }
    }
    return indices;
}

PackedPlan read_q54_refined_rms(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                               uint16_t operations, uint16_t product_source,
                               RotationBasis basis = RotationBasis::Standard) {
    constexpr PackedBlock unary_block{0, 0, false, true, true};
    auto plan = read_packed_plan(wire, context, q54_refined_indices(context, true, basis), refresh_slots, 0, unary_block,
                                 UnaryMode::Continuation, q54_source_towers, q54_norm_towers, 0, 114,
                                 {operations, 671, basis});
    pllm::openfhe::require_end_of_key_stream(wire);
    check_q54_refined_rms_operands(plan, operations, product_source);
    return plan;
}

PackedPlan read_q54_refined_k4_rms(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                  Q54RefinedRmsAlignments* alignments, RotationBasis basis = RotationBasis::Standard) {
    auto plan = read_q54_refined_rms(wire, context, q54_refined_k4_rms_schedule.terminal,
                                    q54_refined_k4_rms_schedule.product_source, basis);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const bool compact = basis == RotationBasis::Compact;
    const auto schedule = check_q54_delayed_rms_plan(plan, *params, compact
        ? Q54RmsProfile::GeneratedK4Compact48 : Q54RmsProfile::GeneratedK4);
    Q54RefinedRmsCensus census(alignments);
    for (const auto& site : schedule) {
        const auto& step = plan.steps.at(site.ssa - 1);
        if (site.edge == Q54RmsDropEdge::Output) {
            census.record_drop(site.ssa, 0, site.owner(), step, site.source, site.drop_input(), site.target, site.scalar);
        } else {
            const auto side = site.edge == Q54RmsDropEdge::Right ? Q54RmsAlignmentSide::Right
                                                                : Q54RmsAlignmentSide::Left;
            census.record_alignment(site.ssa, step, side, site.owner(), site.source, site.drop_input(), site.target,
                                    site.scalar);
        }
    }
    census.check(compact ? q54_compact_k4_rms_drop_pin : q54_refined_k4_rms_drop_pin);
    return plan;
}

PackedPlan read_q54_refined_attention(std::istream& wire, const CryptoContext<DCRTPoly>& context,
                                      RotationBasis basis = RotationBasis::Standard) {
    auto plan = read_packed_plan(wire, context, q54_refined_indices(context, false, basis), refresh_slots, 2, q54_block,
                                 UnaryMode::None, 0, q54_block.residual_towers() + 1, 0, 114, {143, 0, basis});
    pllm::openfhe::require_end_of_key_stream(wire);
    Q54ModeledAttentionSchedule::admit(plan, Q54AttentionProfile::RefinedPre64);
    // GeneratedQ54Plan owns canonical programs. Remap and admission check
    // the delayed schedule without altering the canonical cuts or coefficients.
    return plan;
}
