// Standalone fixture for the stock (non-delayed) fourfold tail. The pinned
// plan supplies the schedule and the plaintexts; ciphertexts and keys are
// public synthetic polynomials. Each row is an isolated operation window.
struct Q54TailSite {
    uint16_t ssa;
    uint32_t left_q, right_q, resident_q;
    bool alias;
    const PackedStep* step;

    auto shape() const {
        const auto chain = step->op == PackedOp::Rotate ? step->rhs : 0;
        return std::tuple{step->op, left_q, right_q, alias, chain, physical_rotation_count(chain, true)};
    }
};

std::vector<Q54TailSite> q54_tail_census(const PackedPlan& plan, bool silu) {
    constexpr auto message = "wrong Q54 stock tail schedule";
    const auto input = silu ? 9u : post_mlp_input_towers;
    require(plan.steps.size() == (silu ? 26 : 121) && plan.uses.size() == plan.steps.size() + 1, message);
    std::vector<uint32_t> uses(plan.uses.size());
    std::vector<uint32_t> basis{input};
    std::string edges;
    for (const auto& step : plan.steps) {
        const bool binary = is_binary(step.op);
        require(step.left < basis.size() && (!binary || step.rhs < basis.size()), message);
        const auto left = basis[step.left];
        const auto right = binary ? basis[step.rhs] : left;
        const bool drop = step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots;
        require(step.towers == std::min(left, right) - drop, message);
        for (const uint16_t word : {static_cast<uint16_t>(step.op), step.left, step.rhs}) {
            edges.push_back(static_cast<char>(word & 255));
            edges.push_back(static_cast<char>(word >> 8));
        }
        ++uses[step.left];
        if (binary) {
            ++uses[step.rhs];
        }
        basis.push_back(step.towers);
    }
    // Independent operation/edge pins derived from the generated continuation
    // tail, after the two fourfold RMS doublings have been removed.
    require(generated_digest(edges) == (silu
                ? "93ae8c154e407f514ace1f48374d1c1c2fb0506e695af6ff6a2fdca35c65c3e5"
                : "083166f2dfdffd1e3d8f1fc5e94a82e4b066a22007e5364c98f9b1385b37bf2f") &&
                uses == plan.uses && basis.back() == (silu ? 4u : post_mlp_norm_towers) &&
                std::all_of(uses.begin(), uses.end() - 1, [](auto count) { return count > 0; }),
            message);

    std::vector<Q54TailSite> sites;
    // The initializer-list keeps SiLU input backing after its SSA last use.
    uint32_t resident = input + (silu ? post_mlp_norm_towers + 9 : 0);
    for (uint16_t ssa = 1; ssa < basis.size(); ++ssa) {
        const auto& step = plan.steps[ssa - 1];
        const bool binary = is_binary(step.op);
        sites.push_back({ssa, basis[step.left], binary ? basis[step.rhs] : 0, resident,
                         binary && step.left == step.rhs, &step});
        resident += step.towers;
        const auto retire = [&](uint16_t id) {
            if (--uses[id] == 0 && !(silu && id == 0)) {
                resident -= basis[id];
            }
        };
        retire(step.left);
        if (binary) {
            retire(step.rhs);
        }
    }
    require(resident == basis.back() + (silu ? input + post_mlp_norm_towers + 9 : 0), message);
    return sites;
}

void check_q54_tail_census_refusals(const PackedPlan& plan, const CryptoContext<DCRTPoly>& context) {
    auto bad = plan;
    bad.steps[2].rhs = 1;  // Change aliasing without changing the Q path.
    ++bad.uses[1];
    --bad.uses[2];
    expect_refusal(context, "wrong Q54 stock tail schedule", [&] { q54_tail_census(bad, false); });
    bad = plan;
    std::swap(bad.steps[119].left, bad.steps[119].rhs);  // Same unordered shape, wrong alignment order.
    expect_refusal(context, "wrong Q54 stock tail schedule", [&] { q54_tail_census(bad, false); });
    bad = plan;
    ++bad.steps[2].towers;
    expect_refusal(context, "wrong Q54 stock tail schedule", [&] { q54_tail_census(bad, false); });
    bad = plan;
    ++bad.uses[0];
    expect_refusal(context, "wrong Q54 stock tail schedule", [&] { q54_tail_census(bad, false); });
}

struct Q54TailWindow {
    alloc::Step step;
    std::size_t resident_bytes;
    std::size_t scratch_upper;
    std::size_t shared_upper;
    uint32_t output_q;
};

constexpr std::size_t q54_tail_live_cap = 1268 * alloc::mib;

Q54TailWindow q54_tail_window(uint32_t resident_q, uint32_t output_q, bool switches, std::size_t slots_bytes = 0,
                             uint32_t resident_limbs_in_peak = 0, bool in_place = false) {
    const auto step = alloc::end_step();
    const auto resident = 2 * resident_q * alloc::mib;
    const auto credit = resident_limbs_in_peak * alloc::mib;
    require(step.peak >= alloc::fixed_bytes + credit, "Q54 stock tail missing retained limb charge");
    const auto scratch = step.peak + slots_bytes - credit;
    // No provenance hooks inside stock HYBRID: all dynamic bytes form a
    // conservative bound on either partition. These bounds are not additive.
    const auto shared = switches ? scratch - alloc::fixed_bytes : 0;
    const auto payload_growth = in_place ? 0 : 2 * output_q * alloc::mib;
    require(resident <= q54_tail_live_cap && payload_growth <= q54_tail_live_cap - resident &&
                alloc::joint_attention_scratch_fits(scratch) && shared <= q54_rms_partition::shared_cap,
            "Q54 stock tail allocation exceeds a live, arithmetic or shared cap");
    return {step, resident, scratch + alloc::persistent_rms_audit_bytes, shared, output_q};
}

void print_q54_tail_window(uint16_t phase, const char* stage, const char* window, uint32_t record,
                           uint32_t op, uint32_t left_q, uint32_t right_q, bool alias, uint32_t shift, uint32_t repeats,
                           const Q54TailWindow& row) {
    std::printf("Q54 stock tail allocation phase=%u stage=%s window=%s record=%u op=%u left_q=%u right_q=%u "
                "alias=%u shift=%u repeats=%u output_q=%u resident_bytes=%zu peak_bytes=%zu births=%zu limb_births=%zu "
                "arithmetic_upper=%zu shared_upper=%zu fixed_bytes=%zu rms_audit_bytes=%zu "
                "live_cap=%zu arithmetic_cap=%zu shared_cap=%zu\n",
                phase, stage, window, record, op, left_q, right_q, static_cast<unsigned>(alias), shift, repeats,
                row.output_q, row.resident_bytes, row.step.peak, row.step.births, row.step.limb_births, row.scratch_upper,
                row.shared_upper, alloc::fixed_bytes, alloc::persistent_rms_audit_bytes, q54_tail_live_cap, alloc::scratch_cap,
                q54_rms_partition::shared_cap);
    std::fflush(stdout);
}

void check_q54_tail_drop(const CryptoContext<DCRTPoly>& context, Ciphertext<DCRTPoly>& result, uint32_t raw_q) {
    auto retained = q54_endpoint_ids(result);
    const auto* owner = result.get();
    context->GetScheme()->ModReduceInternalInPlace(result, 1);
    result = canonical_continuation(context, std::move(result), raw_q - 1);
    retained[0][raw_q - 1] = retained[1][raw_q - 1] = 0;
    require(result.get() == owner && q54_endpoint_ids(result) == retained, "Q54 stock tail drop replaced backing");
    check_q54_live_limbs(retained[0], retained[1]);
}

void retire_q54_tail_result(Ciphertext<DCRTPoly>& result) {
    const std::weak_ptr<CiphertextImpl<DCRTPoly>> publication = result;
    result.reset();
    require(publication.expired(), "Q54 stock tail publication survived retirement");
}

void check_q54_tail_stock_site(const CryptoContext<DCRTPoly>& context, const std::string& tag, uint16_t phase,
                               const char* stage, const Q54TailSite& site, bool silu, bool consume_before_drop = false) {
    const auto& [ssa, left_q, right_q, resident_q, alias, record] = site;
    const auto& step = *record;
    const auto op = step.op;
    const bool drop = op == PackedOp::Multiply || op == PackedOp::MultiplySlots;
    const auto q = right_q ? std::min(left_q, right_q) : left_q;
    auto left = q54_allocation_operand(context, tag, step.left, left_q);
    auto right = right_q && !alias ? q54_allocation_operand(context, tag, step.rhs, right_q) : Ciphertext<DCRTPoly>{};
    const auto& rhs = alias ? left : right;
    // Other SSA values are priced by the checked census. Keep these caller
    // owners physically alive as well, including the initializer-list alias.
    const auto normalized = silu || consume_before_drop || (left_q == 2 && right_q == 20)
        ? q54_allocation_operand(context, tag, 130, post_mlp_norm_towers) : Ciphertext<DCRTPoly>{};
    const auto held_up = silu ? q54_allocation_operand(context, tag, 131, 9) : Ciphertext<DCRTPoly>{};
    auto held_gate = !silu ? Ciphertext<DCRTPoly>{}
        : step.left == 0 ? left : right_q && step.rhs == 0 ? right : q54_allocation_operand(context, tag, 0, 9);
    const std::weak_ptr<CiphertextImpl<DCRTPoly>> left_owner = left, right_owner = right;

    alloc::begin(alloc::Arm::stock);
    const auto left_ids = q54_endpoint_ids(left, false);
    const auto right_ids = rhs ? q54_endpoint_ids(rhs, false) : std::array<LimbIds, 2>{};
    alloc::start_step(alloc::Phase::stock);
    const auto start = alloc::event();
    const auto repeats = op == PackedOp::Rotate ? physical_rotation_count(step.rhs, true) : 0;
    const auto shift = repeats ? step.rhs / repeats : 0;
    Ciphertext<DCRTPoly> result;
    switch (op) {
        case PackedOp::Add: result = context->EvalAdd(left, rhs); break;
        case PackedOp::Multiply: result = context->EvalMult(left, rhs); break;
        case PackedOp::AddScalar: result = context->EvalAdd(left, step.coefficients.front()); break;
        case PackedOp::MultiplySlots:
            result = context->EvalMult(left, context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel()));
            break;
        case PackedOp::Negate: result = context->EvalNegate(left); break;
        case PackedOp::Rotate:
            result = context->EvalRotate(left, shift);
            for (unsigned i = 1; i < repeats; ++i) {
                result = context->EvalRotate(result, shift);
            }
            break;
        case PackedOp::AddSlots: {
            auto plaintext = context->MakeCKKSPackedPlaintext(step.coefficients, 1, left->GetLevel());
            result = context->EvalAdd(left, plaintext);
            break;
        }
    }
    const auto raw_ids = q54_endpoint_ids(result, true, start);
    check_packed_ciphertext_state(context, result, q, 1u + drop, result->GetScalingFactor(), true);
    require(result.use_count() == 1 && result->GetKeyTag() == tag &&
                 q54_endpoint_ids(left, false) == left_ids &&
                (!rhs || q54_endpoint_ids(rhs, false) == right_ids),
            "Q54 stock tail changed a borrowed operand or produced the wrong result state");
    check_q54_live_limbs(raw_ids[0], raw_ids[1]);
    if (!drop) {
        result = canonical_continuation(context, std::move(result), step.towers);
    }
    const auto eval = q54_tail_window(resident_q, drop ? 0 : step.towers, op == PackedOp::Multiply || repeats);
    const auto switch_min = q + q54_ssa15_p;
    require(eval.step.limb_births >= 2 * q * std::max(1u, repeats) + repeats * switch_min +
                (op == PackedOp::Multiply ? q + switch_min : 0),
            "Q54 stock tail misses result, third product component or HYBRID backing");
    if (consume_before_drop) {
        left.reset();
        right.reset();
        require(left_owner.expired() && right_owner.expired(), "Q54 gated product kept consumed operands alive");
    }
    Q54TailWindow reduction{};
    if (drop) {
        alloc::start_step(alloc::Phase::output);
        check_q54_tail_drop(context, result, q);
        reduction = q54_tail_window(resident_q - (consume_before_drop ? left_q + right_q : 0), step.towers, false);
        require(reduction.step.limb_births >= 2 * (q - 1), "Q54 stock tail misses drop scratch backing");
    }
    require(alloc::seal(alloc::Arm::stock) == std::max(eval.step.peak, reduction.step.peak),
            "Q54 stock tail allocation escaped the measured windows");
    left.reset();
    right.reset();
    if (held_gate) {
        // A use of SSA zero retires its SSA handle without consuming the
        // initializer-list backing. Its separate handle lives through return.
        require(held_gate.use_count() == 1 && (step.left != 0 || !left_owner.expired()) &&
                    (!right_q || alias || step.rhs != 0 || !right_owner.expired()),
                "Q54 stock SiLU lost its held gate owner");
        retire_q54_tail_result(held_gate);
    }
    require(left_owner.expired() && right_owner.expired(), "Q54 stock tail operand survived retirement");
    retire_q54_tail_result(result);
    alloc::require_retired(alloc::Arm::stock);
    print_q54_tail_window(phase, stage, "eval", ssa, static_cast<unsigned>(op), left_q, right_q, alias, shift, repeats, eval);
    if (drop) {
        print_q54_tail_window(phase, stage, "drop", ssa, static_cast<unsigned>(op), q, 0, false, 0, 0, reduction);
    }
}

void check_q54_tail_dense(const CryptoContext<DCRTPoly>& context, const std::string& tag, uint16_t phase,
                          const char* stage, const double* diagonals, uint32_t width, uint32_t q,
                          uint32_t caller_q, uint32_t rows, uint32_t held_q = 0) {
    constexpr auto stride = PackedBlock::feature_stride;
    constexpr auto babies = PackedBlock::baby_count;
    constexpr auto tile_width = refresh_slots / stride;
    constexpr auto slots_bytes = refresh_slots * sizeof(double);
    // Find a nonzero term that actually adds to an accumulator after a
    // giant rotation. Traverse in the provider's descending-giant order.
    uint32_t diagonal = width;
    bool previous_giant = false;
    for (uint32_t giant = width / babies; giant-- > 0 && diagonal == width;) {
        bool populated = false;
        for (uint32_t baby = 0; baby < babies; ++baby) {
            const auto i = giant * babies + baby;
            const auto* coefficients = diagonals + i * tile_width;
            if (std::any_of(coefficients, coefficients + tile_width, [](double x) { return x != 0; })) {
                populated = true;
                if (previous_giant && baby != 0) {
                    diagonal = i;
                    break;
                }
            }
        }
        previous_giant |= populated;
    }
    require(diagonal < width, "Q54 stock dense schedule has no term after a giant rotation");
    const auto source = q54_allocation_operand(context, tag, 0, q);
    const auto predecessor = q54_allocation_operand(context, tag, babies - 2, q);
    const auto held = held_q ? q54_allocation_operand(context, tag, width + 1, held_q) : Ciphertext<DCRTPoly>{};
    const auto term_input = q54_allocation_operand(context, tag, diagonal % babies, q);
    auto sum = q54_allocation_operand(context, tag, width, q);
    const auto scale = sum->GetScalingFactor();
    sum->SetNoiseScaleDeg(2);
    sum->SetScalingFactor(scale * scale);

    alloc::begin(alloc::Arm::stock);
    const auto source_ids = q54_endpoint_ids(source, false);
    const auto predecessor_ids = q54_endpoint_ids(predecessor, false);
    const auto term_input_ids = q54_endpoint_ids(term_input, false);
    const auto held_ids = held ? q54_endpoint_ids(held, false) : std::array<LimbIds, 2>{};
    const auto sum_ids = q54_endpoint_ids(sum, false);
    const auto rotate = [&](const Ciphertext<DCRTPoly>& input, uint32_t shift, uint32_t degree,
                            uint32_t resident, std::size_t live_slots) {
        alloc::start_step(alloc::Phase::stock);
        auto result = context->EvalRotate(input, shift);
        check_packed_ciphertext_state(context, result, q, degree, input->GetScalingFactor(), true);
        const auto ids = q54_endpoint_ids(result);
        check_q54_live_limbs(ids[0], ids[1]);
        const auto row = q54_tail_window(resident, q, true, live_slots);
        require(row.step.limb_births >= 3 * q + q54_ssa15_p, "Q54 stock dense rotation missed HYBRID backing");
        retire_q54_tail_result(result);
        return row;
    };
    const auto baby = rotate(predecessor, stride, 1, caller_q + (babies - 1) * q, 0);
    const auto resident = caller_q + (babies + 1) * q;
    const auto giant = rotate(sum, stride * babies, 2, resident, slots_bytes);

    Ciphertext<DCRTPoly> next_sum;
    Q54TailWindow term_row{}, sum_row{}, drop_row{};
    {
        alloc::start_step(alloc::Phase::stock);
        std::vector<double> slots(refresh_slots);
        const auto* coefficients = diagonals + diagonal * tile_width;
        for (uint32_t feature = 0; feature < tile_width; ++feature) {
            std::fill_n(slots.begin() + feature * stride, rows, coefficients[feature]);
        }
        // Keep old sum, plaintext and term alive through EvalAdd, as in
        // accumulate_dense_projection's assignment expression.
        {
            const auto plaintext = context->MakeCKKSPackedPlaintext(slots, 1, source->GetLevel());
            auto term = context->EvalMult(term_input, plaintext);
            const auto plain_ids = q54_limb_ids(plaintext->GetElement<DCRTPoly>());
            const auto term_ids = q54_endpoint_ids(term);
            check_q54_live_limbs(plain_ids, term_ids[0], term_ids[1]);
            term_row = q54_tail_window(resident, q, false);
            require(term_row.step.limb_births >= 3 * q, "Q54 stock dense term missed encode or term backing");

            alloc::start_step(alloc::Phase::stock);
            next_sum = context->EvalAdd(sum, term);
            require(q54_endpoint_ids(term) == term_ids && q54_endpoint_ids(sum, false) == sum_ids,
                    "Q54 stock dense sum changed a borrowed operand");
            const auto next_ids = q54_endpoint_ids(next_sum);
            check_q54_live_limbs(plain_ids, term_ids[0], term_ids[1], next_ids[0], next_ids[1]);
            // The term's witnessed backing was resident for the entire add.
            sum_row = q54_tail_window(resident + q, q, false, 0, 2 * q);
            require(sum_row.step.limb_births >= 2 * q, "Q54 stock dense sum missed result backing");
            retire_q54_tail_result(sum);
            retire_q54_tail_result(term);
        }
        require(q54_endpoint_ids(source, false) == source_ids &&
                    q54_endpoint_ids(predecessor, false) == predecessor_ids &&
                    q54_endpoint_ids(term_input, false) == term_input_ids &&
                    (!held || q54_endpoint_ids(held, false) == held_ids),
                "Q54 stock dense evaluation changed caller backing");
        check_packed_ciphertext_state(context, next_sum, q, 2, scale * scale, false);
        alloc::start_step(alloc::Phase::output);
        check_q54_tail_drop(context, next_sum, q);
        // The Q-1 survivors remain resident throughout the in-place drop.
        drop_row = q54_tail_window(resident, q - 1, false, 0, 2 * (q - 1), true);
        require(drop_row.step.limb_births >= 2 * (q - 1), "Q54 stock dense drop missed scratch backing");
    }
    require(alloc::seal(alloc::Arm::stock) ==
                std::max({baby.step.peak, giant.step.peak, term_row.step.peak, sum_row.step.peak, drop_row.step.peak}),
            "Q54 stock dense allocation escaped the measured windows");
    retire_q54_tail_result(next_sum);
    alloc::require_retired(alloc::Arm::stock);
    print_q54_tail_window(phase, stage, "baby", babies - 1, unsigned(PackedOp::Rotate), q, 0, false, stride, 1, baby);
    print_q54_tail_window(phase, stage, "giant", diagonal / babies, unsigned(PackedOp::Rotate), q, 0, false,
                          stride * babies, 1, giant);
    print_q54_tail_window(phase, stage, "encode_term", diagonal, unsigned(PackedOp::MultiplySlots), q, 0,
                          false, 0, 0, term_row);
    print_q54_tail_window(phase, stage, "sum", diagonal, unsigned(PackedOp::Add), q, q, false, 0, 0, sum_row);
    print_q54_tail_window(phase, stage, "in_place_drop", diagonal, unsigned(PackedOp::MultiplySlots), q, 0,
                          false, 0, 0, drop_row);
}

void check_q54_tail_shapes(const CryptoContext<DCRTPoly>& context, const std::string& tag, uint16_t phase,
                          const char* stage, const std::vector<Q54TailSite>& census, bool silu) {
    std::map<decltype(census.front().shape()), const Q54TailSite*> representatives;
    for (const auto& site : census) {
        auto [entry, fresh] = representatives.emplace(site.shape(), &site);
        if (!fresh && entry->second->resident_q < site.resident_q) {
            entry->second = &site;
        }
    }
    require(representatives.size() == (silu ? 19 : 44), "wrong Q54 stock tail shape coverage");
    for (const auto& [shape, site] : representatives) {
        // The initial Q20 square is executed first, independently of sorting.
        if (silu || site->ssa != 3) {
            check_q54_tail_stock_site(context, tag, phase, stage, *site, silu);
        }
    }
    std::printf("Q54 stock tail census phase=%u stage=%s records=%zu shapes=%zu\n",
                phase, stage, census.size(), representatives.size());
    std::fflush(stdout);
}

void check_q54_tail_allocations(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
    check_q54_modeled_attention_profile(context);
    auto plan = [&] {
        auto wire = open_fixture(plan_path);
        auto parsed = read_generated_q54_plan(wire, context, false, false, true);
        require(wire.eof() && !wire.bad(), "Q54 tail allocation plan did not consume exact EOF");
        check_q54_bound_parameters(parsed, context);
        return parsed;
    }();
    check_q54_tail_census_refusals(plan.residual_normalization.at(0), context);
    std::array<std::vector<Q54TailSite>, two_decode_phases> rms;
    for (uint16_t phase = 0; phase < rms.size(); ++phase) {
        rms[phase] = q54_tail_census(plan.residual_normalization.at(phase), false);
    }
    const auto silu = q54_tail_census(plan.silu, true);
    // Keep the pinned tail tables, not the large prefix/attention tables.
    plan.normalization.clear();
    plan.qkv.clear();
    plan.attention.clear();

    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    using Context = CryptoContextImpl<DCRTPoly>;
    alloc::enable();
    {
        // One public allocation-shape fixture, reused by the stock registry.
        // No key generation, import, qualification or numeric HE claim.
        const auto key = q54_public_hybrid_key(context, *params, tag);
        struct ClearKeys {
            const std::string& tag;
            ~ClearKeys() {
                Context::ClearEvalMultKeys(tag);
                Context::ClearEvalAutomorphismKeys(tag);
            }
        } clear{tag};
        Context::InsertEvalMultKey({key}, tag);
        auto rotations = std::make_shared<std::map<uint32_t, EvalKey<DCRTPoly>>>();
        for (uint32_t shift : {32u, 64u, 256u, 512u, 2048u}) {
            rotations->emplace(context->FindAutomorphismIndex(shift), key);
        }
        Context::InsertEvalAutomorphismKey(rotations, tag);

        for (uint16_t phase = 0; phase < rms.size(); ++phase) {
            check_q54_tail_stock_site(context, tag, phase, "rms", rms[phase][2], false);
        }
        constexpr auto width = refresh_slots / PackedBlock::feature_stride;
        constexpr auto tile_q = post_mlp_input_towers;
        const auto kv_q = q54_block.score_towers() + q54_block.value_towers();
        const PackedStep attention_skip{PackedOp::Add, 0, 1, tile_q, {}};
        const PackedStep gated_product{PackedOp::Multiply, 0, 1, 3, {}};
        const PackedStep final_skip{PackedOp::Add, 0, 1, entry_towers, {}};
        for (uint16_t phase = 0; phase < rms.size(); ++phase) {
            const auto rows = q54_phase_shape(phase).rows;
            check_q54_tail_shapes(context, tag, phase, "rms", rms[phase], false);
            check_q54_tail_shapes(context, tag, phase, "silu", silu, true);
            check_q54_tail_stock_site(context, tag, phase, "attention_skip",
                                       {0, tile_q, tile_q, 2 * tile_q, false, &attention_skip}, false);
            check_q54_tail_stock_site(context, tag, phase, "gated_product",
                                       {0, 4, 9, 4 + 9 + post_mlp_norm_towers, false, &gated_product}, false, true);
            check_q54_tail_stock_site(context, tag, phase, "final_skip",
                                       {0, entry_towers, tile_q, entry_towers + tile_q + post_mlp_norm_towers,
                                        false, &final_skip}, false);
            const auto output_q = q54_block.residual_towers() + 1;
            check_q54_tail_dense(context, tag, phase, "output0", plan.output_projection.data(), PackedBlock::width,
                                  output_q, kv_q + q54_block.score_towers(), rows);
            check_q54_tail_dense(context, tag, phase, "output1",
                                  plan.output_projection.data() + width * PackedBlock::width, PackedBlock::width,
                                  output_q, kv_q + tile_q, rows);
            check_q54_tail_stock_site(context, tag, phase, "output1_tile_add",
                                       {0, tile_q, tile_q, kv_q + PackedBlock::baby_count * output_q + 2 * tile_q,
                                        false, &attention_skip}, false);
            check_q54_tail_dense(context, tag, phase, "gate", plan.mlp[0].data(), width, post_mlp_norm_towers, 0, rows);
            check_q54_tail_dense(context, tag, phase, "up", plan.mlp[1].data(), width, post_mlp_norm_towers, 9, rows, 9);
            check_q54_tail_dense(context, tag, phase, "down", plan.mlp[2].data(), width, 3, post_mlp_norm_towers,
                                  rows, post_mlp_norm_towers);
        }
    }
    alloc::disable();
    check_no_keys(context);
}
