// Allocation-only witnesses for the pinned generated K4 RMS. The public
// operands model backing and metadata, not the encrypted values at these SSAs.
constexpr std::size_t q54_k4_rms_terminal = 102;
constexpr std::size_t q54_k4_rms_fixed = alloc::observer_bytes + alloc::arena_bytes +
                                        (q54_k4_rms_terminal + 1) * (4 + 16);
constexpr std::size_t q54_k4_rms_fixed_delta = q54_k4_rms_fixed - alloc::rms_fixed_bytes;
constexpr std::size_t q54_k4_rms_extra = q54_k4_rms_fixed_delta + alloc::persistent_rms_audit_bytes;
static_assert(q54_k4_rms_fixed_delta == 600 && q54_rms_key_limbs == 296);

constexpr std::array<Q54RmsLiveOwner, 5> q54_k4_rms_live43{{
    {4, 54, 101}, {35, 52, 86}, {36, 52, 45}, {40, 51, 87}, {42, 50, 47},
}};
constexpr std::array<Q54RmsLiveOwner, 6> q54_k4_rms_live45{{
    {4, 54, 101}, {35, 52, 86}, {36, 52, 45}, {40, 51, 87}, {42, 50, 47}, {44, 50, 45},
}};
constexpr std::array<Q54RmsLiveOwner, 8> q54_k4_rms_live73{{
    {4, 54, 101}, {35, 52, 86}, {40, 51, 87}, {45, 50, 89},
    {58, 50, 92}, {60, 48, 79}, {66, 49, 74}, {72, 49, 73},
}};

void check_q54_k4_rms_allocation_schedule(const PackedPlan& norm, const CryptoParametersCKKSRNS& params) {
    const auto schedule = check_q54_delayed_rms_plan(norm, params, Q54RmsProfile::GeneratedK4);
    require(schedule.terminal == q54_k4_rms_terminal, "wrong K4 RMS allocation terminal");
    const auto towers = [&](unsigned ssa) { return Q54DelayedRms::towers(norm, ssa, schedule.terminal); };
    std::array<uint16_t, q54_k4_rms_terminal + 1> last{};
    for (uint16_t ssa = 1; ssa <= schedule.terminal; ++ssa) {
        const auto& step = norm.steps.at(ssa - 1);
        last.at(step.left) = ssa;
        if (is_binary(step.op))
            last.at(step.rhs) = ssa;
    }
    require(last[4] == 101 && last[6] == 7 && towers(4) == 54 && towers(6) == 54,
            "wrong K4 RMS early owner retirement");
    const auto live = [&](unsigned ssa, const auto& visit) {
        std::size_t held = 0;
        for (uint16_t owner = 0; owner < ssa; ++owner) {
            if (last[owner] < ssa)
                continue;
            const auto q = towers(owner);
            visit(owner, q, last[owner]);
            held += 2 * q;
        }
        return held;
    };
    const auto check_owners = [&](unsigned ssa, const auto& owners, std::size_t expected_held) {
        std::size_t n = 0;
        const auto held = live(ssa, [&](auto owner, auto q, auto end) {
            require(n < owners.size() && owners[n].ssa == owner && owners[n].towers == q && owners[n].last == end &&
                        Q54DelayedRms::degree(owner, schedule.terminal) == 1,
                    "wrong K4 RMS allocation live owner ledger");
            ++n;
        });
        require(n == owners.size() && held == expected_held, "wrong K4 RMS allocation held inventory");
    };
    check_owners(43, q54_k4_rms_live43, 518);
    check_owners(45, q54_k4_rms_live45, 618);
    check_owners(73, q54_k4_rms_live73, 806);
    unsigned widest = 0, peak_live = 0, products = 0, right_clones = 0;
    for (const auto& site : schedule) {
        if (site.edge == Q54RmsDropEdge::Output)
            continue;
        const auto& step = norm.steps.at(site.ssa - 1);
        if (site.edge == Q54RmsDropEdge::Right) {
            ++right_clones;
            require(site.ssa == 45 && step.op == PackedOp::Add && site.left == 44 && site.right == 36 &&
                        site.source == 52 && site.drop_input() == 51 && site.target == 50,
                    "wrong K4 RMS right clone");
        }
        if (step.op == PackedOp::Multiply) {
            ++products;
            const auto held = live(site.ssa, [](auto, auto, auto) {});
            widest = std::max(widest, site.target);
            require(site.ssa == 43 || site.target < 51, "uncovered K4 RMS widest aligned product");
            require(site.ssa == 73 || held < 806, "uncovered K4 RMS highest-residency aligned product");
            peak_live = std::max(peak_live, static_cast<unsigned>(held));
            if (site.ssa == 43 || site.ssa == 73) {
                const auto widest_site = site.ssa == 43;
                require(site.edge == Q54RmsDropEdge::Left && site.left == (widest_site ? 35u : 58u) &&
                            site.right == (widest_site ? 40u : 72u) && site.source == (widest_site ? 52u : 50u) &&
                            site.target == (widest_site ? 51u : 49u) && step.towers == site.target - 1,
                        "wrong K4 RMS aligned product edge");
            }
        }
    }
    require(products == 6 && right_clones == 1 && widest == 51 && peak_live == 806,
            "wrong K4 RMS allocation alignment census");
}

// Stock RelinearizeInPlace has the same HYBRID phases as stock EvalMult,
// but all three raw components enter the window and the down outputs die
// before cv.resize(2). Audit each birth range before assigning its pool.
std::optional<rms_partition::Bounds> replay_q54_k4_rms_relinearize(
    const alloc::LimbJournal& journal, const rms_partition::Window& window, const alloc::Step& step,
    const RmsEndpoint& output, const RmsEndpoint& raw, const LimbIds& third, std::size_t q, std::size_t resident) {
    namespace rp = rms_partition::detail;
    constexpr std::size_t p = q54_ssa15_p;
    const auto extended = q + p;
    const auto births = 6 * extended + 2 * (p + 3 * q);
    const auto scratch = rp::inspect(journal, window, step, births, resident + 3 * q, q);
    if (!scratch || output != raw || window.import_finished >= window.start || (q != 49 && q != 51))
        return std::nullopt;

    uint64_t previous = 0;
    for (const auto& part : {raw[0], raw[1], third}) {
        for (std::size_t t = 0; t < part.size(); ++t) {
            const auto id = part[t];
            if (t >= q) {
                if (id)
                    return std::nullopt;
                continue;
            }
            const auto* row = rp::find(journal, id);
            if (id <= previous || !row || !rp::live(*row, window.start))
                return std::nullopt;
            previous = id;
        }
    }
    rp::Cursor cursor{scratch->begin, window.finish};
    auto ready = window.start;
    std::array<rp::Rows, 2> digits{};
    for (std::size_t i = 0; i < digits.size(); ++i) {
        const auto count = i == 0 ? 27 : q - 27;
        const auto partition = cursor.take(count, ready);
        const auto complement = cursor.take(extended - count, ready);
        digits[i] = cursor.take(extended, ready);
        ready = cursor.retire(complement, (cursor.next - 1)->birth);
        ready = cursor.retire(partition, ready);
    }
    const rp::Rows digit_work{scratch->begin, cursor.next};
    const std::array<rp::Rows, 2> extension{cursor.take(extended, ready), cursor.take(extended, ready)};
    std::array<rp::Rows, 2> basis_work{};
    std::array<const alloc::LimbLifetime*, 2> fills{};
    for (std::size_t i = 0; i < basis_work.size(); ++i) {
        const auto part_p = cursor.take(p, ready);
        const auto basis = cursor.take(q, ready);
        basis_work[i] = {part_p.begin, basis.end};
        ready = cursor.retire(part_p, (cursor.next - 1)->birth);
        fills[i] = cursor.next;
        for (std::size_t t = 0; t < q; ++t) {
            const auto minus = cursor.take(1, ready);
            const auto times = cursor.take(1, ready);
            ready = cursor.retire(minus, times.begin->birth);
        }
        ready = cursor.retire(basis, ready);
        ready = cursor.retire(extension[i], ready);
    }
    const auto digits_end = std::max(cursor.retire(digits[0], ready), cursor.retire(digits[1], ready));
    auto down_end = digits_end;
    for (const auto* fill : fills) {
        for (std::size_t t = 0; t < q; ++t)
            down_end = std::max(down_end, cursor.retire({fill + 2 * t + 1, fill + 2 * t + 2}, digits_end));
    }
    for (std::size_t t = 0; t < q; ++t) {
        const auto death = rp::find(journal, third[t])->death;
        if (death <= down_end || death >= window.finish)
            return std::nullopt;
    }
    for (const auto& part : raw) {
        for (std::size_t t = 0; t < q; ++t) {
            if (!rp::live(*rp::find(journal, part[t]), window.finish))
                return std::nullopt;
        }
    }
    if (!cursor.valid || cursor.next != scratch->end)
        return std::nullopt;

    rp::Peaks peaks;
    peaks.observe(3 * q, 0);
    for (auto* event = scratch->begin; event != scratch->end; ++event) {
        std::size_t arithmetic = 3 * q, hybrid = 0;
        for (auto* row = scratch->begin; row <= event; ++row) {
            if (rp::live(*row, event->birth)) {
                const bool shared = digit_work.contains(row) || basis_work[0].contains(row) ||
                                    basis_work[1].contains(row);
                arithmetic += !shared;
                hybrid += shared;
            }
        }
        peaks.observe(arithmetic, hybrid);
    }
    return rp::make_bounds(step, peaks, resident, 2 * q, q54_k4_rms_extra);
}

void check_q54_k4_rms_allocations(const char* path, const CryptoContext<DCRTPoly>& context) {
    check_q54_modeled_attention_profile(context);
    check_q54_rms_alignment_profile();
    check_no_keys(context);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    // Retire all decoded public inputs before starting the one-shot journal.
    for (const auto& input : read_q54_k4_rms_inputs(path, context))
        check_q54_k4_rms_allocation_schedule(input.norm, *params);

    const std::string tag(32, 'a');
    alloc::enable();
    alloc::begin(alloc::Arm::rms);
    auto keys = q54_ssa15_public_keys(context, *params, tag);
    const auto& key = keys.at(q54_ssa15_index);
    const auto key_ids = q54_rms_key_ids(key);
    const auto key_ready = alloc::rms_mark();
    std::printf("Q54 K4 RMS allocation witness phases=3 public_synthetic=1 fixed_slots=103 "
                "fixed_bytes=%zu audit_bytes=%zu sites=43,45,73 accounting=independent "
                "arithmetic_cap_mib=416 hybrid_cap_mib=296\n",
                q54_k4_rms_fixed, alloc::persistent_rms_audit_bytes);
    require(std::fflush(stdout) == 0, "K4 RMS allocation header flush failed");

    const auto trial = [&](unsigned ssa, const auto& owners, unsigned source, unsigned from,
                           unsigned q, unsigned other, std::size_t held, bool right) {
        std::array<Ciphertext<DCRTPoly>, q54_k4_rms_terminal + 1> values{};
        std::array<RmsEndpoint, q54_k4_rms_terminal + 1> generations{};
        const auto scale = [&](unsigned towers) { return params->GetScalingFactorReal(54 - towers); };
        const auto big = [&](unsigned towers) { return params->GetScalingFactorRealBig(54 - towers); };
        const auto state = [&](const auto& value, unsigned towers, unsigned degree, double factor,
                               unsigned components = 2) {
            check_q54_attention_owner(context, *params, tag, value, {towers, degree}, 1, components, factor);
            for (const auto& part : std::as_const(*value).GetElements())
                check_q54_ssa15_basis(part, *params, towers, false);
        };
        for (const auto& owner : owners) {
            auto& value = values[owner.ssa];
            value = q54_allocation_operand(context, tag, owner.ssa, owner.towers);
            state(value, owner.towers, 1, scale(owner.towers));
            generations[owner.ssa] = q54_endpoint_ids(value);
        }
        Ciphertext<DCRTPoly> aligned, result;
        RmsEndpoint aligned_ids{}, result_ids{};
        LimbIds third{};
        const auto cover = [&] {
            check_q54_rms_limb_cover<806 + 296 + 5 * 54>(key, key_ids, [&](const auto& append) {
                const auto add = [&](const auto& value, const auto& ids, const LimbIds* extra = nullptr) {
                    require((value ? value->GetElements().size() : 0) ==
                                (ids[0][0] ? (extra && (*extra)[0] ? 3u : 2u) : 0u) &&
                                (!value || value.use_count() == 1), "wrong K4 RMS allocation owner");
                    if (value) {
                        const auto& parts = std::as_const(*value).GetElements();
                        require(q54_limb_ids(parts[0]) == ids[0] && q54_limb_ids(parts[1]) == ids[1] &&
                                    (parts.size() != 3 || q54_limb_ids(parts[2]) == *extra),
                                "stale K4 RMS allocation generation");
                    }
                    for (const auto& part : ids)
                        append(part);
                    if (extra)
                        append(*extra);
                };
                for (std::size_t i = 0; i < values.size(); ++i)
                    add(values[i], generations[i]);
                add(aligned, aligned_ids);
                add(result, result_ids, &third);
            });
        };
        const auto retire = [&](auto& value, auto& ids) {
            const std::weak_ptr<CiphertextImpl<DCRTPoly>> weak(value);
            const auto start = alloc::event();
            value.reset();
            const auto end = alloc::event();
            require(weak.expired(), "K4 RMS allocation owner survived retirement");
            for (const auto& part : ids) {
                for (auto id : part) {
                    if (id) {
                        const auto death = q54_rms_lifetime(id).death;
                        require(start < death && death <= end, "wrong K4 RMS allocation retirement generation");
                    }
                }
            }
            ids = {};
        };
        const auto call = [&](const char* operation, const auto& run) {
            cover();
            return q54_upstream_call(operation, key_ready, run);
        };
        const auto report = [&](const auto& window, unsigned towers, std::size_t entering,
                                const rms_partition::Bounds& bounds) {
            std::printf("Q54 K4 RMS ssa=%u ", ssa);
            report_q54_upstream(window, towers, held, entering, bounds);
        };
        const auto arithmetic = [&](const auto& window, unsigned towers, std::size_t entering,
                                    std::size_t retired) {
            report(window, towers, entering, q54_upstream_arithmetic(window, held, entering, retired, q54_k4_rms_extra));
        };
        const auto drop = [&](const char* operation, auto& value, auto& ids, unsigned input, double factor) {
            const auto raw = ids;
            state(value, input, 2, factor);
            const auto* owner = value.get();
            const auto divided = factor / params->GetModReduceFactor(input - 1);
            const auto window = call(operation, [&] { context->GetScheme()->ModReduceInternalInPlace(value, 1); });
            require(value.get() == owner, "K4 RMS rescale replaced its owner");
            ids[0][input - 1] = ids[1][input - 1] = 0;
            cover();
            state(value, input - 1, 1, divided);
            require(&value == &aligned || divided == scale(input - 1), "wrong K4 RMS output drop scale");
            value->SetScalingFactor(scale(input - 1));
            state(value, input - 1, 1, scale(input - 1));
            const auto sample = check_q54_rms_partition(window.events, window.step, ids,
                (held + q54_rms_key_limbs) * alloc::mib,
                ssa == 45 ? RmsCapControl::Hybrid : RmsCapControl::None,
                [&](const auto& journal, const auto& events, const auto& step, const auto& endpoint) {
                    auto bounds = rms_partition::replay_serial_drop(journal, events, step, raw, endpoint, input,
                        held + q54_rms_key_limbs, alloc::persistent_rms_audit_bytes);
                    if (bounds) {
                        bounds->arithmetic_upper_bytes += q54_k4_rms_fixed_delta;
                        bounds->observed_aggregate_scratch_bytes += q54_k4_rms_fixed_delta;
                    }
                    return bounds;
                }, q54_k4_rms_extra);
            report(window, input, 2 * input, sample.partition);
        };

        require(alloc::live_limbs() == held + q54_rms_key_limbs, "wrong K4 RMS resident limb charge");
        check_q54_ssa15_key(context, *params, keys, tag, q54_ssa15_index, q, 54 - q);
        const auto clone = call("k4_align_clone", [&] { aligned = values[source]->Clone(); });
        state(aligned, from, 1, scale(from));
        const auto* alignment_owner = aligned.get();
        const auto unlifted = q54_endpoint_ids(aligned, true, clone.events.start);
        aligned_ids = unlifted;
        cover();
        require(clone.step.limb_births == 2 * from, "wrong K4 RMS clone birth census");
        arithmetic(clone, from, 0, 0);

        const auto lift = call("k4_align_lift", [&] {
            context->EvalMultInPlace(aligned, big(q + 1) / scale(from) / scale(from));
        });
        require(aligned.get() == alignment_owner, "K4 RMS scalar lift replaced its owner");
        state(aligned, from, 2, big(from));
        aligned_ids = q54_endpoint_ids(aligned, true, lift.events.start);
        cover();
        for (const auto& part : unlifted) {
            for (unsigned t = 0; t < from; ++t) {
                const auto death = q54_rms_lifetime(part[t]).death;
                require(lift.events.start < death && death < lift.events.finish, "wrong K4 RMS lift retirement");
            }
        }
        require(lift.step.limb_births == 2 * from, "wrong K4 RMS lift birth census");
        arithmetic(lift, from, 2 * from, 2 * from);
        if (from != q + 1) {
            require(right && from == 52 && q == 50, "wrong K4 RMS trim site");
            const auto tails = std::array{aligned_ids[0][51], aligned_ids[1][51]};
            const auto trim = call("k4_align_trim", [&] {
                context->GetScheme()->LevelReduceInternalInPlace(aligned, from - q - 1);
            });
            require(aligned.get() == alignment_owner, "K4 RMS trim replaced its owner");
            aligned_ids[0][51] = aligned_ids[1][51] = 0;
            for (auto id : tails) {
                const auto death = q54_rms_lifetime(id).death;
                require(trim.events.start < death && death < trim.events.finish, "wrong K4 RMS trim tail retirement");
            }
            require(!trim.step.limb_births, "K4 RMS trim copied limbs");
            state(aligned, q + 1, 2, big(from));
            cover();
            arithmetic(trim, q + 1, 2 * from, 2);
        }
        drop("k4_align_drop", aligned, aligned_ids, q + 1, big(from));
        const auto evaluation = call(right ? "k4_evaladd" : "k4_evalmult_no_relin", [&] {
            result = right ? context->EvalAdd(values[other], aligned) : context->EvalMultNoRelin(aligned, values[other]);
        });
        state(result, q, right ? 1 : 2, right ? scale(q) : big(q), right ? 2 : 3);
        {
            const auto& parts = std::as_const(*result).GetElements();
            result_ids = {q54_limb_ids(parts[0], true, evaluation.events.start),
                          q54_limb_ids(parts[1], true, evaluation.events.start)};
            if (!right)
                third = q54_limb_ids(parts[2], true, evaluation.events.start);
        }
        require(evaluation.step.limb_births == (right ? 2 : 3) * q, "wrong K4 RMS evaluation birth census");
        cover();
        arithmetic(evaluation, q, 2 * q, 0);
        const auto release = call("k4_align_release", [&] { retire(aligned, aligned_ids); });
        require(!release.step.limb_births, "K4 RMS alignment release allocated limbs");
        cover();
        const auto raw_limbs = (right ? 2 : 3) * q;
        arithmetic(release, q, 2 * q + raw_limbs, 2 * q);

        if (!right) {
            const auto raw = result_ids;
            const auto c2 = third;
            const auto* owner = result.get();
            struct ClearKey {
                const std::string& tag;
                ~ClearKey() { Context::ClearEvalMultKeys(tag); }
            } clear{tag};
            Context::InsertEvalMultKey({key}, tag);
            const auto& registered = Context::GetEvalMultKeyVector(tag);
            require(Context::GetAllEvalMultKeys().size() == 1 &&
                        registered.size() == 1 && registered.front() == key,
                    "wrong K4 RMS stock relinearization registry");
            const auto relin = call("k4_stock_relinearize_in_place", [&] { context->RelinearizeInPlace(result); });
            require(release.events.finish < relin.events.start && owner == result.get(),
                    "K4 RMS clone release or stock relin owner mismatch");
            third = {};
            cover();
            state(result, q, 2, big(q));
            const auto sample = check_q54_rms_partition(relin.events, relin.step, result_ids,
                (held + q54_rms_key_limbs) * alloc::mib, RmsCapControl::Arithmetic,
                [&](const auto& journal, const auto& events, const auto& step, const auto& endpoint) {
                    return replay_q54_k4_rms_relinearize(journal, events, step, endpoint, raw, c2, q,
                                                         held + q54_rms_key_limbs);
                }, q54_k4_rms_extra);
            auto aliased_third = c2;
            aliased_third[0] = raw[1][0];
            require(!replay_q54_k4_rms_relinearize(alloc::rms_lifetimes(), relin.events, relin.step,
                                                  result_ids, raw, aliased_third, q, held + q54_rms_key_limbs),
                    "K4 RMS relin accepted an aliased third component");
            report(relin, q, 3 * q, sample.partition);
        }
        check_no_keys(context);
        if (!right)
            drop("k4_product_drop", result, result_ids, q, big(q));

        // Publication carries the same backing. Last-use operands still
        // coexist with it; remove them only now, then tear down the sample.
        const auto before_publish = alloc::event();
        require(!values[ssa], "K4 RMS publication overwrote an owner");
        values[ssa] = std::move(result);
        generations[ssa] = result_ids;
        result_ids = {};
        cover();
        require(alloc::event() == before_publish && alloc::live_limbs() ==
                    held + q54_rms_key_limbs + 2 * (right ? q : q - 1),
                "K4 RMS publication changed backing");
        std::size_t retired = 0;
        for (const auto& owner : owners) {
            if (owner.last == ssa) {
                retire(values[owner.ssa], generations[owner.ssa]);
                retired += 2 * owner.towers;
            }
        }
        cover();
        require(retired == (ssa == 43 ? 0u : right ? 204u : 98u) &&
                    alloc::live_limbs() == held + q54_rms_key_limbs + 2 * (right ? q : q - 1) - retired,
                "wrong K4 RMS last-use retirement inventory");
        retire(values[ssa], generations[ssa]);
        for (const auto& owner : owners) {
            if (values[owner.ssa])
                retire(values[owner.ssa], generations[owner.ssa]);
        }
        cover();
    };
    trial(43, q54_k4_rms_live43, 35, 52, 51, 40, 518, false);
    trial(45, q54_k4_rms_live45, 36, 52, 50, 44, 618, true);
    trial(73, q54_k4_rms_live73, 58, 50, 49, 72, 806, false);
    keys.clear();
    const auto journal = alloc::rms_lifetimes();
    const auto rows = static_cast<std::size_t>(journal.end - journal.begin);
    require(rows == 5270, "wrong K4 RMS aggregate journal census");
    for (auto* row = journal.begin; row != journal.end; ++row)
        require(row->death > row->birth, "unretired K4 RMS allocation generation");
    alloc::seal(alloc::Arm::rms);
    alloc::require_retired(alloc::Arm::rms);
    alloc::disable();
    check_no_keys(context);
    std::printf("Q54 K4 RMS allocation retired_journal_rows=%zu\n", rows);
    require(std::fflush(stdout) == 0, "K4 RMS allocation retirement flush failed");
}
