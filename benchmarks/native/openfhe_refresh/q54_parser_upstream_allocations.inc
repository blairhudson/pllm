// Stock calls only. Synthetic ciphertexts represent the distinct backing
// owners at each checkpoint, not an encryption or a numerical replay.
using Q54UpstreamSlots = std::array<double, refresh_slots>;

constexpr std::array<uint16_t, 12> q54_rms_slots55{
    54, 50, 49, 49, 49, 48, 49, 48, 48, 48, 47, 48};
constexpr std::array<uint16_t, 12> q54_rms_align60{
    54, 50, 49, 49, 48, 48, 48, 48, 47, 47, 47, 47};

struct Q54UpstreamInputs {
    Q54UpstreamSlots rms_term{}, rms_add{}, rms_late_term{}, gamma{}, dense{}, dense_bias{};
    // Seven occupied masks for each of fourfold K and V.
    std::array<std::array<Q54UpstreamSlots, 7>, 2> repack{};
};

void check_q54_upstream_schedule(const GeneratedQ54Plan& plan, Q54UpstreamInputs& inputs) {
    using namespace q54_project;
    static_assert(gamma_towers == 46 && dense_towers == 45 && projected_towers == 44 &&
                  value_mask_towers == 25 && babies == 8 && tiles == 2);
    static_assert(dense_rotations[0] == 4 && dense_rotations[1] == 32 && repack_rotations[1] == 1);
    for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
        const auto& norm = plan.normalization.at(phase);
        const auto& dense = plan.qkv.at(phase);
        const auto shape = q54_phase_shape(phase);
        std::size_t max_rotation_live = 0, max_align_live = 0, max_align_q = 0, max_align_drop = 0;
        std::size_t max_mult_slots_q = 0, max_add_slots_q = 0, max_mult_slots_live = 0, alignments = 0;
        std::array<unsigned, 73> last{};
        for (unsigned ssa = 1; ssa <= 72; ++ssa) {
            const auto& step = norm.steps.at(ssa - 1);
            last.at(step.left) = ssa;
            if (step.op == PackedOp::Add || step.op == PackedOp::Multiply)
                last.at(step.rhs) = ssa;
        }
        for (unsigned ssa = 1; ssa <= 72; ++ssa) {
            const auto& step = norm.steps.at(ssa - 1);
            std::array<uint16_t, 12> owners{};
            std::size_t count = 0, live = 0;
            for (unsigned owner = 0; owner < ssa; ++owner) {
                if (last[owner] < ssa)
                    continue;
                const auto q = Q54DelayedRms::towers(norm, owner);
                owners.at(count++) = q;
                live += 2 * q;
            }
            const auto q = Q54DelayedRms::towers(norm, step.left);
            if (step.op == PackedOp::Rotate) {
                require(q == 54 && Q54DelayedRms::degree(step.left) == 2 &&
                            physical_rotation_count(step.rhs, true) == 1,
                        "wrong Q54 upstream Norm rotation path");
                max_rotation_live = std::max(max_rotation_live, live);
            }
            if ((step.op == PackedOp::Add || step.op == PackedOp::Multiply) &&
                q != Q54DelayedRms::towers(norm, step.rhs)) {
                const auto& align = q54_delayed_rms_alignments.at(alignments++);
                require(align.ssa == ssa && align.source_ssa == step.left && align.source_towers == q &&
                            align.target_towers == Q54DelayedRms::towers(norm, step.rhs),
                        "wrong Q54 upstream Norm alignment path");
                max_align_live = std::max(max_align_live, live);
                max_align_q = std::max<std::size_t>(max_align_q, q);
                max_align_drop = std::max<std::size_t>(max_align_drop, align.target_towers + 1);
            }
            if (step.op == PackedOp::MultiplySlots) {
                max_mult_slots_q = std::max<std::size_t>(max_mult_slots_q, q);
                max_mult_slots_live = std::max(max_mult_slots_live, live);
            }
            if (step.op == PackedOp::AddSlots)
                max_add_slots_q = std::max<std::size_t>(max_add_slots_q, q);
            if (ssa == 11)
                require(step.op == PackedOp::Rotate && step.rhs == 4 && step.left == 10 &&
                            live == 324 && count == 3,
                        "wrong Q54 upstream Norm rotation witness");
            if (ssa == 34 || ssa == 35 || ssa == 72)
                require(step.op == (ssa == 35 ? PackedOp::AddSlots : PackedOp::MultiplySlots) &&
                            step.left == ssa - 1 && q == (ssa == 34 ? 53 : ssa == 35 ? 52 : 46),
                        "wrong Q54 upstream Norm packed witness");
            if (ssa == 40)
                require(step.op == PackedOp::Multiply && step.left == 35 && step.rhs == 37 && q == 52 &&
                            owners == std::array<uint16_t, 12>{54, 52, 51, 50},
                        "wrong Q54 upstream Norm widest alignment drop witness");
            if (ssa == 55)
                require(step.op == PackedOp::MultiplySlots && step.left == 54 && q == 48 &&
                            owners == q54_rms_slots55,
                        "wrong Q54 upstream Norm term witness");
            if (ssa == 60)
                require(step.op == PackedOp::Add && step.left == 39 && step.rhs == 41 && q == 50 &&
                            owners == q54_rms_align60,
                        "wrong Q54 upstream Norm alignment witness");
            if (ssa == 71)
                require(step.op == PackedOp::Multiply && step.left == 6 && step.rhs == 70 && q == 54 &&
                            count == 2 && live == 202,
                        "wrong Q54 upstream Norm widest clone witness");
        }
        require(max_rotation_live == 324 && max_align_live == 1164 && max_align_q == 54 &&
                    max_align_drop == 52 && alignments == q54_delayed_rms_alignments.size() && max_mult_slots_q == 53 &&
                    max_mult_slots_live == 1174 && max_add_slots_q == 52,
                "wrong Q54 upstream Norm maxima");
        for (const auto& [ssa, coefficients] : {
                 std::pair{34U, &inputs.rms_term}, {35U, &inputs.rms_add},
                 {55U, &inputs.rms_late_term}, {72U, &inputs.gamma}}) {
            const auto& step = norm.steps.at(ssa - 1);
            require(step.coefficients.size() == refresh_slots, "missing Q54 upstream packed coefficients");
            if (phase == 0)
                std::copy(step.coefficients.begin(), step.coefficients.end(), coefficients->begin());
        }
        require(dense.rows == shape.rows && dense.diagonals.size() == tiles * width * width * shape.rows &&
                    dense.biases.size() == tiles * refresh_slots,
                "wrong Q54 upstream dense shape");
        for (unsigned tile = 0; tile < tiles; ++tile) {
            const auto end = dense.diagonals.begin() + (tile + 1) * width * width * shape.rows;
            require(std::any_of(end - babies * width * shape.rows, end, [](double x) { return x != 0; }),
                    "wrong Q54 upstream dense giant path");
        }
        if (phase == 0) {
            // A term below the last giant of tile 1 has both a completed
            // tile and a prior accumulator, as does the maximum switch.
            const auto end = dense.diagonals.begin() + (2 * width - babies) * width * shape.rows;
            auto start = dense.diagonals.begin() + width * width * shape.rows;
            while (start < end && std::none_of(start, start + width * shape.rows, [](double x) { return x != 0; }))
                start += width * shape.rows;
            require(start < end, "Q54 upstream dense term lacks a preceding giant");
            for (unsigned feature = 0; feature < width; ++feature)
                std::copy_n(start + feature * shape.rows, shape.rows,
                            inputs.dense.begin() + feature * rows_per_lane);
            std::copy_n(dense.biases.begin() + refresh_slots, refresh_slots, inputs.dense_bias.begin());
        }
        for (unsigned i = 0; i < inputs.repack.size(); ++i) {
            const auto& route = routes[static_cast<unsigned>(Lane::Key) + i];
            std::array<bool, stride + rows_per_lane> offsets{};
            for (unsigned destination = 0; destination < stride; ++destination) {
                const auto move = q54_project::move(route, destination, shape.rows, shape.prefix);
                if (!move.active)
                    continue;
                offsets.at(move.offset) = true;
            }
            // Fourfold K/V have a prior accumulator and up to three unit
            // rotations. On each replacement the old term is retired;
            // the third turn has the same scratch inventory as the second.
            require(std::count(offsets.begin(), offsets.end(), true) <= 7 &&
                        (phase != 0 || (offsets[32] && offsets[23])),
                    "missing Q54 upstream repack successor or mask dominance");
            if (phase == 0) {
                require(std::count(offsets.begin(), offsets.end(), true) == 7 &&
                            offsets[26] && offsets[29] &&
                            std::count(offsets.begin(), offsets.begin() + 26, true) == 4 &&
                            std::count(offsets.begin(), offsets.begin() + 29, true) == 5,
                        "wrong Q54 fourfold K/V mask inventory");
                for (unsigned destination = 0; destination < stride; ++destination) {
                    const auto move = q54_project::move(route, destination, shape.rows, shape.prefix);
                    if (!move.active)
                        continue;
                    const auto mask = std::count(offsets.begin(), offsets.begin() + move.offset, true);
                    for (unsigned feature = 0; feature < features; ++feature)
                        inputs.repack[i].at(mask)[feature * stride + move.source] = route.gain;
                }
            }
        }
        for (const auto lane : {Lane::Query0, Lane::Query1}) {
            const auto& route = routes[static_cast<unsigned>(lane)];
            std::array<bool, stride + rows_per_lane> offsets{};
            for (unsigned destination = 0; destination < stride; ++destination) {
                const auto move = q54_project::move(route, destination, shape.rows, shape.prefix);
                if (move.active) {
                    require(move.offset % rows_per_lane == 0, "unexpected Q54 query baby rotation");
                    offsets.at(move.offset) = true;
                }
            }
            require(std::count(offsets.begin(), offsets.end(), true) <= 7, "wrong Q54 query mask dominance");
        }
    }
}

struct Q54UpstreamWindow {
    const char* site;
    rms_partition::Window events;
    alloc::Step step;
};

class Q54PublicKeyRecord : public std::streambuf {
    // Canonical LE u64 coefficients, generated on demand. No record-sized
    // source buffer, secret key, or fixture file enters the import window.
    std::streamsize xsgetn(char* bytes, std::streamsize requested) override {
        const auto count = std::min(requested, remaining_);
        std::memset(bytes, 0, static_cast<std::size_t>(count));
        remaining_ -= count;
        return count;
    }

    int_type underflow() override {
        return remaining_ ? traits_type::to_int_type('\0') : traits_type::eof();
    }

    std::streamsize remaining_ = q54_rms_key_limbs * alloc::mib;
};

template <class Call>
Q54UpstreamWindow q54_upstream_call(const char* site, uint64_t key_ready, const Call& call) {
    const auto start = alloc::rms_mark();
    alloc::start_step(alloc::Phase::stock);
    call();
    const auto step = alloc::end_step();
    return {site, {key_ready, start, alloc::event()}, step};
}

void report_q54_upstream(const Q54UpstreamWindow& window, unsigned q, std::size_t live,
                         std::size_t scratch_input, const rms_partition::Bounds& bounds) {
    require(bounds.fits(), "Q54 upstream stock allocation exceeds independent reservation");
    std::printf("Q54 upstream %s q=%u held_limbs=%zu entering_scratch_limbs=%zu limb_births=%zu "
                "aggregate_scratch_charge_bytes=%zu measured_nonlimb_peak_bytes=%zu "
                "arithmetic_limb_peak_bytes=%zu hybrid_limb_peak_bytes=%zu "
                "arithmetic_upper_bytes=%zu hybrid_upper_bytes=%zu "
                "key_ready=%llu stock_start=%llu stock_finish=%llu\n",
                window.site, q, live, scratch_input, window.step.limb_births,
                bounds.observed_aggregate_scratch_bytes, window.step.rms_nonlimb_peak_bytes,
                bounds.arithmetic_limb_peak_bytes, bounds.hybrid_limb_peak_bytes,
                bounds.arithmetic_upper_bytes, bounds.hybrid_upper_bytes,
                static_cast<unsigned long long>(window.events.import_finished),
                static_cast<unsigned long long>(window.events.start),
                static_cast<unsigned long long>(window.events.finish));
    require(std::fflush(stdout) == 0, "Q54 upstream row flush failed");
}

// Every limb is arithmetic in these isolated calls. Before and after covers
// tie the journal to the actual ciphertext and plaintext backing.
rms_partition::Bounds q54_upstream_arithmetic(const Q54UpstreamWindow& window, std::size_t live,
                                              std::size_t entering, std::size_t retired, std::size_t persistent) {
    const auto journal = alloc::rms_lifetimes();
    const auto residents = live + q54_rms_key_limbs;
    const auto& step = window.step;
    const auto& events = window.events;
    require(events.import_finished < events.start, "Q54 upstream import overlaps arithmetic");
    const auto rows = rms_partition::detail::inspect(journal, events, step, step.limb_births, residents + entering,
                                                      retired);
    require(rows.has_value(), "Q54 upstream arithmetic journal refused");
    rms_partition::detail::Peaks peaks;
    peaks.observe(entering, 0);
    for (auto* event = rows->begin; event != rows->end; ++event) {
        std::size_t concurrent = 0;
        for (auto* row = journal.begin; row <= event; ++row)
            concurrent += rms_partition::detail::live(*row, event->birth);
        require(concurrent >= residents, "Q54 upstream arithmetic lost resident backing");
        peaks.observe(concurrent - residents, 0);
    }
    auto bounds = rms_partition::detail::make_bounds(step, peaks, residents, 0, persistent);
    require(bounds.has_value(), "Q54 upstream arithmetic charge disagrees with journal");
    return *bounds;
}

class Q54UpstreamTrial {
public:
    Q54UpstreamTrial(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                     const std::string& tag, const EvalKey<DCRTPoly>& key, uint64_t key_ready)
        : context_(context), params_(params), tag_(tag), key_(key), key_ids_(q54_rms_key_ids(key)),
          key_ready_(key_ready) {}

    Ciphertext<DCRTPoly> operand(unsigned q, unsigned degree = 1, unsigned scale_q = 0) const {
        auto value = synthetic_q54_operand(context_, tag_, q);
        value->SetNoiseScaleDeg(degree);
        value->SetScalingFactor(degree == 2 ? big(q) : scale(scale_q ? scale_q : q));
        return value;
    }

    template <class Towers>
    void admit(const Towers& towers) {
        std::size_t index = 0;
        for (const auto q : towers)
            owners_.at(index++) = operand(q);
    }

    Ciphertext<DCRTPoly>& owner(unsigned i) { return owners_.at(i); }

    std::size_t cover(const Ciphertext<DCRTPoly>& first = {}, const Ciphertext<DCRTPoly>& second = {},
                      const Plaintext& plain = {}) const {
        std::array<uint64_t, q54_rms_live_cap + q54_rms_key_limbs + 2 * 54 + 54> ids{};
        std::size_t count = 0;
        const auto append = [&](const auto& parts) {
            for (const auto& part : parts) {
                for (const auto id : part) {
                    if (id)
                        ids.at(count++) = id;
                }
            }
        };
        const auto key_limbs = key_ ? q54_rms_key_limbs : 0;
        if (key_) {
            require(q54_rms_key_ids(key_) == key_ids_, "stale Q54 upstream rotation key");
            append(key_ids_);
        }
        const auto add = [&](const Ciphertext<DCRTPoly>& value) {
            if (value) {
                require(value.use_count() == 1 && value->GetKeyTag() == tag_,
                        "aliased or foreign Q54 upstream operand");
                append(q54_endpoint_ids(value));
            }
        };
        for (const auto& value : owners_)
            add(value);
        const auto held = count - key_limbs;
        require(held <= q54_rms_live_cap, "Q54 upstream live cap exceeded");
        add(first);
        add(second);
        if (plain)
            append(std::array<LimbIds, 1>{q54_limb_ids(plain->GetElement<DCRTPoly>())});
        std::sort(ids.begin(), ids.begin() + count);
        require(alloc::covers_live_limbs(ids.data(), count) &&
                    alloc::live_limb_bytes() == count * alloc::mib,
                "partial or aliased Q54 upstream live witness");
        return held;
    }

    void publish(Ciphertext<DCRTPoly>& value, unsigned slot) {
        const auto ids = q54_endpoint_ids(value);
        const auto before = alloc::event();
        auto& output = owners_.at(slot);
        require(!output, "Q54 upstream publication overwrote a live owner");
        output = std::move(value);
        cover();
        require(!value && q54_endpoint_ids(output) == ids && alloc::event() == before,
                "Q54 upstream publication copied backing");
    }

    void retire(Ciphertext<DCRTPoly>& value) const {
        const auto ids = q54_endpoint_ids(value);
        const auto before = alloc::rms_mark();
        value.reset();
        for (const auto& part : ids) {
            for (const auto id : part) {
                if (id)
                    require(q54_rms_lifetime(id).death > before, "Q54 upstream backing did not retire");
            }
        }
    }

    void rotate(const char* site, unsigned q, int shift, const Ciphertext<DCRTPoly>& input,
                Ciphertext<DCRTPoly>& result, bool scratch) const {
        const auto index = context_->FindAutomorphismIndex(shift);
        auto registered = std::make_shared<Q54PublicRotationKeys>();
        registered->emplace(index, key_);
        Context::InsertEvalAutomorphismKey(registered, tag_);
        require(Context::GetEvalAutomorphismKeyMap(tag_).at(index) == key_,
                "wrong Q54 upstream synthetic rotation registry");
        const auto live = scratch ? cover(input) : cover();
        const auto before = q54_endpoint_ids(input);
        const auto window = q54_upstream_call(site, key_ready_, [&] { result = context_->EvalRotate(input, shift); });
        const auto output = q54_endpoint_ids(result, true, window.events.start);
        check_q54_drop_state(result, {DelayedAction::Rotate, 0, 0, 0, static_cast<uint16_t>(q),
                                     static_cast<uint16_t>(54 - q), 2, 2, big(q)});
        require(before == q54_endpoint_ids(input), "Q54 upstream rotation replaced input backing");
        if (scratch)
            cover(input, result);
        else
            cover(result);
        // Q54 has less HYBRID headroom; the Q44 scratch successor has less
        // arithmetic headroom. Perturb their metadata to breach each alone.
        const auto control = q == 54 ? RmsCapControl::Hybrid :
                             q == 44 ? RmsCapControl::Arithmetic : RmsCapControl::None;
        const auto sample = check_q54_rms_partition(window.events, window.step, output,
            (live + q54_rms_key_limbs) * alloc::mib, control,
            [q, live, scratch](const auto& journal, const auto& events, const auto& step, const auto& endpoint) {
                return rms_partition::replay_evalrotate(journal, events, step, endpoint, q, live, scratch);
            }, q == 54 ? 0 : alloc::persistent_rms_audit_bytes);
        if (scratch)
            require(!rms_partition::replay_evalrotate(alloc::rms_lifetimes(), window.events, window.step,
                                                     output, q, live, false),
                    "Q54 upstream rotation accepted omitted scratch input");
        report_q54_upstream(window, q, live, scratch ? 2 * q : 0, sample.partition);
        Context::ClearEvalAutomorphismKeys(tag_);
        require_no_evaluation_keys();
    }

    Plaintext encode(const char* site, unsigned q, const std::vector<double>& coefficients,
                     bool projection) const {
        const auto live = cover();
        Plaintext plain;
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            plain = context_->MakeCKKSPackedPlaintext(coefficients, 1, 54 - q, nullptr, refresh_slots);
        });
        check_q54_ssa15_basis(plain->GetElement<DCRTPoly>(), params_, q, false);
        require(plain->GetLevel() == 54 - q && plain->GetNoiseScaleDeg() == 1 &&
                    plain->GetScalingFactor() == scale(q), "wrong Q54 upstream plaintext state");
        cover({}, {}, plain);
        report_q54_upstream(window, q, live, 0, q54_upstream_arithmetic(window, live, 0, 0, audit(projection)));
        return plain;
    }

    Plaintext encode(const char* site, unsigned q, const Q54UpstreamSlots& coefficients,
                     bool projection) const {
        return encode(site, q, std::vector<double>(coefficients.begin(), coefficients.end()), projection);
    }

    Ciphertext<DCRTPoly> term(const char* site, unsigned q, unsigned input, Plaintext& plain,
                              bool add, bool projection) const {
        const auto live = cover({}, {}, plain);
        Ciphertext<DCRTPoly> term;
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            term = add ? context_->EvalAdd(owners_.at(input), plain) : context_->EvalMult(owners_.at(input), plain);
        });
        check_q54_drop_state(term, {DelayedAction::Product, 0, 0, 0, static_cast<uint16_t>(q),
                                  static_cast<uint16_t>(54 - q), 2, static_cast<uint16_t>(add ? 1 : 2),
                                  add ? scale(q) : big(q)});
        cover(term, {}, plain);
        report_q54_upstream(window, q, live, q, q54_upstream_arithmetic(window, live, q, 0, audit(projection)));
        plain.reset();
        cover(term);
        return term;
    }

    void add(const char* site, unsigned q, unsigned accumulator, Ciphertext<DCRTPoly>& term) {
        const auto live = cover(term);
        const auto check_raw = [&](const auto& value) {
            check_q54_drop_state(value, {DelayedAction::Product, 0, 0, 0, static_cast<uint16_t>(q),
                                        static_cast<uint16_t>(54 - q), 2, 2, big(q)});
        };
        check_raw(owners_.at(accumulator));
        check_raw(term);
        const auto before = q54_endpoint_ids(owners_.at(accumulator));
        const auto term_ids = q54_endpoint_ids(term);
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            context_->EvalAddInPlace(owners_.at(accumulator), term);
        });
        check_raw(owners_.at(accumulator));
        require(q54_endpoint_ids(owners_.at(accumulator)) == before &&
                    q54_endpoint_ids(term) == term_ids && !window.step.limb_births,
                "Q54 upstream equal-scale sum reallocated its owner");
        cover(term);
        report_q54_upstream(window, q, live, 2 * q,
                            q54_upstream_arithmetic(window, live, 2 * q, 0, audit(true)));
        retire(term);
    }

    void aligned_add(Ciphertext<DCRTPoly>& aligned, unsigned rhs) const {
        constexpr unsigned q = 49;
        const auto live = cover(aligned);
        const auto before = q54_endpoint_ids(aligned);
        const auto window = q54_upstream_call("norm_align60_sum", key_ready_, [&] {
            context_->EvalAddInPlace(aligned, owners_.at(rhs));
        });
        require(q54_endpoint_ids(aligned) == before && !window.step.limb_births,
                "Q54 upstream aligned sum reallocated its owner");
        cover(aligned);
        report_q54_upstream(window, q, live, 2 * q, q54_upstream_arithmetic(window, live, 2 * q, 0, 0));
    }

    rms_partition::Window drop(const char* site, unsigned q, Ciphertext<DCRTPoly>& raw, bool projection,
                               double input_scale = 0) const {
        const auto live = cover(raw);
        const auto before = q54_endpoint_ids(raw);
        const auto raw_scale = input_scale ? input_scale : big(q);
        check_q54_drop_state(raw, {DelayedAction::Drop, 0, 0, 0, static_cast<uint16_t>(q),
                                  static_cast<uint16_t>(54 - q), 2, 2, raw_scale});
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            if (projection) {
                auto& arena = q54_centered_arena();
                const auto at = alloc::event();
                const auto& limb = std::as_const(*raw).GetElements()[1].GetElementAtIndex(q - 1);
                const auto& basis = params_.GetElementParams()->GetParams().at(q - 1);
                require(*limb.GetParams() == *basis, "wrong Q54 upstream centered divisor");
                const odd_root::Limb shape{composed_ring, basis->GetModulus().ConvertToInt(),
                    basis->GetRootOfUnity().ConvertToInt(), odd_root::Layout::BitReversedOddEvaluation};
                require(q54_centered_fit(arena.check_centered(shape, shape, 1,
                            [&](std::size_t i) { return limb[i].ConvertToInt(); })) &&
                            arena.cleared() && at == alloc::event(), "Q54 upstream centered drop refused");
            }
            context_->GetScheme()->ModReduceInternalInPlace(raw, 1);
        });
        cover(raw);
        const auto output = q54_endpoint_ids(raw);
        const auto sample = check_q54_rms_partition(window.events, window.step, output,
            (live + q54_rms_key_limbs) * alloc::mib, RmsCapControl::None,
            [&](const auto& journal, const auto& events, const auto& step, const auto& endpoint) {
                return rms_partition::replay_serial_drop(journal, events, step, before, endpoint, q,
                                                        live + q54_rms_key_limbs, audit(projection));
            }, audit(projection));
        check_q54_drop_state(raw, {DelayedAction::Drop, 0, 0, 0, static_cast<uint16_t>(q - 1),
                                  static_cast<uint16_t>(55 - q), 2, 1,
                                  raw_scale / params_.GetModReduceFactor(q - 1)});
        report_q54_upstream(window, q, live, 2 * q, sample.partition);
        return window.events;
    }

    Ciphertext<DCRTPoly> align(const char* site, const char* drop_site, unsigned lhs, unsigned from,
                             unsigned to) const {
        const auto live = cover();
        Ciphertext<DCRTPoly> copy;
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            copy = owners_.at(lhs)->Clone();
            context_->EvalMultInPlace(copy, big(to + 1) / scale(from) / scale(from));
            if (from > to + 1)
                context_->GetScheme()->LevelReduceInternalInPlace(copy, from - to - 1);
        });
        cover(copy);
        report_q54_upstream(window, from, live, 0,
                            q54_upstream_arithmetic(window, live, 0, 0, 0));
        drop(drop_site, to + 1, copy, false, big(from));
        copy->SetScalingFactor(scale(to));
        return copy;
    }

    Ciphertext<DCRTPoly> clone(const char* site, unsigned q, unsigned source, unsigned target) const {
        const auto live = cover();
        const auto before = q54_endpoint_ids(owners_.at(source));
        Ciphertext<DCRTPoly> copy;
        const auto window = q54_upstream_call(site, key_ready_, [&] {
            copy = target == q ? owners_.at(source)->Clone() :
                context_->GetScheme()->LevelReduceInternal(owners_.at(source), q - target);
        });
        cover(copy);
        check_q54_drop_state(copy, {DelayedAction::Product, 0, 0, 0, static_cast<uint16_t>(target),
                                    static_cast<uint16_t>(54 - target), 2,
                                    static_cast<uint16_t>(owners_.at(source)->GetNoiseScaleDeg()),
                                    owners_.at(source)->GetScalingFactor()});
        require(window.step.limb_births == 2 * q && q54_endpoint_ids(owners_.at(source)) == before,
                "wrong Q54 upstream projection clone");
        q54_endpoint_ids(copy, true, window.events.start);
        report_q54_upstream(window, q, live, 0, q54_upstream_arithmetic(window, live, 0, 0, audit(true)));
        return copy;
    }

    void add_bias(Ciphertext<DCRTPoly>& tile, Plaintext& plain) const {
        constexpr unsigned q = 44;
        const auto live = cover({}, {}, plain);
        const auto ids = q54_endpoint_ids(tile);
        const auto window = q54_upstream_call("qkv_bias_add", key_ready_, [&] {
            context_->EvalAddInPlace(tile, plain);
        });
        require(q54_endpoint_ids(tile) == ids && window.step.limb_births == 0,
                "Q54 upstream bias sum replaced tile backing");
        cover({}, {}, plain);
        report_q54_upstream(window, q, live, q, q54_upstream_arithmetic(window, live, q, 0, audit(true)));
        plain.reset();
        cover();
    }

    void restore(Q54Custody& slot, const Q54Binding& binding, unsigned key, unsigned value) {
        const auto live = cover();
        std::array<Ciphertext<DCRTPoly>, 2> restored;
        const auto window = q54_upstream_call("restore_raw_kv", key_ready_, [&] {
            restored = slot.take_raw_kv(binding);
        });
        cover(restored[0], restored[1]);
        q54_endpoint_ids(restored[0], true, window.events.start);
        q54_endpoint_ids(restored[1], true, window.events.start);
        require(window.step.limb_births == 2 * (44 + 25), "wrong Q54 raw KV restore births");
        report_q54_upstream(window, 0, live, 0, q54_upstream_arithmetic(window, live, 0, 0, audit(true)));
        owners_.at(key) = std::move(restored[0]);
        owners_.at(value) = std::move(restored[1]);
        cover();
    }

    rms_partition::Window seal(Q54Custody& slot, unsigned key, unsigned value) const {
        const auto live = cover();
        const auto window = q54_upstream_call("seal_raw_kv", key_ready_, [&] {
            slot.seal_raw_kv(owners_.at(key), owners_.at(value));
        });
        cover();
        require(!window.step.limb_births, "Q54 raw KV seal copied coefficient backing");
        report_q54_upstream(window, 0, live, 0, q54_upstream_arithmetic(window, live, 0, 0, 0));
        return window.events;
    }

    uint64_t import_attention_key(EvalKey<DCRTPoly>& repack_key, const rms_partition::Window& last_window) const {
        require(&repack_key == &key_ && repack_key.use_count() == 1, "wrong Q54 repack key owner");
        const auto retire_start = alloc::rms_mark();
        repack_key.reset();
        const auto retired = alloc::rms_mark();
        for (const auto& part : key_ids_) {
            for (const auto id : part) {
                const auto death = q54_rms_lifetime(id).death;
                require(retire_start < death && death < retired, "Q54 repack key crossed into import");
            }
        }
        const auto live = cover();
        check_no_keys(context_);
        Q54PublicKeyRecord record;
        std::istream wire(&record);
        EvalKey<DCRTPoly> imported;
        const auto window = q54_upstream_call("attention_import", key_ready_, [&] {
            imported = pllm::openfhe::read_eval_key(wire, context_, tag_);
        });
        const auto ids = q54_rms_key_ids(imported);
        require(last_window.finish < retire_start && retired < window.events.start &&
                    live == 306 && window.step.limb_births == q54_rms_key_limbs &&
                    alloc::live_limbs() == live + q54_rms_key_limbs,
                "Q54 raw prefix attention import overlaps arithmetic or has wrong inventory");
        for (const auto& part : ids) {
            for (const auto id : part)
                require(window.events.start < id && id < window.events.finish && !q54_rms_lifetime(id).death,
                        "Q54 raw prefix key was not born in the import window");
        }
        const auto rows = rms_partition::detail::inspect(alloc::rms_lifetimes(), window.events, window.step,
                                                         q54_rms_key_limbs, live, 0);
        rms_partition::detail::Peaks peaks;
        peaks.observe(0, q54_rms_key_limbs);
        const auto bounds = rms_partition::detail::make_bounds(window.step, peaks, live, 0);
        require(rows && bounds && bounds->arithmetic_upper_bytes <= rms_partition::arithmetic_cap &&
                    bounds->hybrid_limb_peak_bytes == rms_partition::shared_cap,
                "Q54 raw prefix attention import split refused");
        // The import is isolated: coefficient backing uses the shared slot;
        // fixed and measured non-limb bytes use arithmetic. No key is installed.
        imported.reset();
        cover();
        const auto ready = alloc::rms_mark();
        for (const auto& part : ids) {
            for (const auto id : part) {
                const auto death = q54_rms_lifetime(id).death;
                require(window.events.finish < death && death < ready, "Q54 imported key did not retire");
            }
        }
        std::printf("Q54 upstream attention_import held_limbs=%zu limb_births=%zu "
                    "aggregate_scratch_charge_bytes=%zu measured_nonlimb_peak_bytes=%zu "
                    "arithmetic_upper_bytes=%zu key_import_bytes=%zu "
                    "prior_stock_finish=%llu repack_key_retired=%llu import_start=%llu import_finish=%llu import_ready=%llu\n",
                    live, window.step.limb_births, bounds->observed_aggregate_scratch_bytes,
                    window.step.rms_nonlimb_peak_bytes,
                    bounds->arithmetic_upper_bytes, bounds->hybrid_limb_peak_bytes,
                    static_cast<unsigned long long>(last_window.finish),
                    static_cast<unsigned long long>(retired),
                    static_cast<unsigned long long>(window.events.start),
                    static_cast<unsigned long long>(window.events.finish),
                    static_cast<unsigned long long>(ready));
        require(std::fflush(stdout) == 0, "Q54 upstream row flush failed");
        return ready;
    }

private:
    static std::size_t audit(bool projection) { return projection ? alloc::persistent_rms_audit_bytes : 0; }
    double scale(unsigned q) const { return params_.GetScalingFactorReal(54 - q); }
    double big(unsigned q) const { return params_.GetScalingFactorRealBig(54 - q); }

    const CryptoContext<DCRTPoly>& context_;
    const CryptoParametersCKKSRNS& params_;
    const std::string& tag_;
    const EvalKey<DCRTPoly>& key_;
    RmsKeyGenerations key_ids_;
    uint64_t key_ready_;
    std::array<Ciphertext<DCRTPoly>, 13> owners_{};
};

void check_q54_upstream_allocations(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                                    const std::string& tag, const EvalKey<DCRTPoly>& key, uint64_t key_ready,
                                    const Q54UpstreamInputs& inputs) {
    const auto trial = [&] { return Q54UpstreamTrial(context, params, tag, key, key_ready); };
    {
        auto run = trial();
        run.admit(std::array{54, 54});
        run.owner(2) = run.operand(54, 2);
        Ciphertext<DCRTPoly> result;
        run.rotate("norm_ssa11_rotate", 54, 4, run.owner(2), result, false);
        run.publish(result, 3);
    }
    {
        auto run = trial();
        run.admit(std::array{54, 53});
        auto plain = run.encode("norm_ssa34_encode", 53, inputs.rms_term, false);
        auto result = run.term("norm_ssa34_term", 53, 1, plain, false, false);
        run.drop("norm_ssa34_drop", 53, result, false);
        run.publish(result, 2);
        run.retire(run.owner(1));
        plain = run.encode("norm_ssa35_encode", 52, inputs.rms_add, false);
        result = run.term("norm_ssa35_term", 52, 2, plain, true, false);
        run.publish(result, 3);
        run.retire(run.owner(2));
    }
    {
        auto run = trial();
        run.admit(q54_rms_slots55);
        auto plain = run.encode("norm_ssa55_encode", 48, inputs.rms_late_term, false);
        auto result = run.term("norm_ssa55_term", 48, 11, plain, false, false);
        run.drop("norm_ssa55_drop", 48, result, false);
        run.publish(result, 12);
        // Sampled independently, the adjacent maximal packed and alignment
        // witnesses would duplicate nine resident owners in the fixed journal.
        // Carry those generations into SSA60 and update only its live set.
        for (const auto dead : {4U, 6U, 11U})
            run.retire(run.owner(dead));
        run.owner(4) = run.operand(47);  // SSA57
        run.owner(6) = run.operand(47);  // SSA59
        require(run.cover() == 1164, "wrong Q54 upstream SSA60 carried live inventory");
        auto aligned = run.align("norm_align60_clone", "norm_align60_drop", 1, 50, 49);
        run.aligned_add(aligned, 2);
        run.publish(aligned, 11);
        run.retire(run.owner(1));
        run.retire(run.owner(2));
    }
    {
        auto run = trial();
        run.admit(std::array{54, 52, 51, 50});
        auto aligned = run.align("norm_align40_clone", "norm_align40_drop", 1, 52, 51);
        run.retire(aligned);
    }
    {
        auto run = trial();
        run.admit(std::array{54, 47});
        auto aligned = run.align("norm_align71_clone", "norm_align71_drop", 0, 54, 47);
        run.retire(aligned);
    }
    {
        auto run = trial();
        run.admit(std::array{46});
        auto plain = run.encode("gamma_encode", 46, inputs.gamma, false);
        auto result = run.term("gamma_term", 46, 0, plain, false, false);
        run.retire(run.owner(0));
        run.publish(result, 1);
    }
    {
        auto run = trial();
        run.admit(std::array{45, 45, 45, 45, 45, 45});
        run.owner(7) = run.operand(46, 2);
        Ciphertext<DCRTPoly> next;
        run.rotate("qkv_baby_rotate", 46, 4, run.owner(7), next, false);
        // Publication covers both resident owners before the predecessor becomes drop scratch.
        run.publish(next, 6);
        auto raw = std::move(run.owner(7));
        run.drop("qkv_baby_drop", 46, raw, true);
        run.publish(raw, 7);
    }
    {
        auto run = trial();
        run.admit(std::array{45, 45, 45, 45, 45, 45, 45, 45, 44});
        run.owner(12) = run.operand(45, 2);
        Ciphertext<DCRTPoly> next;
        // The provider's coefficient vector is allocated before its giant loop.
        std::vector<double> coefficients(inputs.dense.begin(), inputs.dense.end());
        run.rotate("qkv_giant_rotate", 45, 32, run.owner(12), next, false);
        run.retire(run.owner(12));
        run.publish(next, 9);
        auto plain = run.encode("qkv_dense_encode", 45, coefficients, true);
        auto term = run.term("qkv_dense_term", 45, 0, plain, false, true);
        run.add("qkv_dense_sum", 45, 9, term);
        auto raw = std::move(run.owner(9));
        run.drop("qkv_tile_drop", 45, raw, true);
        run.publish(raw, 10);
        for (unsigned baby = 0; baby < 8; ++baby)
            run.retire(run.owner(baby));
        plain = run.encode("qkv_bias_encode", 44, inputs.dense_bias, true);
        run.add_bias(run.owner(10), plain);
    }
    auto run = trial();
    // The two divided Q lanes and KV tile survive both K/V routes.
    run.admit(std::array{43, 43, 44});
    for (unsigned lane = 0; lane < inputs.repack.size(); ++lane) {
        const unsigned q = lane ? 25 : 44;
        unsigned source = 2;
        if (lane) {
            run.owner(8) = run.clone("repack_v_restrict", 44, 2, q);
            source = 8;
        }
        run.owner(9) = run.operand(q, 2);  // a prior giant's accumulator
        // Charge the actual seven occupied fourfold K/V masks.
        std::array<std::vector<double>, 7> masks;
        const auto correction = params.GetScalingFactorReal(54 - q) / params.GetScalingFactorReal(54 - 44);
        for (unsigned i = 0; i < masks.size(); ++i) {
            const auto& slots = inputs.repack[lane][i];
            masks[i].assign(slots.begin(), slots.end());
            for (auto& slot : masks[i])
                slot *= correction;
        }
        // Ascending offset indexes: K uses 26 (two units), V uses 29
        // (one unit). Both follow the already-present offset 32 sum.
        auto plain = run.encode(lane ? "repack_v_encode" : "repack_k_encode", q, masks[lane ? 5 : 4], true);
        auto term = run.term(lane ? "repack_v_term" : "repack_k_term", q, source, plain, false, true);
        // K samples the successor of a real unit rotation without holding
        // its previous source past replacement. V separately samples the
        // one-digit shape; another V turn has the same inventory.
        for (unsigned turn = 0; turn < (lane ? 1U : 2U); ++turn) {
            Ciphertext<DCRTPoly> next;
            run.rotate(lane ? "repack_v_baby_rotate" :
                           turn ? "repack_k_baby_successor" : "repack_k_baby_rotate",
                       q, 1, term, next, true);
            run.retire(term);
            term = std::move(next);  // deliberately still scratch
            run.cover(term);
        }
        run.add(lane ? "repack_v_sum" : "repack_k_sum", q, 9, term);
        if (lane) {
            run.retire(run.owner(8));  // restricted source dies at route exit
        } else {
            auto key_append = std::move(run.owner(9));
            run.publish(key_append, 7);
        }
    }
    run.retire(run.owner(2));
    require(run.cover() == 310, "wrong Q54 upstream raw append inventory");
}

// Separate journal from the original Norm/QKV/repack witnesses. Start at
// synthetic repack exits and carry the actual sealed pair across all phases.
void check_q54_raw_prefix_allocations(const CryptoContext<DCRTPoly>& context) {
    check_q54_modeled_attention_profile(context);
    require(std::fegetround() == FE_TONEAREST, "wrong Q54 raw prefix floating point profile");
    check_no_keys(context);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    constexpr auto kind = Q54Custody::Kind::RawKv;
    const auto binding = [&](unsigned phase) { return q54_binding(q54_generated_plan_digest, tag, phase, kind); };
    std::puts("Q54 raw prefix allocation witness (public synthetic operands and one key import per phase)");
    require(std::fflush(stdout) == 0, "Q54 raw prefix header flush failed");
    alloc::enable();
    alloc::begin(alloc::Arm::rms);
    {
        std::optional<Q54Custody> sealed;
        uint64_t previous_import_ready = 0;
        for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
            auto key = q54_public_hybrid_key(context, *params, tag);
            const auto key_ready = alloc::rms_mark();
            require(previous_import_ready < key_ready, "Q54 raw prefix phases overlap key import");
            std::printf("Q54 raw prefix phase=%u prior_import_ready=%llu repack_key_ready=%llu\n", phase,
                        static_cast<unsigned long long>(previous_import_ready),
                        static_cast<unsigned long long>(key_ready));
            Q54UpstreamTrial run(context, *params, tag, key, key_ready);
            run.admit(std::array{43, 43});
            run.owner(2) = run.operand(44, 2);
            run.owner(3) = run.operand(25, 2);
            if (phase) {
                require(sealed.has_value(), "missing Q54 raw prefix custody pair");
                run.restore(*sealed, binding(phase - 1), 4, 5);
                sealed.reset();
                require(run.cover() == 448, "wrong Q54 raw KV restored overlap");
                auto key_append = std::move(run.owner(2));
                run.add("key_append_raw", 44, 4, key_append);
                auto value_append = std::move(run.owner(3));
                run.add("value_append_raw", 25, 5, value_append);
            } else {
                auto key_append = std::move(run.owner(2));
                run.publish(key_append, 4);
                auto value_append = std::move(run.owner(3));
                run.publish(value_append, 5);
            }
            require(run.cover() == 310, "wrong Q54 raw KV accumulated overlap");
            const auto key_ids = q54_endpoint_ids(run.owner(4));
            const auto value_ids = q54_endpoint_ids(run.owner(5));
            auto score = run.clone("score_clone", 44, 4, 44);
            run.drop("score_drop", 44, score, true);
            run.publish(score, 6);
            require(run.cover() == 396, "wrong Q54 raw KV score overlap");
            auto value = run.clone("value_clone", 25, 5, 25);
            auto last_window = run.drop("value_prefix_drop", 25, value, true);
            run.publish(value, 7);
            require(run.cover() == 444 && q54_endpoint_ids(run.owner(4)) == key_ids &&
                        q54_endpoint_ids(run.owner(5)) == value_ids,
                    "Q54 raw KV originals changed during clone and drop");
            if (phase + 1 < two_decode_phases) {
                sealed.emplace(context, binding(phase), kind);
                last_window = run.seal(*sealed, 4, 5);
            }
            run.retire(run.owner(4));
            run.retire(run.owner(5));
            require(run.cover() == 306, "wrong Q54 raw prefix attention inventory after retirement");
            previous_import_ready = run.import_attention_key(key, last_window);
        }
        require(!sealed, "Q54 raw prefix fixture left a sealed pair");
    }
    const auto journal = alloc::rms_lifetimes();
    for (auto* row = journal.begin; row != journal.end; ++row)
        require(row->death > row->birth, "unretired Q54 raw prefix limb generation");
    alloc::seal(alloc::Arm::rms);
    alloc::require_retired(alloc::Arm::rms);
    alloc::disable();
    check_no_keys(context);
}
