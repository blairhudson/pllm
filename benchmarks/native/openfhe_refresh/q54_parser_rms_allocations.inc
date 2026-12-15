// Included only by the standalone allocation parser, inside its private namespace.
namespace rms_partition = q54_rms_partition;

struct Q54RmsLiveOwner {
    uint16_t ssa, towers, last;
};

constexpr std::array<Q54RmsLiveOwner, 12> q54_rms_live_at56{{
    {6, 54, 71}, {39, 50, 60}, {41, 49, 60}, {43, 49, 61},
    {44, 49, 56}, {45, 48, 62}, {46, 49, 58}, {47, 48, 63},
    {49, 48, 64}, {51, 48, 65}, {53, 47, 66}, {55, 47, 67},
}};
constexpr std::size_t q54_rms_key_limbs = 4 * (54 + 20);
constexpr std::size_t q54_rms_held_limbs = 1172;
constexpr std::size_t q54_rms_live_cap = 1268;
constexpr std::size_t q54_rms_ssa56_ordinal = 25;
constexpr odd_root::Limb q54_rms_ssa56_divisor{
    131072, 4398021869569ULL, 22785833, odd_root::Layout::BitReversedOddEvaluation};
constexpr uint64_t q54_rms_ssa56_multiplier = 1;
constexpr double q54_rms_a49 = 0x1.0000160022a30p+42;
constexpr double q54_rms_a48 = 0x1.00008a0079963p+42;
static_assert(composed_ring == q54_rms_ssa56_divisor.degree &&
              odd_root::scale == (int64_t{1} << 46) && odd_root::cutoff == 500 * odd_root::scale &&
              odd_root::payload_bytes + odd_root::overhead_budget == alloc::observer_bytes);

struct Q54RmsSample {
    alloc::Step step;
    std::size_t resident_limb_bytes;
    rms_partition::Bounds partition;
};

void check_q54_rms_product_schedule(const PackedPlan& norm) {
    require(norm.steps.size() == 72, "wrong Q54 RMS product wire length");
    const auto check_product = [&](uint16_t ssa, uint16_t lhs, uint16_t rhs) {
        const auto& step = norm.steps[ssa - 1];
        require(step.op == PackedOp::Multiply && step.left == lhs && step.rhs == rhs && step.coefficients.empty(),
                "wrong Q54 RMS product wire edge");
    };
    check_product(7, 6, 6);
    check_product(56, 44, 46);
    // Replay delayed tower counts (drop at 33 rather than 7) and last uses.
    // The exact wire reader binds all phases, including eager annotations.
    std::array<uint16_t, 73> towers{54}, last{};
    std::size_t drop_ordinal = 0;
    for (uint16_t ssa = 1; ssa < towers.size(); ++ssa) {
        const auto& step = norm.steps[ssa - 1];
        require(step.left < ssa, "wrong Q54 RMS product source");
        auto q = towers[step.left];
        last[step.left] = ssa;
        if (step.op == PackedOp::Multiply || step.op == PackedOp::Add) {
            require(step.rhs < ssa, "wrong Q54 RMS product source");
            if (ssa > 33)
                drop_ordinal += q != towers[step.rhs];  // Alignment division precedes any output division.
            q = std::min(q, towers[step.rhs]);
            last[step.rhs] = ssa;
        }
        const bool drop = ssa == 33 || (ssa > 33 &&
            (step.op == PackedOp::Multiply || step.op == PackedOp::MultiplySlots));
        require(q > drop, "wrong Q54 RMS product tower count");
        if (ssa == 56)
            require(drop && drop_ordinal == q54_rms_ssa56_ordinal && q == 49 &&
                        towers[step.left] == 49 && towers[step.rhs] == 49,
                    "wrong Q54 input_norm product drop site");
        drop_ordinal += drop;
        towers[ssa] = q - drop;
    }
    require(towers[7] == 54 && towers[56] == 48, "wrong Q54 RMS product output basis");
    std::size_t next = 0, held = 0;
    for (uint16_t ssa = 0; ssa < 56; ++ssa) {
        require(!(ssa < 7 && last[ssa] >= 7) || ssa == 6, "unexpected Q54 RMS SSA7 coowner");
        if (last[ssa] < 56)
            continue;
        require(next < q54_rms_live_at56.size(), "unexpected Q54 RMS SSA56 coowner");
        const auto& expected = q54_rms_live_at56[next++];
        require(expected.ssa == ssa && expected.towers == towers[ssa] && expected.last == last[ssa],
                "wrong Q54 RMS SSA56 coowner schedule");
        held += 2 * towers[ssa];
    }
    require(next == q54_rms_live_at56.size() && held == q54_rms_held_limbs,
            "incomplete Q54 RMS SSA56 coowner schedule");
}

using RmsEndpoint = std::array<LimbIds, 2>;
static_assert(std::is_same_v<RmsEndpoint, rms_partition::Endpoint>);
using RmsValues = std::array<Ciphertext<DCRTPoly>, 57>;
using RmsGenerations = std::array<RmsEndpoint, std::tuple_size_v<RmsValues>>;
using RmsKeyGenerations = std::array<LimbIds, 4>;

RmsKeyGenerations q54_rms_key_ids(const EvalKey<DCRTPoly>& key) {
    return {q54_limb_ids(key->GetAVector().at(0)), q54_limb_ids(key->GetAVector().at(1)),
            q54_limb_ids(key->GetBVector().at(0)), q54_limb_ids(key->GetBVector().at(1))};
}

template <std::size_t Capacity, class Collect>
void check_q54_rms_limb_cover(const EvalKey<DCRTPoly>& key, const RmsKeyGenerations& key_ids,
                              const Collect& collect) {
    std::array<uint64_t, Capacity> ids{};
    std::size_t size = 0;
    const auto append = [&](const LimbIds& part) {
        for (const auto id : part) {
            if (id) {
                require(size < ids.size(), "Q54 RMS live witness overflow");
                ids[size++] = id;
            }
        }
    };
    require(q54_rms_key_ids(key) == key_ids, "stale Q54 RMS stand-in generation");
    for (const auto& part : key_ids)
        append(part);
    collect(append);
    std::sort(ids.begin(), ids.begin() + size);
    require(alloc::covers_live_limbs(ids.data(), size) && alloc::live_limb_bytes() == size * alloc::mib,
            "partial or aliased Q54 RMS live witness");
}

void check_q54_rms_cover(const RmsValues& values, const RmsGenerations& generations,
                          const EvalKey<DCRTPoly>& key, const RmsKeyGenerations& key_ids,
                          const Ciphertext<DCRTPoly>& scratch = {}, const RmsEndpoint& scratch_ids = {}) {
    // 1268 live + 296 key, or 1172 live + 296 key + 98 raw product.
    check_q54_rms_limb_cover<q54_rms_live_cap + q54_rms_key_limbs + 2>(key, key_ids, [&](const auto& append) {
        const auto endpoint = [&](const Ciphertext<DCRTPoly>& value, const RmsEndpoint& expected) {
            require((value ? q54_endpoint_ids(value) : RmsEndpoint{}) == expected,
                    "stale or missing Q54 RMS endpoint generation");
            for (const auto& part : expected)
                append(part);
        };
        for (std::size_t ssa = 0; ssa < values.size(); ++ssa)
            endpoint(values[ssa], generations[ssa]);
        endpoint(scratch, scratch_ids);
    });
}

const alloc::LimbLifetime& q54_rms_lifetime(uint64_t id) {
    const auto journal = alloc::rms_lifetimes();
    const auto* row = std::lower_bound(journal.begin, journal.end, id,
                                      [](const auto& limb, auto birth) { return limb.birth < birth; });
    require(row != journal.end && row->birth == id, "missing Q54 RMS limb generation");
    return *row;
}

using RmsTails = std::array<uint64_t, 2>;

bool q54_rms_ssa56_tails_match(const RmsEndpoint& product_ids, const RmsTails& tails) {
    return tails[0] && tails[1] && tails[0] != tails[1] &&
           tails == RmsTails{product_ids[0][48], product_ids[1][48]} &&
           !q54_rms_lifetime(tails[0]).death && !q54_rms_lifetime(tails[1]).death;
}

bool q54_rms_ssa56_metadata(const CiphertextImpl<DCRTPoly>& product,
                           const CryptoContext<DCRTPoly>& context, std::string_view tag) {
    return product.GetCryptoContext() == context && std::string_view(product.GetKeyTag()) == tag &&
           product.GetLevel() == 5 && product.GetNoiseScaleDeg() == 2 &&
           product.GetScalingFactor() == q54_rms_a49 * q54_rms_a49 &&
           product.GetSlots() == refresh_slots && product.GetEncodingType() == CKKS_PACKED_ENCODING &&
           product.GetElements().size() == 2;
}

bool q54_check_rms_ssa56_centered(const Ciphertext<DCRTPoly>& product,
                                 const CryptoContext<DCRTPoly>& context, std::string_view tag,
                                 const CryptoParametersCKKSRNS& params, const RmsEndpoint& product_ids,
                                 const RmsTails& tails) {
    if (!product || product.use_count() != 1 || !q54_rms_ssa56_metadata(*product, context, tag) ||
        !q54_rms_ssa56_tails_match(product_ids, tails))
        return false;

    auto& arena = q54_centered_arena();
    const auto& ordered_q = params.GetElementParams()->GetParams();
    const auto& elements = std::as_const(*product).GetElements();
    const bool fit = q54_check_centered_pair([&](unsigned component) {
        const auto& poly = elements[component];
        if (poly.GetRingDimension() != q54_rms_ssa56_divisor.degree || poly.GetNumOfElements() != 49 ||
            poly.GetFormat() != Format::EVALUATION || poly.GetParams()->GetParams().size() != 49)
            return false;
        for (uint32_t i = 0; i < 49; ++i) {
            const auto& expected = *ordered_q[i];
            const NativePoly& limb = poly.GetElementAtIndex(i);
            if (limb.IsEmpty() || limb.GetLength() != q54_rms_ssa56_divisor.degree ||
                limb.GetFormat() != Format::EVALUATION ||
                *poly.GetParams()->GetParams()[i] != expected || *limb.GetParams() != expected ||
                limb.GetValues().GetModulus() != expected.GetModulus() ||
                alloc::limb_id(std::addressof(limb.GetValues()[0]), true) != product_ids[component][i])
                return false;
        }
        const NativePoly& tail = poly.GetElementAtIndex(48);
        const auto& words = tail.GetValues();
        const odd_root::Limb observed{words.GetLength(), tail.GetModulus().ConvertToInt(),
                                      tail.GetParams()->GetRootOfUnity().ConvertToInt(),
                                      odd_root::Layout::BitReversedOddEvaluation};
        // Refuse malformed words without constructing an exception inside the measured window.
        for (std::size_t i = 0; i < observed.degree; ++i) {
            if (words[i].ConvertToInt() >= observed.modulus)
                return false;
        }
        return q54_centered_fit(arena.check_centered(observed, q54_rms_ssa56_divisor, q54_rms_ssa56_multiplier,
                                                   [&](std::size_t i) { return words[i].ConvertToInt(); }));
    });
    try {
        const bool wiped = arena.cleared();
        return fit && wiped;
    } catch (...) {
        return false;
    }
}

void check_q54_rms_product_lifetimes(uint64_t start, uint64_t finish, const alloc::Step& step,
                                     const RmsEndpoint& product, std::size_t q) {
    const auto journal = alloc::rms_lifetimes();
    std::size_t births = 0, survivors = 0;
    for (auto* row = journal.begin; row != journal.end; ++row) {
        if (row->birth <= start) {
            require(row->death <= start || row->death > finish, "Q54 RMS product retired a prior generation");
        } else if (row->birth <= finish) {
            ++births;
            if (!row->death || row->death > finish) {
                require(std::find(product[0].begin(), product[0].end(), row->birth) != product[0].end() ||
                            std::find(product[1].begin(), product[1].end(), row->birth) != product[1].end(),
                        "unexpected Q54 RMS product survivor");
                ++survivors;
            }
        }
    }
    require(births == step.limb_births && survivors == 2 * q && births > 3 * q,
            "incomplete Q54 RMS product limb census");
}

void check_q54_rms_serial_drop(uint64_t start, uint64_t finish, const alloc::Step& step,
                               const std::array<uint64_t, 2>& tails) {
    const auto d0 = q54_rms_lifetime(tails[0]).death;
    const auto d1 = q54_rms_lifetime(tails[1]).death;
    require(tails[0] < start && tails[1] < start && start < d0 && d0 < d1 && d1 < finish,
            "wrong Q54 RMS component tail death order");
    std::array<std::size_t, 2> temporary{};
    const auto journal = alloc::rms_lifetimes();
    for (auto* row = journal.begin; row != journal.end; ++row) {
        if (row->birth <= start) {
            require(row->death <= start || row->death > finish ||
                        row->birth == tails[0] || row->birth == tails[1],
                    "Q54 RMS drop retired a non-tail generation");
        } else if (row->birth <= finish) {
            const bool second = row->birth > d0;
            require(row->birth < row->death && row->death < (second ? d1 : d0),
                    "Q54 RMS drop temporary straddled a tail retirement");
            ++temporary[second];
        }
    }
    require(temporary[0] >= 48 && temporary[1] >= 48 &&
                temporary[0] + temporary[1] == step.limb_births,
            "incomplete Q54 RMS drop limb census");
}

enum class RmsCapControl { None, Arithmetic, Hybrid };

template <class Replay>
Q54RmsSample check_q54_rms_partition(const rms_partition::Window& window, const alloc::Step& step,
                                    const RmsEndpoint& endpoint, std::size_t resident, RmsCapControl cap_control,
                                    const Replay& replay, std::size_t persistent = 0) {
    const auto journal = alloc::rms_lifetimes();
    require(window.import_finished < window.start, "Q54 RMS key import overlaps stock window");
    const auto bounds = replay(journal, window, step, endpoint);
    require(bounds.has_value(), "Q54 RMS partition replay refused");
    require(step.peak >= alloc::rms_fixed_bytes && step.peak - alloc::rms_fixed_bytes >= resident &&
                 bounds->observed_aggregate_scratch_bytes == step.peak - resident + persistent &&
                bounds->observed_aggregate_scratch_bytes <= rms_partition::arithmetic_cap + rms_partition::shared_cap,
            "Q54 RMS partition aggregate charge disagrees or exceeds reservation");
    require(bounds->fits(), "Q54 RMS partition exceeds reservation");

    // Perturb copies of real evidence; never change the observer journal, stock operands or caps.
    auto duplicate = endpoint;
    duplicate[1][0] = duplicate[0][0];
    auto reordered = endpoint;
    std::swap(reordered[0][0], reordered[0][1]);
    auto wrong_births = step;
    --wrong_births.limb_births;
    const rms_partition::Window overlapping{window.start + 1, window.start, window.finish};
    require(!replay(journal, window, step, duplicate) &&
                !replay(journal, window, step, reordered) &&
                !replay(journal, window, wrong_births, endpoint) &&
                !replay(journal, overlapping, step, endpoint),
            "Q54 RMS partition replay refusal control failed");

    if (cap_control == RmsCapControl::None)
        return {step, resident, *bounds};

    // Raise both observed peaks equally to breach only the selected cap by one byte.
    const bool arithmetic = cap_control == RmsCapControl::Arithmetic;
    const auto arithmetic_headroom = rms_partition::arithmetic_cap - bounds->arithmetic_upper_bytes;
    const auto hybrid_headroom = rms_partition::shared_cap - bounds->hybrid_upper_bytes;
    const auto target_headroom = arithmetic ? arithmetic_headroom : hybrid_headroom;
    const auto other_headroom = arithmetic ? hybrid_headroom : arithmetic_headroom;
    require(target_headroom < other_headroom, "Q54 RMS partition metadata control cannot isolate cap");
    const auto extra_metadata = target_headroom + 1;
    require(step.peak <= std::numeric_limits<std::size_t>::max() - extra_metadata &&
                step.rms_nonlimb_peak_bytes <= std::numeric_limits<std::size_t>::max() - extra_metadata,
            "Q54 RMS partition metadata control would overflow");
    auto inflated = step;
    inflated.peak += extra_metadata;
    inflated.rms_nonlimb_peak_bytes += extra_metadata;
    const auto over_cap = replay(journal, window, inflated, endpoint);
    require(over_cap && !over_cap->fits() &&
                 over_cap->observed_aggregate_scratch_bytes == inflated.peak - resident + persistent &&
                over_cap->arithmetic_limb_peak_bytes == bounds->arithmetic_limb_peak_bytes &&
                over_cap->hybrid_limb_peak_bytes == bounds->hybrid_limb_peak_bytes &&
                (over_cap->arithmetic_upper_bytes > rms_partition::arithmetic_cap) == arithmetic &&
                (over_cap->hybrid_upper_bytes > rms_partition::shared_cap) == !arithmetic,
            "Q54 RMS partition did not isolate the selected cap");
    return {step, resident, *bounds};
}

#include "q54_parser_upstream_allocations.inc"

void check_q54_rms_allocations(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 RMS allocation fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && composed_ring == 131072 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    require(std::fegetround() == FE_TONEAREST && OpenFHEParallelControls.GetNumThreads() == 1,
            "wrong Q54 RMS allocation floating point or thread profile");
    check_no_keys(context);
    Q54UpstreamInputs upstream;
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad() && plan.normalization.size() == two_decode_phases,
                "incomplete Q54 RMS allocation provider plan");
        check_q54_bound_parameters(plan, context);
        for (const auto& norm : plan.normalization)
            check_q54_rms_product_schedule(norm);
        check_q54_upstream_schedule(plan, upstream);
    }
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& divisor = params->GetElementParams()->GetParams().at(48);
    require(params->GetCompositeDegree() == 1 && divisor->GetRingDimension() == q54_rms_ssa56_divisor.degree &&
                divisor->GetModulus().ConvertToInt() == q54_rms_ssa56_divisor.modulus &&
                divisor->GetRootOfUnity().ConvertToInt() == q54_rms_ssa56_divisor.root &&
                params->GetModReduceFactor(48) == static_cast<double>(q54_rms_ssa56_divisor.modulus),
            "wrong Q54 RMS SSA56 drop divisor");
    const auto a54 = nominal_scale(context, 0), a49 = nominal_scale(context, 5);
    const auto a48 = nominal_scale(context, 6);
    require(a54 == 0x1.0000170000400p+42 && a49 == q54_rms_a49 && a48 == q54_rms_a48 &&
                a49 * a49 / static_cast<double>(q54_rms_ssa56_divisor.modulus) == a48,
            "wrong Q54 RMS allocation scale schedule");
    const std::string tag(32, 'a');
    RmsValues values{};
    RmsGenerations generations{};
    alloc::enable();
    alloc::begin(alloc::Arm::rms);
    auto keys = q54_ssa15_public_keys(context, *params, tag);
    const auto& key = check_q54_ssa15_key(context, *params, keys, tag, q54_ssa15_index, 54, 0);
    const auto key_ids = q54_rms_key_ids(key);
    const auto import_finished = alloc::rms_mark();
    const auto admit = [&](uint16_t ssa, uint16_t towers) {
        require(!values[ssa], "duplicate Q54 RMS live owner");
        values[ssa] = synthetic_q54_operand(context, tag, towers);
        for (uint32_t c = 0; c < 2; ++c)
            fill_q54_ssa15_public_poly(values[ssa]->GetElements()[c], 6 + 2 * ssa + c);
        generations[ssa] = q54_endpoint_ids(values[ssa]);
    };
    const auto cover = [&](const Ciphertext<DCRTPoly>& scratch = {}, const RmsEndpoint& ids = {}) {
        check_q54_rms_cover(values, generations, key, key_ids, scratch, ids);
    };
    const auto retire = [&](uint16_t ssa) {
        const auto before = alloc::rms_mark();
        values[ssa].reset();
        for (const auto& part : generations[ssa]) {
            for (const auto id : part) {
                if (id)
                    require(q54_rms_lifetime(id).death > before, "wrong Q54 RMS live owner retirement");
            }
        }
        generations[ssa] = {};
        cover();
        return before;
    };
    const auto multiply = [&](uint16_t ssa, uint16_t lhs, uint16_t rhs, uint16_t q, double scale,
                              std::size_t held) {
        cover();
        require(alloc::live_limbs() == q54_rms_key_limbs + held, "wrong Q54 RMS resident limb charge");
        const auto resident = alloc::live_limb_bytes();  // Actual malloc_size of live and key limbs only.
        check_no_keys(context);
        const auto start = alloc::rms_mark();
        alloc::start_step(alloc::Phase::stock);
        auto product = context->GetScheme()->EvalMult(values[lhs], values[rhs], key);
        const auto step = alloc::end_step();
        const auto finish = alloc::event();  // end_step advances past the last allocation event.
        const auto ids = q54_endpoint_ids(product, true, start);
        check_q54_rms_product_lifetimes(start, finish, step, ids, q);
        cover(product, ids);
        check_q54_drop_state(product, {DelayedAction::Product, ssa, 0, 0, q,
                                      static_cast<uint16_t>(54 - q), 2, 2, scale * scale});
        check_no_keys(context);
        const auto cap_control = ssa == 7 ? RmsCapControl::Arithmetic : RmsCapControl::None;
        const auto sample = check_q54_rms_partition({import_finished, start, finish}, step, ids, resident, cap_control,
            [q](const auto& journal, const auto& window, const auto& measurement, const auto& output) {
                return rms_partition::replay_evalmult(journal, window, measurement, output, q);
            });
        return std::make_tuple(std::move(product), sample, ids);
    };
    admit(6, 54);
    auto [square, square_sample, square_ids] = multiply(7, 6, 6, 54, a54, 108);
    values[7] = std::move(square);
    generations[7] = square_ids;
    cover();
    retire(7);  // This two-site fixture skips the intervening energy/suffix graph.

    for (const auto& owner : q54_rms_live_at56) {
        if (owner.ssa != 6)
            admit(owner.ssa, owner.towers);
    }
    check_q54_ssa15_key(context, *params, keys, tag, q54_ssa15_index, 49, 5);
    auto [product, product_sample, product_ids] = multiply(56, 44, 46, 49, a49, q54_rms_held_limbs);
    auto expected = product_ids;
    const RmsTails tails{expected[0][48], expected[1][48]};
    expected[0][48] = expected[1][48] = 0;
    require(!q54_rms_ssa56_tails_match(product_ids, {tails[1], tails[0]}) &&
                !q54_rms_ssa56_tails_match(product_ids, {tails[0], tails[0]}) &&
                !q54_rms_ssa56_tails_match(product_ids, {product_ids[0][47], tails[1]}) &&
                !q54_rms_ssa56_tails_match(product_ids, {0, tails[1]}) &&
                !q54_rms_ssa56_metadata(*product, {}, tag) &&
                !q54_rms_ssa56_metadata(*product, context, ""),
            "Q54 RMS centered pair refusal control failed");
    {
        const auto alias = product;
        require(!q54_check_rms_ssa56_centered(alias, context, tag, *params, product_ids, tails),
                "Q54 RMS centered pair refusal control failed");
    }

    cover(product, product_ids);
    require(alloc::live_limb_bytes() == product_sample.resident_limb_bytes + 98 * alloc::mib,
            "wrong Q54 RMS raw product coefficient charge");
    const auto start = alloc::rms_mark();
    alloc::start_step(alloc::Phase::stock);
    const auto before_observer = alloc::event();
    // Scope all const borrows to the gate; stock rescale gets the original product.
    const bool fit = q54_check_rms_ssa56_centered(product, context, tag, *params, product_ids, tails);
    const auto after_observer = alloc::event();
    require(fit && before_observer == after_observer, "Q54 RMS centered pair refused");
    context->GetScheme()->ModReduceInternalInPlace(product, 1);
    const auto step = alloc::end_step();
    const auto finish = alloc::event();
    check_q54_rms_serial_drop(start, finish, step, tails);
    check_q54_drop_state(product, {DelayedAction::Drop, 56, 0, 0, 48, 6, 2, 1, a48});
    require(!q54_rms_ssa56_tails_match(product_ids, tails) && !q54_rms_ssa56_metadata(*product, context, tag),
            "Q54 RMS centered pair refusal control failed");
    const auto reduced_ids = q54_endpoint_ids(product);
    require(reduced_ids == expected, "wrong Q54 RMS retained product generations");
    cover(product, reduced_ids);
    const auto drop_sample = check_q54_rms_partition({import_finished, start, finish}, step, reduced_ids,
        product_sample.resident_limb_bytes, RmsCapControl::Hybrid,
        [&raw = product_ids](const auto& journal, const auto& window, const auto& measurement, const auto& output) {
            return rms_partition::replay_drop(journal, window, measurement, raw, output);
        });
    expect_refusal(context, "partial or aliased Q54 RMS live witness", [&] { cover(); });

    // No coefficient is copied or reallocated at publication. SSA44 is
    // still live at the 1268-limb checkpoint and dies only after that move.
    const auto before_publish = alloc::event();
    values[56] = std::move(product);
    generations[56] = reduced_ids;
    cover();
    require(alloc::event() == before_publish && alloc::live_limbs() == q54_rms_key_limbs + q54_rms_live_cap,
            "wrong Q54 RMS SSA56 publication");
    const auto publish = alloc::rms_mark();
    const auto ssa44_end = retire(44);
    require(alloc::live_limbs() == q54_rms_key_limbs + 1170, "wrong Q54 RMS SSA56 last-use charge");
    const auto tail0_death = q54_rms_lifetime(tails[0]).death;
    const auto tail1_death = q54_rms_lifetime(tails[1]).death;

    // Negative controls use actual generations, outside the measurement windows.
    expect_refusal(context, "wrong Q54 RMS component tail death order",
                   [&] { check_q54_rms_serial_drop(start, finish, step, {tails[1], tails[0]}); });
    expect_refusal(context, "missing Q54 RMS limb generation", [&] { q54_rms_lifetime(0); });
    auto stale = generations;
    stale[56][0][0] = tails[0];
    expect_refusal(context, "stale or missing Q54 RMS endpoint generation",
                   [&] { check_q54_rms_cover(values, stale, key, key_ids); });
    for (const auto& owner : q54_rms_live_at56) {
        if (owner.ssa != 44)
            retire(owner.ssa);
    }
    retire(56);
    const auto report = [](unsigned ssa, const char* operation, const Q54RmsSample& sample) {
        const auto& step = sample.step;
        const auto resident = sample.resident_limb_bytes;
        const auto scratch = step.peak - resident;
        // Peak over interposed C++ allocations, not process RSS. Resident
        // coefficients are constant in each window; all metadata is charged.
        std::printf("Q54 RMS SSA%u %s operator_allocation_peak_bytes=%zu resident_limb_bytes=%zu "
                    "aggregate_scratch_charge_bytes=%zu "
                    "aggregate_416_fit=%d aggregate_712_fit=%d limb_births=%zu\n",
                    ssa, operation, step.peak - alloc::rms_fixed_bytes, resident, scratch,
                    scratch <= rms_partition::arithmetic_cap,
                    scratch <= rms_partition::arithmetic_cap + rms_partition::shared_cap, step.limb_births);
        // The metadata-inclusive upper bounds each charge the same measured metadata maximum.
        // They are independent worst cases, so their sum is not a joint peak.
        const auto& bounds = sample.partition;
        std::printf("Q54 RMS SSA%u %s partition=inferred arithmetic_limb_peak_bytes=%zu hybrid_limb_peak_bytes=%zu "
                    "measured_nonlimb_peak_bytes=%zu arithmetic_upper_bytes=%zu hybrid_upper_bytes=%zu\n",
                    ssa, operation, bounds.arithmetic_limb_peak_bytes, bounds.hybrid_limb_peak_bytes,
                    step.rms_nonlimb_peak_bytes, bounds.arithmetic_upper_bytes, bounds.hybrid_upper_bytes);
    };
    report(7, "stock_evalmult", square_sample);
    report(56, "stock_evalmult", product_sample);
    report(56, "stock_drop", drop_sample);
    std::printf("Q54 RMS SSA56 tail0_birth=%llu tail0_death=%llu tail1_birth=%llu tail1_death=%llu "
                "publish_event=%llu ssa44_retire_after=%llu held_limbs=1172 transferred_limbs=96 "
                "published_live_limbs=1268 post_ssa44_live_limbs=1170\n",
                static_cast<unsigned long long>(tails[0]), static_cast<unsigned long long>(tail0_death),
                static_cast<unsigned long long>(tails[1]), static_cast<unsigned long long>(tail1_death),
                 static_cast<unsigned long long>(publish), static_cast<unsigned long long>(ssa44_end));
    require(std::fflush(stdout) == 0, "Q54 RMS allocation rows flush failed");
    check_q54_upstream_allocations(context, *params, tag, key, import_finished, upstream);
    keys.clear();
    const auto journal = alloc::rms_lifetimes();
    for (auto* row = journal.begin; row != journal.end; ++row)
        require(row->death > row->birth, "unretired Q54 RMS limb generation");
    alloc::seal(alloc::Arm::rms);
    alloc::require_retired(alloc::Arm::rms);
    alloc::disable();
    check_no_keys(context);
}
