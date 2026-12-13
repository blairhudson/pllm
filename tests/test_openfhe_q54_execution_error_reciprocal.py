from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
from fractions import Fraction as F
from math import ceil, gcd, isqrt, prod
from pickle import dumps
from random import Random
from threading import Event

import pytest

from examples.benchmarks import openfhe_q54_execution_error_reciprocal as bound
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters


@pytest.fixture(scope="module")
def replay():
    return bound.base.generated_replay()


def test_both_ordered_hybrid_digits_are_bounded():
    first, second = bound._digit_noise((27, 1))
    modulus_p = prod(bound.base.P_BASIS)
    max_prime = 2**43
    coeff_to_root_l2 = 39 * bound.base.N**2
    assert first == F(27 * prod(bound.U._Q24_MODULI) * max_prime**3 * coeff_to_root_l2, modulus_p)
    assert second == F(max_prime * coeff_to_root_l2, modulus_p)
    lift = 20 * bound.base.N * (1 + bound.base.S)
    assert bound._switch_l2() == (first + second + lift) / bound.base.D**2
    for wrong in ((27,), (1,), (28,), (1, 27), (27, 2)):
        with pytest.raises(ValueError, match="both ordered"):
            bound._digit_noise(wrong)


def test_q28_charges_all_42_physical_uses_and_refuses_missing_substep(replay):
    expected = [(104, 0), (106, 0), (107, 0), (109, 0), (109, 1), (109, 2), (109, 3)]
    routed = ((0, 8, 16, 24), (4, 20), (0, 16), (12,), (8,), (4,), (0,))
    for head in replay.heads:
        switches = bound._window_switches(head)
        assert [(site.site, site.substep) for site in switches] == expected
        assert tuple(tuple(sorted(site.offsets)) for site in switches) == routed
        assert {(site.rotation, site.key_index, site.towers, site.degree) for site in switches} == {(4, 625, 28, 2)}
    head = replay.heads[-1]
    nodes = tuple(replace(node, rotations=node.rotations[:-1]) if node.ssa == 109 else node
                  for node in head.reciprocal)
    stripped = replace(head, reciprocal=nodes)
    with pytest.raises(ValueError, match="physical switch order"):
        bound._window_switches(stripped)
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(replace(replay, heads=(*replay.heads[:-1], stripped)))


def test_two_separate_drops_and_overlapping_fork_owners(replay):
    for program in replay.programs:
        events = tuple(bound._allocation_events(program, True))
        by_id = {event.event: event for event in events}
        assert {i for i in (*range(103, 111), bound.W_FORK)
                if by_id[i].allocated != by_id[i].resident} == {110, bound.W_FORK}
        assert by_id[103].allocated == by_id[103].resident == 28
        assert by_id[109].chain_overlap == 28
        fork = by_id[bound.W_FORK]
        assert (fork.dependencies, fork.allocated, fork.resident) == ((103,), 28, 27)
        assert by_id[126].dependencies == (bound.W_FORK, 2)
        quote = bound._quote(events, bound.U.SCORE_TOWERS)
        # KV 43+24, sibling 43, SSA110/Q27, original W/Q28, and new W/Q28.
        assert quote.fork_towers == 43 + 24 + 43 + 27 + 28 + 28 == 193
        without_fork = tuple(event for event in events if event.event != bound.W_FORK)
        with pytest.raises(ValueError, match="retired allocation dependency"):
            bound._quote(without_fork, bound.U.SCORE_TOWERS)

    for early, delayed in bound._liveness(replay):
        assert [head.peak_towers for head in early] == [412, 389]
        assert [head.peak_with_chain_overlap for head in delayed] == [412, 389]
        assert [head.peak_values for head in delayed] == [12, 12]
        assert [head.window_towers for head in delayed] == [222, 199]
        assert [head.value_product_towers for head in delayed] == [184, 161]


def test_no_wrap_strict_boundary_and_invalid_radii_refuse(replay):
    floor = prod(bound.U._Q24_MODULI)
    scale = 2 * bound._COEFF_SCALE_LIMIT
    bound._centered(F(floor - 1, scale))
    with pytest.raises(ValueError, match="centered-wrap"):
        bound._centered(F(floor, scale))
    with pytest.raises(ValueError, match="centered-wrap"):
        bound.conditional_rows(replay, floor)
    for bad in (0.0, False, -1, float("nan"), "verified"):
        with pytest.raises(ValueError, match="exact nonnegative"):
            bound.conditional_rows(replay, bad)
        with pytest.raises(ValueError, match="exact SSA101"):
            bound.conditional_rows(replay, alignment_l2=bad)


def test_residual_bounds_and_adjacent_alignment_threshold(replay):
    upper = bound.base._ceil_units
    target, unit = bound.U.UPSTREAM_L2, bound.base.UNIT
    early = bound.conditional_rows(replay, delayed=False)
    delayed = bound.conditional_rows(replay)
    assert max(early) > max(delayed) > target
    assert upper(max(early)) == 40067369990
    assert list(map(upper, delayed)) == [
        430961114, 430961837, 430960163, 430959476, 2920551293, 2774062615,
    ]
    exact_align = bound.conditional_rows(replay, alignment_l2=0)
    assert upper(max(exact_align)) == 873121197
    alignment_cap = 3797876 * unit
    assert max(bound.conditional_rows(replay, alignment_l2=alignment_cap)) <= target
    assert max(bound.conditional_rows(replay, alignment_l2=alignment_cap + unit)) > target
    input_cap = 1228256 * unit
    assert max(bound.conditional_rows(replay, input_cap, alignment_l2=0)) <= target
    assert max(bound.conditional_rows(replay, input_cap + unit, alignment_l2=0)) > target


@pytest.mark.parametrize("h", (1, 2, 11, 96))
def test_directed_remainder_encloses_exact_odd_root_maximum(h):
    q = 97
    for limb in ((96, 43, 49, 2), (48, 49, 24, 73), (0, 0, 0, 0), (1, 0, 96, 0)):
        # X^4+1 odd-root max squared is A+sqrt(2)*abs(B). Compare
        # squared rational endpoints without floats or the Q50 routines.
        a, b, c, d = ((h * x + q // 2) % q - q // 2 for x in limb)
        constant = a*a + b*b + c*c + d*d
        cross = abs(a*b + b*c + c*d - a*d)
        lo, hi = bound._centered_remainder_bounds(limb, q, h, 4)
        low_gap = (lo * q)**2 - constant
        high_gap = (hi * q)**2 - constant
        assert low_gap <= 0 or low_gap**2 <= 2 * cross**2
        assert high_gap >= 0 and high_gap**2 >= 2 * cross**2
        assert hi - lo < F(1, 10**12)


def test_no_false_pass_for_ambiguous_or_out_of_cap_remainder():
    lo, hi = bound._centered_remainder_bounds((48, 0, 0, 0), 97, 1, 4)
    assert lo < F(48, 97) < hi
    assert bound.directed.classify(lo, hi, F(48, 97)) == "unresolved refusal"
    assert bound.directed.classify(lo, hi, F(47, 97)) == "definite rejection"
    assert bound.directed.classify(lo, hi, F(49, 97)) == "fit"
    for limb in ((97, 0, 0, 0), (-1, 0, 0, 0), (True, 0, 0, 0)):
        with pytest.raises(ValueError, match="noncanonical"):
            bound._centered_remainder_bounds(limb, 97, 1, 4)
    for limb, modulus, h in (((0,) * 3, 97, 1), ((0,) * 4, 98, 1), ((0,) * 4, 97, False)):
        with pytest.raises(ValueError, match="metadata or limb extent"):
            bound._centered_remainder_bounds(limb, modulus, h, 4)
    with pytest.raises(ArithmeticError, match="twiddle straddles"):
        bound.directed.floor_cell((bound.directed.INTERVAL - 1, bound.directed.INTERVAL))


def test_cached_directed_plan_cannot_turn_dense_rejection_into_fit():
    size = bound.base.N
    profile = bound._remainder_profile(32)
    q, h = profile.basis[28], profile.h
    word = (q // 2) * pow(h, -1, q) % q
    limb = [0] + [word] * (size - 1)
    plan = bound._directed_plan(size)
    order, stages, _ = plan
    with pytest.raises(TypeError):
        order[:] = [0] * size
    with pytest.raises(TypeError):
        stages[:] = []
    with pytest.raises(TypeError):
        stages[-1][0] = (0, 0)
    with pytest.raises(TypeError):
        stages[-1][0][0] = 0
    lo, hi = bound._centered_remainder_bounds(limb, q, h, size)
    assert bound._directed_plan(size) is plan
    assert bound.directed.classify(lo, hi, 500) == "definite rejection"
    assert 41721 < lo <= hi < 41722


def test_inverse_odd_ntt_matches_literal_evaluation_order():
    prime, root = 97, 8  # 8**8 == -1 mod 97.
    polynomial = (3, -4, 5, -6, 7, -8, 9, -10)
    odds = (1, 9, 5, 13, 3, 11, 7, 15)
    words = tuple(sum(c * pow(root, i * odd, prime) for i, c in enumerate(polynomial)) % prime for odd in odds)
    expected = [c % prime for c in polynomial]
    assert bound._inverse_odd_ntt(words, prime, root) == expected
    natural = tuple(words[odds.index(odd)] for odd in sorted(odds))
    assert bound._inverse_odd_ntt(natural, prime, root) != expected
    assert bound._inverse_odd_ntt(words, prime, pow(root, -1, prime)) != expected
    assert bound._odd_ntt(polynomial, prime, root) == words


@pytest.mark.parametrize("schedule", (
    (101, 102, 103),
    (75, 89, 101, 102, 103),
    (73, 75, 89, 101, 102, 103),
))
def test_full_degree_dense_linkage_and_local_budget(replay, monkeypatch, schedule):
    size = bound.base.N
    check = bound.SyntheticRemainderCheck(replay, 500, pinned=True, site_schedule=schedule)
    reference = bound._centered_remainder_bounds
    q31, q29, h = 4398120173569, 4398128037889, 4398126361939
    q35 = 4398096580609
    early_params = {75: (4398136688641, 4398131410841), 89: (4398129872897, 4398128946798)}
    checked = []
    linked = ()
    retained73 = []

    def inspect(limb, q, multiplier, extent):
        nonlocal linked, retained73
        ordinal, index = divmod(len(checked), len(schedule))
        consumer = schedule[index]
        assert extent == size
        if consumer == 73:
            assert (q, multiplier) == (q35, 1)
            q34 = early_params[75][0]
            rng_y = Random(54 + 6 * 75 + ordinal)
            rng_r = Random(54 + 6 * 73 + ordinal)
            x = [q35 * rng_y.randrange(q34) + rng_r.randrange(q35) - q35 // 2 for _ in range(size)]
            assert limb == [word % q35 for word in x]
            centered = [word - q35 if word > q35 // 2 else word for word in limb]
            retained73 = [(word - r) // q35 % q34 for word, r in zip(x, centered, strict=True)]
        elif consumer in early_params:
            assert (q, multiplier) == early_params[consumer]
            rng = Random(54 + 6 * consumer + ordinal)
            assert limb == [rng.randrange(q) for _ in range(size)]
            if consumer == 75 and 73 in schedule:
                assert limb == retained73
        elif consumer == 101:
            rng = Random(54 + ordinal)
            x = [rng.randrange(q31 * q29) for _ in range(size)]
            linked = ([word % q31 for word in x], [rng.randrange(q29) for _ in range(size)],
                       [(word - ((word + q31 // 2) % q31 - q31 // 2)) // q31 % q29 for word in x])
        if consumer >= 101:
            assert (q, multiplier) == ((q31, 1), (q29, 1), (q29, h))[consumer - 101]
            assert limb == linked[consumer - 101]
        result = reference(limb, q, multiplier, extent)
        checked.append(result[1])
        return result

    monkeypatch.setattr(bound, "_centered_remainder_bounds", inspect)

    def no_rows(*args):
        pytest.fail("local synthetic remainders do not qualify residual rows")

    monkeypatch.setattr(bound, "_rows", no_rows)
    owners = []
    for index, sample in enumerate(check.samples()):
        owners.append(sample.owner)
        assert sample.site.component == 1
        consumer = schedule[index % len(schedule)]
        if consumer == 73:
            assert (sample.site.cut.ssa, sample.site.cut.towers, sample.site.limb, sample.site.degree,
                    sample.site.level, sample.site.consumer) == (73, 34, 34, 2, 19, 73)
        elif consumer in early_params:
            source, towers, target = (73, 34, 33) if consumer == 75 else (85, 32, 31)
            assert (sample.site.cut.ssa, sample.site.cut.towers, sample.site.limb, sample.site.degree,
                    sample.site.level, sample.site.consumer) == (source, towers, target, 1, 54 - towers, consumer)
        check.observe(sample)
    results = check.finish()
    assert len(results) == len(checked) == 6 * len(schedule)
    assert tuple(result.root_upper for result in results) == tuple(checked)
    assert len({*owners}) == 6 * (len(schedule) - 1 - (73 in schedule))
    assert all(owners[i - 2] is owners[i] and owners[i - 1] is not owners[i]
               for i in range(len(schedule) - 1, len(results), len(schedule)))
    if 73 in schedule:
        assert all(owners[i] is owners[i + 1] and owners[i] is not owners[i + 2]
                   for i in range(0, len(results), len(schedule)))
    assert tuple(ceil(item.root_upper * 100_000) for item in results[len(schedule) - 3:len(schedule)]) == (
        34749721, 36642435, 36716512)
    public = parameters.public_profile()
    for index, result in enumerate(results):
        ordinal, site = divmod(index, len(schedule))
        consumer = schedule[site]
        if consumer == 73:
            operation, output, drift = "SSA73 plaintext product", 34, public.product_drift(35)
        elif consumer in early_params:
            source, output = (34, 33) if consumer == 75 else (32, 31)
            drift = public.alignment_drift(source, output, early_params[consumer][1])
            operation = f"SSA{consumer} alignment"
        else:
            late = consumer - 101
            operation = bound._REMAINDER_OPERATIONS[late]
            output = (30, 28, 28)[late]
            drift = (public.product_drift(31), public.product_drift(29), public.alignment_drift(30, 28, h))[late]
        assert (result.prefix, result.head, result.operation) == (4 + ordinal // 2, ordinal % 2, operation)
        assert result.rounding_sup == (F(size, 2) + 4096 * checked[index]) / public.scale(output)
        assert result.gain_drift == drift
    results[0].root_upper._numerator = 0
    assert check._site_caps[0] == checked[0] and check._site_caps[0] > 0
    with pytest.raises(ValueError, match="spent"):
        check.finish()


@pytest.mark.parametrize("defect", ("swapped", "stale", "owner", "level", "root", "role", "words", "replay"))
def test_three_site_binds_order_owner_and_metadata(replay, defect):
    def issued():
        check = bound.SyntheticRemainderCheck(replay, 500, size=32, pinned=True, three_site=True)
        return check, iter(check.samples())

    check, samples = issued()
    first, second, retained = (next(samples) for _ in range(3))
    assert [(s.site.cut.ssa, s.site.level, s.site.limb, s.site.degree) for s in (first, second, retained)] == [
        (101, 23, 30, 2), (102, 25, 28, 2), (101, 24, 28, 1),
    ]
    check.observe(first)
    if defect == "swapped":
        bad = retained
    elif defect == "stale":
        _, other = issued()
        next(other)
        bad = next(other)
    elif defect == "owner":
        bad = replace(second, owner=first.owner)
    elif defect == "level":
        bad = replace(second, site=replace(second.site, level=24))
    elif defect == "root":
        profile = second.site.profile
        public = profile.public
        modulus, root = public.q[28]
        changed = public._replace(q=(*public.q[:28], (modulus, pow(root, -1, modulus)), *public.q[29:]))
        bad = replace(second, site=replace(second.site, profile=replace(profile, public=changed)))
    elif defect == "role":
        bad = replace(second, site=replace(second.site, operation="alignment"))
    elif defect == "words":
        bad = replace(second, words=retained.words)
    else:
        bad = first
    with pytest.raises(ValueError, match="metadata differs|evaluation words differ"):
        check.observe(bad)
    with pytest.raises(ValueError, match="spent"):
        check.observe(second)


@pytest.mark.parametrize("operation", (
    *bound._REMAINDER_OPERATIONS, "SSA73 plaintext product", "SSA75 alignment", "SSA89 alignment",
))
def test_ordered_concentrated_remainder_refuses_each_site(replay, operation, monkeypatch):
    schedule = (101, 102, 103) if operation in bound._REMAINDER_OPERATIONS else (73, 75, 89, 101, 102, 103)
    check = bound.SyntheticRemainderCheck(replay, 500, pinned=True, site_schedule=schedule,
                                          concentrated=operation)
    reference = bound._centered_remainder_bounds
    observed = []

    def capture(*args):
        result = reference(*args)
        observed.append(result)
        return result

    monkeypatch.setattr(bound, "_centered_remainder_bounds", capture)
    for sample in check.samples():
        if sample.site.operation == operation:
            with pytest.raises(ValueError, match="definite rejection"):
                check.observe(sample)
            break
        check.observe(sample)
    lower, upper = observed[-1]
    assert F(65535, 100) < lower <= upper < F(65537, 100)
    with pytest.raises(ValueError, match="spent"):
        check.finish()


def test_three_site_mode_cannot_switch_to_legacy_words_during_observe(replay):
    class SwitchOnce:
        armed = False

        def __bool__(self):
            if self.armed:
                self.armed = False
                return False
            return True

    mode = SwitchOnce()
    with pytest.raises(TypeError, match="three_site must be a bool"):
        check = bound.SyntheticRemainderCheck(replay, 500, pinned=True, three_site=mode, size=32)
        for sample in check.samples():
            if sample.site.operation == "alignment":
                sample = replace(sample, words=bound._fixture_words(sample.site))
                mode.armed = True
            check.observe(sample)
        check.finish()


def test_three_site_mode_cannot_switch_to_legacy_rows_at_finish(replay):
    mode = [True]
    with pytest.raises(TypeError, match="three_site must be a bool"):
        check = bound.SyntheticRemainderCheck(replay, 500, pinned=True, three_site=mode, size=32)
        for sample in check.samples():
            check.observe(sample)
        mode.clear()
        check.finish()


@pytest.mark.parametrize("consumer", (75, 89))
@pytest.mark.parametrize("defect", ("crossed head", "epoch", "source", "limb", "gain", "order", "replay", "words"))
def test_early_sites_bind_generated_owner_and_burn_on_failure(replay, consumer, defect):
    def issued():
        check = bound.SyntheticRemainderCheck(replay, 500, size=32, pinned=True,
                                              site_schedule=(75, 89, 101, 102, 103))
        return check, tuple(check.samples())

    check, samples = issued()
    index = (75, 89).index(consumer)
    for sample in samples[:index]:
        check.observe(sample)
    sample = samples[index]
    site = sample.site
    if defect == "crossed head":
        bad = samples[index + 5]
        assert bad.epoch is sample.epoch and bad.owner is not sample.owner
    elif defect == "epoch":
        _, other = issued()
        bad = replace(sample, epoch=other[index].epoch)
    elif defect == "source":
        bad = replace(sample, site=replace(site, cut=replace(site.cut, ssa=site.cut.ssa + 1)))
    elif defect == "limb":
        bad = replace(sample, site=replace(site, limb=site.limb - 1))
    elif defect == "gain":
        bad = replace(sample, site=replace(site, alignment_scalar=site.multiplier + 1))
    elif defect == "order":
        bad = samples[index + 1]
    elif defect == "replay":
        check.observe(sample)
        bad = sample
    else:
        bad = replace(sample, words=(*sample.words[1:], sample.words[0]))
    with pytest.raises(ValueError, match="metadata differs|evaluation words differ"):
        check.observe(bad)
    with pytest.raises(ValueError, match="spent"):
        check.observe(sample)
    with pytest.raises(ValueError, match="spent"):
        check.finish()
    with pytest.raises(ValueError, match="spent"):
        check.samples()


@pytest.mark.parametrize("defect", ("reversed", "replay", "foreign product words", "foreign retained words",
                                    "product as retained", "wrong epoch"))
def test_ssa73_retained_link_substitutions_burn_sequence(replay, defect):
    def issued():
        check = bound.SyntheticRemainderCheck(replay, 500, size=32, pinned=True,
                                              site_schedule=(73, 75, 89, 101, 102, 103))
        return check, tuple(check.samples())

    check, samples = issued()
    product, retained = samples[:2]
    assert product.owner is retained.owner and product.epoch is retained.epoch
    if defect == "reversed":
        bad = retained
    elif defect == "foreign product words":
        bad = replace(product, words=samples[6].words)
    else:
        check.observe(product)
        if defect == "replay":
            bad = product
        elif defect == "foreign retained words":
            bad = replace(retained, words=samples[7].words)
        elif defect == "product as retained":
            q34 = retained.site.modulus
            bad = replace(retained, words=tuple(word % q34 for word in product.words))
        else:
            _, foreign = issued()
            bad = replace(retained, epoch=foreign[1].epoch)
    with pytest.raises(ValueError, match="metadata differs|evaluation words differ"):
        check.observe(bad)
    with pytest.raises(ValueError, match="spent"):
        check.observe(retained)
    with pytest.raises(ValueError, match="spent"):
        check.finish()


@pytest.mark.parametrize("operation", ("SSA73 plaintext product", "SSA75 alignment", "SSA89 alignment"))
def test_early_concentration_changes_only_the_target_fixture(replay, operation):
    def words(concentrated):
        check = bound.SyntheticRemainderCheck(replay, 500, size=32, pinned=True,
                                              site_schedule=(73, 75, 89, 101, 102, 103),
                                              concentrated=concentrated)
        return {sample.site.operation: sample.words for sample in check.samples() if sample.site.cut.head == 0
                and sample.site.cut.phase.prefix == 4}

    dense, concentrated = words(None), words(operation)
    assert {site for site, opening in dense.items() if opening != concentrated[site]} == {operation}


def test_remainder_checker_refuses_nonexact_modes_without_invoking_them(replay):
    class HostileBool:
        def __bool__(self):
            pytest.fail("truth-tested a caller-owned mode")

    class HostileStr(str):
        def __eq__(self, other):
            pytest.fail("compared a caller-owned mode")

    class HostileTuple(tuple):
        def __iter__(self):
            pytest.fail("iterated a caller-owned schedule")

    class HostileInt(int):
        def __eq__(self, other):
            pytest.fail("compared a caller-owned site")

    for pinned in (HostileBool(), 1):
        with pytest.raises(TypeError, match="pinned must be a bool"):
            bound.SyntheticRemainderCheck(replay, 500, pinned=pinned, size=32)
    with pytest.raises(TypeError, match="three_site must be a bool"):
        bound.SyntheticRemainderCheck(replay, 500, pinned=True, three_site=HostileBool(), size=32)
    for concentrated in (HostileStr("alignment"), HostileBool()):
        with pytest.raises(TypeError, match="concentrated must be a str or None"):
            bound.SyntheticRemainderCheck(replay, 500, pinned=True, three_site=True,
                                          concentrated=concentrated, size=32)
    with pytest.raises(ValueError, match="requires pinned"):
        bound.SyntheticRemainderCheck(replay, 500, three_site=True, size=32)
    for schedule in ([75, 89, 101, 102, 103], HostileTuple((101, 102, 103)), (HostileInt(101), 102, 103)):
        with pytest.raises(TypeError, match="site_schedule"):
            bound.SyntheticRemainderCheck(replay, 500, pinned=True, site_schedule=schedule, size=32)
    for options in (
        dict(pinned=True, site_schedule=(89, 75, 101, 102, 103)),
        dict(pinned=True, site_schedule=(75, 75, 101, 102, 103)),
        dict(site_schedule=(75, 89, 101, 102, 103)),
        dict(pinned=True, three_site=True, site_schedule=(75, 89, 101, 102, 103)),
    ):
        with pytest.raises(ValueError, match="site schedule"):
            bound.SyntheticRemainderCheck(replay, 500, size=32, **options)
    for three_site, concentrated in ((True, "unknown"), (False, "alignment")):
        with pytest.raises(ValueError, match="unknown concentrated"):
            bound.SyntheticRemainderCheck(replay, 500, pinned=True, three_site=three_site,
                                          concentrated=concentrated, size=32)


@pytest.mark.parametrize("pinned", [False, True])
def test_full_degree_synthetic_remainders_match_every_independent_centered_word(replay, monkeypatch, pinned):
    reference = bound._centered_remainder_bounds
    seen = []

    def check_words(limb, q, h, size):
        ordinal = len(seen)
        prefix, head = 4 + ordinal // 2, ordinal % 2
        expected = {0: prefix * (q // 100) + head, size // 16: -(q // 50), 3 * size // 16: q // 70}
        for i, word in enumerate(limb):
            assert (h * word + q // 2) % q - q // 2 == expected.get(i, 0)
        result = reference(limb, q, h, size)
        seen.append(result[1])
        return result

    monkeypatch.setattr(bound, "_centered_remainder_bounds", check_words)
    check = bound.SyntheticRemainderCheck(replay, 500, pinned=pinned)
    for sample in check.samples():
        check.observe(sample)
    cap, rows = check.finish()
    assert len(seen) == 6 and cap == max(seen)
    assert F(8, 100) < cap < F(95, 1000)
    assert rows == bound.centered_sensitivity_rows(replay, cap)
    assert max(rows) < bound.U.UPSTREAM_L2
    with pytest.raises(ValueError, match="spent"):
        check.finish()


def test_public_basis_scales_and_scalar_match_independent_arithmetic():
    public = parameters.public_profile()
    q29, root = public.q[28]
    assert (q29, root) == (4398128037889, 30665003)
    # Independent exhaustive trial division and root-orbit minimum.
    assert all(q29 % divisor for divisor in range(3, isqrt(q29) + 1, 2))
    assert min(pow(root, odd, q29) for odd in range(1, 2**18, 2)) == root
    assert pow(root, 2**17, q29) == q29 - 1
    assert gcd(pow(7, (q29 - 1) // 2, q29) - 1, q29) == 1
    assert gcd(pow(7, (q29 - 1) // 13, q29) - 1, q29) == 1

    scales = {54: float(public.q[-1][0])}
    for n in range(54, 20, -1):
        scales[n - 1] = scales[n] * scales[n] / public.q[n - 1][0]
    assert scales[24].hex() == "0x1.0002d99f18ca4p+42"
    assert scales[23].hex() == "0x1.0002d23e318afp+42"
    assert all(public.scale(n) == value for n, value in scales.items())
    assert min(scales.values()) == 4398052278410.547
    assert max(scales.values()) == 4398245725835.669
    for n, m, expected in ((30, 28, 4398126361939), (27, 24, 4398132405201), (23, 22, 4398235842758)):
        multiplier = (scales[m + 1] * scales[m + 1]) / scales[n] / scales[n]
        h = int(multiplier * scales[n] + 0.5)
        assert public.scalar(n, m) == h == expected
        assert public.alignment_drift(n, m, h) == F(scales[n]) * h / (public.q[m][0] * F(scales[m])) - 1
    assert -F(452, 10**16) < public.alignment_drift(30, 28, public.scalar(30, 28)) < -F(451, 10**16)
    products = [F(scales[n])**2 / (public.q[n - 1][0] * F(scales[n - 1])) - 1 for n in range(21, 55)]
    assert products == [public.product_drift(n) for n in range(21, 55)]
    assert F(1942, 10**19) < max(map(abs, products)) < F(1943, 10**19)
    alignments = []
    for n in range(21, 55):
        for m in range(20, n):
            a, b = scales[n], scales[m + 1]
            h = int((b * b / a / a) * a + 0.5)
            drift = F(a) * h / (public.q[m][0] * F(scales[m])) - 1
            assert public.alignment_drift(n, m, h) == drift
            alignments.append(abs(drift))
    assert F(1137, 10**16) < max(alignments) < F(1138, 10**16)


def test_gain_predicate_checks_both_signs_at_exact_cross_product_boundary():
    rhs = 500_000_000_000
    for direction in (-1, 1):
        assert parameters._gain_drift(rhs + direction, rhs) == F(direction, rhs)
        with pytest.raises(ValueError, match="gain drift exceeds"):
            parameters._gain_drift(rhs + direction * (1 + F(1, rhs)), rhs)


def test_public_pins_reject_wrong_order_root_bits_and_scalar_without_sharing_mutable_values(replay):
    public = parameters.public_profile()
    q29, root = public.q[28]
    for changed, message in (
        (public._replace(q=(public.q[1], public.q[0], *public.q[2:])), "ordered basis"),
        (public._replace(p=public.p[::-1]), "ordered basis"),
        (public._replace(q=(*public.q[:28], (q29, root + 1), *public.q[29:])), "root digest"),
        (public._replace(scale_bits=(public.scale_bits[0] ^ 1, *public.scale_bits[1:])), "scale bits"),
    ):
        with pytest.raises(ValueError, match=message):
            parameters.check_profile(changed)
    with pytest.raises(ValueError, match="wrong public alignment scalar"):
        public.alignment_drift(30, 28, public.scalar(30, 28) + 1)
    scale = public.scale(30)
    scale._numerator = 0
    drift = public.alignment_drift(30, 28, public.scalar(30, 28))
    drift._numerator = 0
    with pytest.raises(AttributeError):
        public.q = ()
    with pytest.raises(TypeError):
        public.q[28][1] = 1
    assert public.scale(30) > 2**41
    assert public.alignment_drift(30, 28, public.scalar(30, 28)) < 0
    check = bound.SyntheticRemainderCheck(replay, 500, size=32, pinned=True)
    first = next(check.samples())
    changed = replace(first, site=replace(first.site, profile=replace(first.site.profile, h=1)))
    with pytest.raises(ValueError, match="metadata differs"):
        check.observe(changed)


def test_synthetic_remainders_reject_owner_epoch_order_metadata_and_word_mutations(replay, monkeypatch):
    def fail(*args):
        pytest.fail("arithmetic began before the cut was bound")

    monkeypatch.setattr(bound, "_inverse_odd_ntt", fail)
    for spec in ("owner", "epoch", "order", "level", "limb", "component", "consumer", "layout",
                 "phase", "ssa", "basis", "root", "scale", "h", "noncanonical", "retagged words", "extent"):
        check = bound.SyntheticRemainderCheck(replay, 500, size=32)
        first, second, *_ = check.samples()
        site = first.site
        profile = site.profile
        changed = {
            "owner": replace(first, owner=second.owner),
            "epoch": replace(first, epoch=object()),
            "order": second,
            "level": replace(first, site=replace(site, level=25)),
            "limb": replace(first, site=replace(site, limb=29)),
            "component": replace(first, site=replace(site, component=0)),
            "consumer": replace(first, site=replace(site, consumer=104)),
            "layout": replace(first, site=replace(site, layout="natural")),
            "phase": replace(first, site=replace(site, cut=replace(site.cut, phase=replace(site.cut.phase, source="wrong")))),
            "ssa": replace(first, site=replace(site, cut=replace(site.cut, ssa=102))),
            "basis": replace(first, site=replace(site, profile=replace(profile, basis=profile.basis[::-1]))),
            "root": replace(first, site=replace(site, profile=replace(profile, root=1))),
            "scale": replace(first, site=replace(site, profile=replace(profile, a30=profile.a30 + 1))),
            "h": replace(first, site=replace(site, profile=replace(profile, h=profile.h + 1))),
            "noncanonical": replace(first, words=(profile.basis[28], *first.words[1:])),
            "retagged words": replace(first, words=second.words),
            "extent": replace(first, words=first.words[:-1]),
        }[spec]
        with pytest.raises(ValueError, match="differs|words differ"):
            check.observe(changed)
        with pytest.raises(ValueError, match="spent"):
            check.observe(first)


def test_synthetic_remainders_burn_on_replay_premature_finish_and_failure(replay, monkeypatch):
    def fail(*args):
        pytest.fail("rows used before all six cuts completed")

    monkeypatch.setattr(bound, "_rows", fail)
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    first, second, *_ = check.samples()
    with pytest.raises(ValueError, match="already issued"):
        check.samples()
    check.observe(first)
    with pytest.raises(ValueError, match="order"):
        check.observe(first)
    with pytest.raises(ValueError, match="spent"):
        check.observe(second)
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    first = next(check.samples())
    with pytest.raises(ValueError, match="incomplete"):
        check.finish()
    with pytest.raises(ValueError, match="spent"):
        check.observe(first)
    check = bound.SyntheticRemainderCheck(replay, 0, size=32)
    first = next(check.samples())
    with pytest.raises(ValueError, match="definite rejection"):
        check.observe(first)
    with pytest.raises(ValueError, match="spent"):
        check.observe(first)
    check = bound.SyntheticRemainderCheck(replay, F(8, 100), size=32)
    samples = list(check.samples())
    for sample in samples[:4]:
        check.observe(sample)
    with pytest.raises(ValueError, match="definite rejection"):
        check.observe(samples[4])
    with pytest.raises(ValueError, match="spent"):
        check.finish()
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    first = next(check.samples())

    def interrupted(*args):
        raise RuntimeError("injected inverse NTT failure")

    monkeypatch.setattr(bound, "_inverse_odd_ntt", interrupted)
    with pytest.raises(RuntimeError, match="injected"):
        check.observe(first)
    with pytest.raises(ValueError, match="spent"):
        check.observe(first)


@pytest.mark.parametrize("duplicate", [copy, deepcopy, dumps])
def test_synthetic_remainders_refuse_duplication_throughout_lifecycle(replay, duplicate):
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    with pytest.raises(TypeError, match="synthetic q29 sequence"):
        duplicate(check)
    first = next(check.samples())
    with pytest.raises(TypeError, match="synthetic q29 sequence"):
        duplicate(check)
    with pytest.raises(TypeError, match="reinitialize"):
        check.__init__(replay, 500, size=32)
    with pytest.raises(ValueError, match="owner"):
        check.observe(replace(first, owner=object()))
    with pytest.raises(TypeError, match="reinitialize"):
        check.__init__(replay, 500, size=32)
    with pytest.raises(ValueError, match="spent"):
        check.observe(first)
    with pytest.raises(TypeError, match="synthetic q29 sequence"):
        duplicate(check)


def test_finished_q29_cap_detached_and_cannot_be_republished(replay):
    def ready():
        check = bound.SyntheticRemainderCheck(replay, 500, size=32)
        for sample in check.samples():
            check.observe(sample)
        return check

    check, independent = ready(), ready()
    with pytest.raises(TypeError, match="cannot copy"):
        copy(check)
    cap, rows = check.finish()
    original = F(cap.numerator, cap.denominator)
    assert original > F(8, 100)
    cap._numerator, cap._denominator = 0, 1
    assert check._cap == original
    later, later_rows = independent.finish()
    assert later == original and later is not cap and rows == later_rows
    with pytest.raises(ValueError, match="spent"):
        check.finish()
    with pytest.raises(TypeError, match="reinitialize"):
        check.__init__(replay, 500, size=32)


@pytest.mark.parametrize("competing", ("observe", "finish"))
@pytest.mark.parametrize("threaded", (False, True))
def test_overlapping_q29_observation_burns_without_resurrection(replay, monkeypatch, competing, threaded):
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    first, second, *_ = check.samples()
    reference = bound._inverse_odd_ntt
    entered, release = Event(), Event()

    def compete():
        with pytest.raises(ValueError, match="spent"):
            if competing == "finish":
                check.finish()
            else:
                check.observe(first)

    def interrupt(*args):
        if threaded:
            entered.set()
            assert release.wait(5)
        else:
            compete()
        return reference(*args)

    monkeypatch.setattr(bound, "_inverse_odd_ntt", interrupt)
    if threaded:
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(check.observe, first)
            try:
                assert entered.wait(5)
                pool.submit(compete).result(timeout=5)
            finally:
                release.set()
            with pytest.raises(ValueError, match="spent"):
                running.result(timeout=5)
    else:
        with pytest.raises(ValueError, match="spent"):
            check.observe(first)
    with pytest.raises(ValueError, match="spent"):
        check.observe(second)
    with pytest.raises(ValueError, match="spent"):
        check.finish()


@pytest.mark.parametrize("threaded", (False, True))
def test_competing_q29_finish_cannot_republish_rows(replay, monkeypatch, threaded):
    check = bound.SyntheticRemainderCheck(replay, 500, size=32)
    samples = tuple(check.samples())
    for sample in samples:
        check.observe(sample)
    reference = bound._rows
    entered, release = Event(), Event()
    published = []

    def compete():
        with pytest.raises(ValueError, match="spent"):
            check.finish()
        with pytest.raises(ValueError, match="spent"):
            check.observe(samples[-1])

    def propagate(*args):
        if threaded:
            entered.set()
            assert release.wait(5)
        else:
            compete()
        rows = reference(*args)
        published.append(rows)
        return rows

    monkeypatch.setattr(bound, "_rows", propagate)
    if threaded:
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = pool.submit(check.finish)
            try:
                assert entered.wait(5)
                pool.submit(compete).result(timeout=5)
            finally:
                release.set()
            cap, rows = running.result(timeout=5)
    else:
        cap, rows = check.finish()
    assert cap > 0 and published == [rows]
    compete()


def test_centered_sup_charged_once_on_w_and_eightfold_on_window(replay, monkeypatch):
    head = replay.heads[-1]
    reference = bound.base._rescale
    charges = []

    def capture(clear, radius, *args):
        charges.append(radius)
        return reference(clear, radius, *args)

    monkeypatch.setattr(bound.base, "_rescale", capture)
    bound._head_radii(head, 0, 0, True, 0)
    before = charges[:2]
    charges.clear()
    sup = bound._centered_alignment_sup(500)
    assert sup == (65536 + 4096 * 500) / bound.base.D
    bound._head_radii(head, 0, 0, True, 0, sup)
    expected = sup * head.weight_inputs[1]
    assert charges[0] - before[0] == expected
    assert charges[1] - before[1] == 8 * expected


def test_explicit_bound_inputs_refuse_invalid_coverage_before_propagation(replay, monkeypatch):
    entries = tuple((cut, 0) for cut in bound.base.source_cut_sites(replay))
    (v, _), (left, _), (right, _), *rest = entries

    def fail(*args):
        pytest.fail("propagation started before validating all input cuts")

    monkeypatch.setattr(bound, "_head_radii", fail)
    for candidate, reason in (
        (entries[:-1], "missing"),
        ((*entries, entries[-1]), "duplicate"),
        (((replace(v, head=0), 0), *entries[1:]), "mismatched"),
        ((entries[0], (replace(left, digest=right.digest), 0), *entries[2:]), "mismatched"),
        ((entries[0], (replace(left, head=1), 0), *entries[2:]), "mismatched"),
        ((entries[0], (replace(left, towers=28), 0), *entries[2:]), "mismatched"),
        ((entries[0], (replace(left, phase=replace(left.phase, source="0" * 64)), 0), *entries[2:]), "mismatched"),
    ):
        with pytest.raises(ValueError, match=f"{reason} generated input cut"):
            bound.conditional_rows(replay, input_radii=candidate)
    for radius in (False, 0.0, "verified", F(-1, 1000)):
        with pytest.raises(ValueError, match="exact nonnegative"):
            bound.centered_sensitivity_rows(replay, 500, input_radii=(*entries[:-1], (entries[-1][0], radius)))
    forged_head = replace(replay.heads[0], input_cuts=(v, right, left))
    forged = replace(replay, heads=(forged_head, *replay.heads[1:]))
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(forged, input_radii=((v, 0), (right, 0), (left, 0), *rest))


def test_explicit_input_radii_are_snapshotted_and_v_is_reused(monkeypatch):
    replay = bound.base.generated_replay()
    sites = bound.base.source_cut_sites(replay)
    entries = [(cut, F(1, 10**7) if cut is sites[0] else 0) for cut in sites]
    rows = bound.conditional_rows(replay, input_radii=entries)
    ref = bound.base._context
    consumed_v = []

    def capture(head, radii):
        consumed_v.append(radii[0])
        if len(consumed_v) == 1:
            entries.clear()
            object.__setattr__(sites[0], "digest", "mutated caller cut")
        return ref(head, radii)

    monkeypatch.setattr(bound.base, "_context", capture)
    assert bound.conditional_rows(replay, input_radii=entries) == rows
    assert consumed_v == [F(1, 10**7)] * 2 + [0] * 4
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(replay, input_radii=entries)


def test_independent_left_and_right_input_costs(replay, monkeypatch):
    head = replay.heads[-1]
    left, right = head.weight_inputs
    radius = F(1, 10**7)
    before, _ = bound._head_radii(head, 0, 0, True, 0)
    from_left, _ = bound._head_radii(head, radius, 0, True, 0)
    from_right, _ = bound._head_radii(head, 0, radius, True, 0)
    gain = 1 + bound.base.DRIFT
    assert from_left - before == gain**2 * right * radius
    assert from_right - before == gain**2 * left * radius
    sites = bound.base.source_cut_sites(replay)
    costs = [bound.centered_sensitivity_rows(
        replay, 500, input_radii=((cut, radius if cut == target else 0) for cut in sites),
    ) for target in head.input_cuts[1:]]
    baseline = bound.centered_sensitivity_rows(replay, 500)
    assert costs[0][:5] == costs[1][:5] == baseline[:5]
    assert costs[0][-1] != costs[1][-1]
    assert all(rows[-1] > baseline[-1] for rows in costs)
    assert bound.centered_sensitivity_rows(replay, 500, radius) == bound.centered_sensitivity_rows(
        replay, 500, input_radii=((cut, radius) for cut in reversed(sites)),
    )


def test_centered_sensitivity_adjacent_thresholds_and_generic_refusal(replay):
    target, unit = bound.U.UPSTREAM_L2, bound.base.UNIT
    assert max(bound.conditional_rows(replay)) > target
    at = bound.centered_sensitivity_rows(replay, 2148)
    over = bound.centered_sensitivity_rows(replay, 2149)
    assert max(at) <= target < max(over)
    assert list(map(bound.base._ceil_units, at)) == [
        404593430, 404594153, 404592479, 404591791, 999981912, 950559065,
    ]
    assert bound.base._ceil_units(max(over)) == 1000040562
    cap = 1226904 * unit
    assert max(bound.centered_sensitivity_rows(replay, 500, cap)) <= target
    assert max(bound.centered_sensitivity_rows(replay, 500, cap + unit)) > target
    for invalid in (True, 500.0, -1, 65537):
        with pytest.raises(ValueError, match="centered component-one"):
            bound.centered_sensitivity_rows(replay, invalid)


def test_caller_weight_fraction_mutation_cannot_turn_generic_rejection_into_fit():
    caller = bound.base.generated_replay()
    for head in caller.heads:
        head.weight_inputs[1]._numerator = 0
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(caller)
    fresh = bound.base.generated_replay()
    assert bound.base._ceil_units(max(bound.conditional_rows(fresh))) == 2920551293


def test_iterator_exhaustion_cannot_reduce_already_bound_fraction_claims(replay):
    radius = F(1226905, 10**12)

    def claims():
        for cut in bound.base.source_cut_sites(replay):
            yield cut, radius
        radius._numerator = 0

    expected = bound.centered_sensitivity_rows(replay, 500, radius)
    actual = bound.centered_sensitivity_rows(replay, 500, input_radii=claims())
    assert actual == expected and max(actual) > bound.U.UPSTREAM_L2
    assert bound.base._ceil_units(max(actual)) == 1000000032


@pytest.mark.parametrize("centered", (False, True))
def test_explicit_claim_iterator_cannot_change_other_scalar_assumptions(replay, centered):
    scalar = F(2149) if centered else bound.base._round_l2()

    def claims():
        for cut in bound.base.source_cut_sites(replay):
            yield cut, 0
        scalar._numerator = 0

    if centered:
        expected = bound.centered_sensitivity_rows(replay, scalar)
        actual = bound.centered_sensitivity_rows(replay, scalar, input_radii=claims())
    else:
        expected = bound.conditional_rows(replay, alignment_l2=scalar)
        actual = bound.conditional_rows(replay, alignment_l2=scalar, input_radii=claims())
    assert actual == expected and max(actual) > bound.U.UPSTREAM_L2
    actual[-2]._numerator = 0
    assert expected[-2] > bound.U.UPSTREAM_L2


@pytest.mark.parametrize("numerator,denominator", [
    (1, 0), (1, -1), (-1, 1), (2, 4), (0, 2), (True, 1), (1, 1.0),
])
def test_q28_refuses_malformed_fraction_claims(replay, numerator, denominator):
    radius = F(1, 2)
    radius._numerator = numerator
    radius._denominator = denominator
    sites = bound.base.source_cut_sites(replay)
    with pytest.raises(ValueError, match="exact nonnegative canonical"):
        bound.conditional_rows(replay, input_radii=((cut, radius) for cut in sites))
    with pytest.raises(ValueError, match="exact nonnegative input"):
        bound.conditional_rows(replay, radius)
    with pytest.raises(ValueError, match="SSA101 alignment"):
        bound.conditional_rows(replay, alignment_l2=radius)
    with pytest.raises(ValueError, match="centered component-one"):
        bound.centered_sensitivity_rows(replay, radius)
