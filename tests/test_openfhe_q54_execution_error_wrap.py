from dataclasses import replace
from fractions import Fraction as F
from math import ceil, prod

import pytest

from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_window as window
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap


@pytest.fixture(scope="module")
def public():
    profile = wrap.parameters.public_profile()
    wrap.parameters.check_profile(profile)
    return profile


@pytest.mark.parametrize(("radius", "bits"), [(F(0), 734), (F(1, 1000), 692), (F(1, 100), 479)])
def test_generated_conditional_sweep_matches_pilot(radius, bits):
    result = wrap.sweep(radius)
    assert [(p, h) for p, h, _ in result] == [(p, h) for p in (4, 5, 6) for h in (0, 1)]
    assert all(len(trace) == 190 for _, _, trace in result)
    minimum = min((c for _, _, trace in result for c in trace if c.headroom is not None),
                  key=lambda c: c.headroom)
    assert minimum == wrap.Check(138, "pre-relin", 22, bits)
    for _, _, trace in result:
        assert [(c.ssa, c.towers) for c in trace if c.state == "pre-drop" and c.ssa >= 103] == [
            (103, 28), (114, 27), (117, 26), (118, 26), (121, 25), (122, 25),
            (125, 24), (133, 24), (137, 23), (138, 22),
        ]
        for ssa in (81, 109, 132):
            assert [c.state for c in trace if c.ssa == ssa] == [
                f"{side}-rotate-{j}" for j in range(4) for side in ("pre", "post")
            ] + ["output"]


def test_pinned_generated_wrap_dominates_known_ssa69_to_138_charges(public):
    # Conditional inputs, not bounds on the producers of SSA54, SSA68 or SSA2.
    # This regression covers physical attention states through SSA138, not
    # arbitrary supplied radii, live execution, earlier stages or projection.
    inputs = {54: F("0.000005"), 68: F("0.00001"), 2: F("0.00001")}
    sweep_radius = F("0.001")
    assert tuple(inputs) == tuple(ssa for ssa, _ in wrap.INPUTS)
    assert max(inputs.values()) <= F("0.00001") < sweep_radius
    assert public is routed.parameters.public_profile() is window.parameters.public_profile()
    result = wrap.sweep(sweep_radius)
    assert [(prefix, head) for prefix, head, _ in result] == [(p, h) for p in (4, 5, 6) for h in (0, 1)]
    assert min(c.headroom for _, _, trace in result for c in trace if c.headroom is not None) == 692

    # Same pinned scale for each local drop comparison. The coupled fixture
    # checks per-component all-root triangle caps 1 (sparse) and 8193 (cluster).
    fixture_sites = {69: 35, 75: 32, 94: 31}
    centered_products = {73: 34, 101: 30, 102: 28}
    centered_alignments = {75: 33, 89: 31, 103: 28}
    for _, _, trace in result:
        assert tuple((c.ssa, c.towers) for c in trace if c.state == "input" and c.headroom is not None) == wrap.INPUTS
        assert {c.ssa for c in trace if c.state == "output"} == set(range(69, 139))
        assert {(c.ssa, c.towers) for c in trace if c.state == "pre-drop"} >= {
            (ssa, towers + 1) for ssa, towers in (fixture_sites | centered_products).items()
        }
        assert {(c.ssa, c.towers) for c in trace if c.state == "alignment-drop"} >= centered_alignments.items()
    assert set(window._COUPLED_DROPS) == set(fixture_sites)
    for ssa, towers in fixture_sites.items():
        _, scale, _ = window._drop_parameters(ssa, public)
        assert scale == public.scale(towers)
        assert F((1 + 8193) * (1 + wrap.base.S)) / scale < wrap.ROUND / scale
    for towers in (*centered_products.values(), *centered_alignments.values()):
        scale = public.scale(towers)
        centered_sup, centered_l2 = window._remainder_split(500, scale)
        generic_sup, generic_l2 = window._remainder_split("generic", scale)
        assert centered_l2 == generic_sup == 0
        assert 0 < centered_sup < generic_l2 == wrap.ROUND / scale

    # Exact upper maxima from the original unselected B/A stream; no replay
    # of its dense P transforms. Use the same conservative ceiling for both.
    b_q50, a_q50 = 2034002634697513673, 2029614155154087657
    cap = max(ceil(F(b_q50, routed.Q50)), ceil(F(a_q50, routed.Q50)))
    assert cap == 1807
    scale = public.scale(32)
    digit = routed._digit_cap(public)
    point = routed._point_radii(cap * routed.Q50, cap * routed.Q50, digit, scale)
    bias = max(routed._bias_radii())
    assert max(point) == ceil(routed.Q50 * ((cap + bias) * (1 + wrap.base.S) + digit) / scale)
    per_switch = F(max(point), routed.Q50)
    generic = window._switch_at(public, 32, scale)
    assert per_switch < generic
    assert tuple(ceil(radius * 10**12) for radius in (per_switch, generic)) == (779447700, 2441956526)

    replay = wrap.base.generated_replay()
    for _, switches in routed._heads(replay):
        uses = sum(len(s.offsets) for s in switches)
        assert uses == 12
        folded = routed._fold_radii((point,) * len(switches), switches, routed.PERIOD)
        observed_h, generic_h = F(max(folded), routed.Q50), uses * generic
        assert observed_h < generic_h
        assert tuple(ceil(radius * 10**12) for radius in (observed_h, generic_h)) == (2356128849, 29303478302)


def test_large_radius_refuses_first_unsafe_state():
    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap.sweep(1)
    assert (caught.value.prefix, caught.value.head) == (4, 0)
    assert caught.value.check == wrap.Check(121, "pre-relin", 25, None)


def test_strict_half_boundary_uses_both_clear_and_error():
    def check(error):
        return wrap._strict_check(4, 0, 75, "pre-relin", 33, 15, F(3, 2), 4, error)

    assert check(F(999, 1000)).headroom == 0
    for error in (F(1), F(1001, 1000)):
        with pytest.raises(wrap.WrapRefusal, match="strict centered wrap"):
            check(error)


def test_switch_can_cross_after_safe_physical_rotation_input(public, monkeypatch):
    reference = wrap._switch_numerator

    def inflated(q, p):
        if len(q) == 27:
            return prod(q) * public.scale(27)
        return reference(q, p)

    head = wrap._clear_heads()[0]
    monkeypatch.setattr(wrap, "_switch_numerator", inflated)
    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap._run_head(head, (0, 0, 0), public)
    assert caught.value.check == wrap.Check(104, "post-rotate-0", 27, None)


def test_switch_charge_uses_asymmetric_ordered_digits(public):
    q = tuple(modulus for modulus, _ in public.q[:36])
    p = tuple(modulus for modulus, _ in public.p)
    n = wrap.base.N
    unsigned_down = 20 * n * (1 + 4096)
    expected = unsigned_down + F(39 * n**2 * (27 * prod(q[:27]) + 9 * prod(q[27:])), prod(p))
    assert wrap._switch_numerator(q, p) == expected
    assert wrap._switch_numerator(q[::-1], p) != expected


def test_rescale_uses_signed_gain_and_separate_clear_drift():
    clear, error, drift, scale = F(1), F(3), F(-1, 10**12), F(2**42)
    exact = (1 + drift) * error - drift * clear + wrap.ROUND / scale
    actual = wrap._after_drop(clear, error, drift, scale)
    assert exact <= actual < exact + wrap.base.UNIT
    assert actual < wrap._after_drop(clear, error, -drift, scale)


def test_alignment_that_fits_source_can_fail_at_target_plus_one(public):
    source, target = 30, 28
    h = public.scalar(source, target)
    q = tuple(modulus for modulus, _ in public.q)
    scale = h * public.scale(source)
    clear = F(prod(q[:target + 1]), 2 * scale)
    checked = []

    def check(ssa, state, n, scale, clear, error):
        checked.append(n)
        return wrap._strict_check(4, 0, ssa, state, n, prod(q[:n]), scale, clear, error)

    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap._align(103, clear, F(0), source, target, public, check)
    assert checked == [30, 29]
    assert caught.value.check == wrap.Check(103, "alignment-scaled", 29, None)


@pytest.mark.parametrize(("ssa", "state"), [(109, "post-rotate-3"), (133, "pre-drop"), (103, "alignment-drop")])
def test_trace_refuses_missing_rotation_or_drop(public, ssa, state):
    head = wrap._clear_heads()[0]
    trace = wrap._run_head(head, (0, 0, 0), public)
    records = wrap.U._audit_packed_wire(head[2], "test wrap trace")
    incomplete = tuple(c for c in trace if (c.ssa, c.state) != (ssa, state))
    with pytest.raises(ValueError, match="trace is missing a state"):
        wrap._coverage(records, incomplete)


@pytest.mark.parametrize(("delayed", "count", "minimum", "refusals"), [
    (False, 188, (1369, 1369, 1397, 1397, 1398, 1398), (102, 102, 121, 121, 121, 121)),
    (True, 191, (1397, 1397, 1401, 1401, 1401, 1401), (121, 121, None, None, None, None)),
])
def test_generated_prefix_coverage_and_loose_continuation(public, delayed, count, minimum, refusals):
    results = wrap.prefix_sweep(F(1, 1000), delayed_score=delayed)
    assert [(p, h) for p, h, _, _ in results] == [(p, h) for p in (4, 5, 6) for h in (0, 1)]
    for (_, _, trace, radii), (_, suffix), bits, refusal in zip(
            results, wrap._clear_replay(), minimum, refusals, strict=True):
        assert len(trace) == count
        assert min(c.headroom for c in trace if c.headroom is not None) == bits
        assert all(c.ssa == 68 for c in trace if c.headroom == bits)
        outputs = [c.ssa for c in trace if c.state == "output"]
        assert outputs == [*range(3, 34), 46, 47, *range(34, 46), *range(48, 69)]
        assert [c.ssa for c in trace if c.state == "alignment-drop"] == [25, 29, 30, 46, 34, 42, 48, 52, 68]
        rotations = [c for c in trace if c.state.startswith("post-rotate")]
        assert len(rotations) == 22
        assert [c.towers for c in rotations] == [43 if delayed else 42] * 15 + [36] * 7
        early = [(c.ssa, c.state, c.towers) for c in trace if c.ssa < 24]
        assert ((3, "pre-drop", 43) in early) == (not delayed)
        if delayed:
            for trigger, owner in ((18, 16), (23, 23)):
                after = early.index((trigger, "output", 43)) + 1
                assert early[after:after + 2] == [(owner, "pre-drop", 43), (owner, "score-drop", 42)]
        if refusal is None:
            assert len(wrap._run_head(suffix, (*radii, F(1, 100_000)), public)) == 190
        else:
            with pytest.raises(wrap.WrapRefusal) as caught:
                wrap._run_head(suffix, (*radii, F(1, 100_000)), public)
            assert caught.value.check.ssa == refusal


def test_prefix_uses_actual_physical_scale_and_refuses_post_switch(public, monkeypatch):
    head = wrap._clear_replay()[0][0]
    reference = wrap._strict_check
    seen = []

    def check(prefix, index, ssa, state, n, modulus, scale, clear, error):
        if ssa == 4 and "rotate" in state:
            seen.append((state, n, scale, error))
        return reference(prefix, index, ssa, state, n, modulus, scale, clear, error)

    monkeypatch.setattr(wrap, "_strict_check", check)
    for delayed, n, degree in ((False, 42, 1), (True, 43, 2)):
        seen.clear()
        wrap._run_prefix(head, (0, 0), public, delayed)
        scale = public.scale(n)**degree
        p = tuple(prime for prime, _ in public.p)
        q = tuple(prime for prime, _ in public.q[:n])
        assert seen == [
            ("pre-rotate-0", n, scale, seen[0][3]),
            ("post-rotate-0", n, scale, wrap._up(seen[0][3] + wrap._switch_numerator(q, p) / scale)),
        ]

    numerator = wrap._switch_numerator
    monkeypatch.setattr(wrap, "_switch_numerator", lambda q, p: prod(q) if len(q) == 42 else numerator(q, p))
    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap._run_prefix(head, (0, 0), public, False)
    assert caught.value.check == wrap.Check(4, "post-rotate-0", 42, None)
    equality = F(prod(prime for prime, _ in public.q[:43]), 2 * public.scale(43)) - head.caps[0]
    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap._run_prefix(head, (equality, 0), public, True)
    assert caught.value.check == wrap.Check(0, "input", 43, None)


def test_prefix_refuses_order_levels_scale_and_drop_mutations(public, monkeypatch):
    head = wrap._clear_replay()[0][0]
    with pytest.raises(ValueError, match="order"):
        wrap._run_prefix(replace(head, order=tuple(range(3, 139))), (0, 0), public, False)
    levels = list(head.levels)
    levels[46] += 1
    with pytest.raises(ValueError, match="census ordering, levels or drops"):
        wrap._run_prefix(replace(head, levels=tuple(levels)), (0, 0), public, True)
    levels = list(head.levels)
    levels[16] = 43
    with pytest.raises(ValueError, match="eager score levels"):
        wrap._run_prefix(replace(head, levels=tuple(levels)), (0, 0), public, True)
    with pytest.raises(ValueError, match="scale bits"):
        wrap._run_prefix(head, (0, 0), public._replace(scale_bits=public.scale_bits[::-1]), True)

    census = wrap.measurement.attention_boundaries

    def mistimed(*args, **kwargs):
        for boundary in census(*args, **kwargs):
            if (boundary.site.ssa, boundary.site.action) != (16, "drop"):
                yield boundary

    monkeypatch.setattr(wrap.measurement, "attention_boundaries", mistimed)
    with pytest.raises(ValueError, match="census ordering, levels or drops"):
        wrap._run_prefix(head, (0, 0), public, True)


def test_ordered_prefix_coverage_refuses_mutated_trace(public):
    head = wrap._clear_replay()[0][0]
    *_, expected = wrap._prefix_schedule(head, public, True)
    trace, _ = wrap._run_prefix(head, (0, 0), public, True)
    for bad in (trace[:-1], trace[:-1] + trace[-2:-1], trace[:2] + trace[2:4][::-1] + trace[4:]):
        with pytest.raises(ValueError, match="trace ordering, levels or checks"):
            wrap._prefix_coverage(expected, bad)


def test_conditional_suffix_uses_exact_same_head_cuts_in_input_order(public):
    heads = window._clear_heads()
    head = wrap._clear_replay()[0][0]
    with pytest.raises(ValueError, match="cut binding"):
        wrap._conditional_cut_radii(head, heads[1], public)
    with pytest.raises(ValueError, match="cut binding"):
        wrap._conditional_cut_radii(head, replace(heads[0], score=tuple(reversed(heads[0].score))), public)

    expected_bits = (697, 697, 794, 796, 803, 804)
    for (p, h, (e54, e68, v), trace), bits in zip(wrap.conditional_cut_sweep(), expected_bits, strict=True):
        assert (e54, v) == (F(5, 10**6), F(1, 10**5))
        assert F(9818, 10**6) < e68 < F(9833, 10**6)
        assert tuple((c.ssa, c.towers) for c in trace[:3]) == wrap.INPUTS
        assert all(c.state == "input" for c in trace[:3])
        assert min(c.headroom for c in trace if c.headroom is not None) == bits
