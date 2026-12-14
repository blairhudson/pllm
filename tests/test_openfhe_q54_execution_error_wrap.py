from dataclasses import replace
from fractions import Fraction as F
from math import ceil, prod

import pytest

from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_score as score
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
    expected = wrap._suffix_schedule(head, q28=False, delayed_score=False)
    incomplete = tuple(c for c in trace if (c.ssa, c.state) != (ssa, state))
    with pytest.raises(ValueError, match="suffix trace ordering, levels or checks"):
        wrap._coverage(expected, incomplete)


def test_delayed_reciprocal_uses_raw_q28_then_independent_drops(public, monkeypatch):
    head = wrap._clear_heads()[0]
    original = wrap._strict_check
    seen = {}

    def capture(prefix, index, ssa, state, n, modulus, scale, clear, error):
        seen[(ssa, state, n)] = (modulus, scale, clear, error)
        return original(prefix, index, ssa, state, n, modulus, scale, clear, error)

    monkeypatch.setattr(wrap, "_strict_check", capture)
    trace = wrap._run_head(head, (0, 0, 0), public, q28=True, delayed_score=True)
    fork = wrap.W_FORK
    q = tuple(prime for prime, _ in public.q[:28])
    p = tuple(prime for prime, _ in public.p)
    raw = public.scale(28)**2
    nominal = public.scale(27)
    assert len(trace) == 193
    assert [(c.ssa, c.state, c.towers) for c in trace if c.ssa in (110, fork)] == [
        (110, "pre-drop", 28), (110, "output", 27),
        (fork, "fork", 28), (fork, "pre-drop", 28), (fork, "output", 27),
    ]
    assert [(c.ssa, c.towers) for c in trace if c.ssa == 126 and c.state.startswith("alignment-")] == [
        (126, 27), (126, 26), (126, 25), (126, 24),
    ]
    assert (103, "pre-drop", 28) not in seen
    assert seen[(103, "output", 28)] == seen[(fork, "fork", 28)] == seen[(fork, "pre-drop", 28)]
    assert seen[(103, "pre-relin", 28)][:2] == (prod(q), raw)
    for ssa, count in ((104, 1), (106, 1), (107, 1), (109, 4)):
        for j in range(count):
            pre = seen[(ssa, f"pre-rotate-{j}", 28)]
            post = seen[(ssa, f"post-rotate-{j}", 28)]
            assert pre[:3] == post[:3]
            assert pre[:2] == (prod(q), raw)
            assert post[3] == wrap._up(pre[3] + wrap._switch_numerator(q, p) / raw)
            if j:
                assert pre == seen[(ssa, f"post-rotate-{j - 1}", 28)]
    for ssa in (110, fork):
        _, _, clear, error = seen[(ssa, "pre-drop", 28)]
        assert seen[(ssa, "output", 27)] == (
            prod(q[:-1]), nominal, clear, wrap._after_drop(clear, error, public.product_drift(28), nominal),
        )
    _, _, clear, error = seen[(fork, "output", 27)]
    assert seen[(126, "alignment-drop", 24)][2:] == (
        clear, wrap._after_drop(clear, error, public.alignment_drift(27, 24, public.scalar(27, 24)), public.scale(24)),
    )


@pytest.mark.parametrize("defect", ["raw-level", "window-drop", "fork-drop", "fork-retire", "consumer-retire"])
def test_delayed_reciprocal_refuses_mutated_census(public, monkeypatch, defect):
    head = wrap._clear_heads()[0]
    original = wrap.measurement.attention_boundaries
    fork = wrap.W_FORK

    def census(*args, **kwargs):
        for boundary in original(*args, **kwargs):
            site = boundary.site
            if (site.ssa, site.action) == {"window-drop": (110, "drop"), "fork-drop": (fork, "drop")}.get(defect):
                continue
            owners = dict(boundary.owners)
            if defect == "raw-level" and site.ssa == 106:
                owners[105] = 27
            if defect == "fork-retire" and site.ssa == fork and site.action == "after_last_use":
                owners[103] = 28
            if defect == "consumer-retire" and site.ssa == 126 and site.action == "after_last_use":
                owners[fork] = 27
            yield replace(boundary, owners=tuple(owners.items()))

    monkeypatch.setattr(wrap.measurement, "attention_boundaries", census)
    with pytest.raises(ValueError, match="suffix census ordering, levels or last uses"):
        wrap._run_head(head, (0, 0, 0), public, q28=True)


def test_delayed_reciprocal_refuses_unsafe_fork_drop(public, monkeypatch):
    head = wrap._clear_heads()[0]
    original = wrap._after_drop
    modulus = prod(prime for prime, _ in public.q[:27])
    seen = 0

    def charge(clear, error, drift, scale):
        nonlocal seen
        if scale == public.scale(27) and drift == public.product_drift(28):
            seen += 1
            if seen == 2:
                return F(modulus, 2 * scale) - clear
        return original(clear, error, drift, scale)

    monkeypatch.setattr(wrap, "_after_drop", charge)
    with pytest.raises(wrap.WrapRefusal) as caught:
        wrap._run_head(head, (0, 0, 0), public, q28=True)
    assert caught.value.check == wrap.Check(wrap.W_FORK, "output", 27, None)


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


def test_integrated_inputs_cannot_supply_external_orbits_or_cuts():
    source = prefix._clear_heads()
    _, delayed = prefix.compare(centered_cap=500)
    wrong_head = delayed[1]
    relabeled = replace(wrong_head, head=0)
    assert relabeled.radii54 != delayed[0].radii54
    mutated = replace(delayed[0], radii54=delayed[0].radii54[8:] + delayed[0].radii54[:8])
    for injected in ((wrong_head, delayed[0], *delayed[2:]), (relabeled, *delayed[1:]), (mutated, *delayed[1:])):
        with pytest.raises(TypeError, match="orbits"):
            wrap.integrated_sweep(delayed_score=True, orbits=injected)
        with pytest.raises(ValueError, match="incoming Q"):
            wrap.integrated_sweep(delayed_score=True, query_radius=injected)
    with pytest.raises(TypeError, match="cuts"):
        wrap.integrated_sweep(delayed_score=True, cuts=(score.E54, score.E68, F(1, 10**5)))

    head, suffix = wrap._clear_replay()[0]
    _, _, downstream = score._charged_suffix()
    clear, projected, *_ = downstream[0]
    wrap._bind_integrated_head(head, suffix, source[0], clear, projected)
    changed = replace(source[0], endpoints=(source[0].endpoints[0][::-1], *source[0].endpoints[1:]))
    for bad in (source[1], replace(source[1], index=0), changed, replace(source[0], program=source[2].program)):
        with pytest.raises(ValueError, match="directed prefix binding"):
            wrap._bind_integrated_head(head, suffix, bad, clear, projected)
    for cut in range(len(clear.score)):
        changed = (*clear.score[:cut], clear.score[cut][::-1], *clear.score[cut + 1:])
        with pytest.raises(ValueError, match="score cut binding"):
            wrap._bind_integrated_head(head, suffix, source[0], replace(clear, score=changed), projected)
    with pytest.raises(ValueError, match="suffix binding"):
        wrap._bind_integrated_head(head, wrap._clear_replay()[1][1], source[0], clear, projected)


def test_integrated_rejects_invalid_budgets_and_does_not_skip_centered_checks(public):
    for args, message in (
        ({"delayed_score": 1}, "mode"),
        ({"query_radius": 0.0}, "incoming Q"),
        ({"key_radius": -1}, "incoming K"),
        ({"value_radius": False}, "incoming V"),
        ({"centered_cap": None}, "centered root cap"),
        ({"centered_cap": wrap.base.N // 2 + 1}, "centered root cap"),
    ):
        with pytest.raises(ValueError, match=message):
            wrap.integrated_sweep(**({"delayed_score": True} | args))
    for key, towers, site in (("query_radius", 43, 0), ("value_radius", 24, 2)):
        impossible = F(prod(prime for prime, _ in public.q[:towers]), 2 * public.scale(towers))
        with pytest.raises(wrap.WrapRefusal) as caught:
            wrap.integrated_sweep(delayed_score=True, **{key: impossible})
        assert caught.value.check == wrap.Check(site, "input", towers, None)


def test_integrated_refuses_mixed_projection_scale_profile(public, monkeypatch):
    replay, _, downstream = score._charged_suffix()
    bad = public._replace(scale_bits=public.scale_bits[::-1])
    monkeypatch.setattr(score, "_charged_suffix", lambda: (replay, bad, downstream))
    with pytest.raises(ValueError, match="scale bits"):
        wrap.integrated_sweep(delayed_score=True)


@pytest.mark.parametrize("substitution", ["relabeled-projector", "swapped-clear-suffix", "non-v-cut",
                                          "joint-budget", "routed-radii"])
def test_integrated_refuses_substituted_downstream_before_arithmetic(monkeypatch, substitution):
    replay, public, downstream = score._charged_suffix()
    clear, projected, budget, radii = downstream[0]
    sibling_clear, sibling_projected, *_ = downstream[1]
    assert clear.suffix.v == sibling_clear.suffix.v
    assert projected.cut_digests[0] == sibling_projected.cut_digests[0]
    if substitution == "relabeled-projector":
        projected = replace(sibling_projected, index=projected.index)
    elif substitution == "swapped-clear-suffix":
        clear = replace(clear, suffix=sibling_clear.suffix)
    elif substitution == "non-v-cut":
        projected = replace(projected, cut_digests=(*projected.cut_digests[:2], "0" * 64))
    elif substitution == "joint-budget":
        budget = downstream[1][2]
        assert budget != downstream[0][2]
    else:
        radii = (0, *radii[1:])
        assert radii != downstream[0][3]
    bad = ((clear, projected, budget, radii), *downstream[1:])
    monkeypatch.setattr(score, "_charged_suffix", lambda: (replay, public, bad))

    def arithmetic(*args):
        pytest.fail("substituted downstream reached prefix arithmetic")

    monkeypatch.setattr(wrap, "_run_prefix", arithmetic)
    with pytest.raises(ValueError, match="suffix binding|joint budget|routed radii"):
        wrap.integrated_sweep(delayed_score=True)


def test_integrated_refuses_an_eager_census_for_the_delayed_prefix(monkeypatch):
    boundaries = wrap.measurement.attention_boundaries
    monkeypatch.setattr(wrap.measurement, "attention_boundaries",
                        lambda phase, head, **kwargs: boundaries(phase, head, **(kwargs | {"delayed_score": False})))
    with pytest.raises(ValueError, match="census score state"):
        wrap.integrated_sweep(delayed_score=True)


def test_integrated_uses_one_score_slot_array_per_head_and_reports_indexed_rows(monkeypatch):
    original_slots = score._physical_prefix_slots
    original_project = score._project_charged
    seen = []

    def capture(clear, source, orbit, public):
        e54, slots = original_slots(clear, source, orbit, public)
        seen.append((e54, slots))
        return e54, slots

    def project(suffix, slots, *, v_radius):
        assert all(s is generated for s, (_, generated) in zip(slots, seen, strict=True))
        return original_project(suffix, slots, v_radius=v_radius)

    monkeypatch.setattr(score, "_physical_prefix_slots", capture)
    monkeypatch.setattr(score, "_project_charged", project)
    profiles = (
        (True, F(0), (522647244, 522647966, 522646293, 522645605, 980494588, 949265829)),
        (True, F(1, 4_000_000), (523961955, 523962677, 523961004, 523960316, 981676412, 950558316)),
        (False, F(0), (802988691, 802989414, 802987740, 802987053, 1835478785, 1716163502)),
    )
    for delayed, radius, bounds in profiles:
        seen.clear()
        result = wrap.integrated_sweep(delayed_score=delayed, query_radius=radius, key_radius=radius)
        assert (result.delayed_score, result.centered_cap, result.query_radius, result.key_radius, result.value_radius
                ) == (delayed, 500, radius, radius, F(1, 10**5))
        assert [(h.prefix, h.head) for h in result.heads] == [(p, h) for p in (4, 5, 6) for h in (0, 1)]
        assert [(r.prefix, r.row) for r in result.rows] == [(4, 0), (4, 1), (4, 2), (4, 3), (5, 0), (6, 0)]
        assert tuple(wrap.base._ceil_units(r.bound) for r in result.rows) == bounds
        for head, (e54, slots) in zip(result.heads, seen, strict=True):
            assert head.cuts == (e54, F(max(s.e68 for s in slots), score.Q), result.value_radius)
            assert len(head.prefix_trace) == (191 if delayed else 188)
            assert len(head.suffix_trace) == 193
            assert tuple((c.ssa, c.towers) for c in head.suffix_trace[:3]) == wrap.INPUTS
        if delayed:
            assert min(c.headroom for h in result.heads for c in (*h.prefix_trace, *h.suffix_trace)
                       if c.headroom is not None) == 696
