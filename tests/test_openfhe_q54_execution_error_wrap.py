from fractions import Fraction as F
from math import prod

import pytest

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
