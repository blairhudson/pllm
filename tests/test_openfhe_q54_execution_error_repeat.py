from dataclasses import replace
from fractions import Fraction as F
from math import ceil, prod

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_repeat as repeat


@pytest.fixture(scope="module")
def comparison():
    return repeat.compare()


def test_pinned_state_and_prime_division(comparison):
    state, phases, _ = comparison
    public = repeat.parameters.public_profile()
    assert state.before == (25, 2, 2)
    assert state.after == (24, 1, 2)
    assert state.index == 253953
    assert state.dropped_prime == 4398021345281
    assert state.big_scale == 19343543624845967153430528
    assert state.divided_metadata_scale == state.output_scale == F(1125948870910761, 256)
    assert state.drift == public.scale(25)**2 / (state.dropped_prime * state.output_scale) - 1
    assert F(-56, 10**18) < state.drift < F(-55, 10**18)
    assert state.rounding == F(65536 + 4096 * 500) / state.output_scale
    q_prod = prod(p for p, _ in public.q[:24])
    p_prod = prod(p for p, _ in public.p)
    assert state.digits == (F(24 * 39 * repeat.N**2 * q_prod, p_prod),
                            F(25 * 39 * repeat.N**2 * q_prod * state.dropped_prime, p_prod))
    for row in phases:
        assert ceil(row.before_switch_peak * 10**18) == (178, 355, 532)[row.appends - 1]
        assert row.before_total_peak == row.before_switch_peak + row.appends * (state.rounding - state.drift)
        assert row.before_total_peak < repeat.GATE < row.after_peak[0]
    with pytest.raises(ValueError, match="scale bits"):
        repeat._transition(public._replace(scale_bits=public.scale_bits[::-1]))
    with pytest.raises(ValueError, match="basis/root digest"):
        repeat._transition(public._replace(p=public.p[::-1]))


def test_full_orbit_after_drop_charge_and_projection(comparison):
    state, phases, first = comparison
    assert [(row.prefix, row.appends) for row in phases] == [(4, 1), (5, 2), (6, 3)]
    assert [row.after_above_gate for row in phases] == [(47, 47), (117, 117), (236, 236)]
    assert [row.after_padding_above_gate for row in phases] == [25, 45, 58]
    assert [ceil(row.after_peak[1] / repeat.P.STEP) for row in phases] == [
        778962908, 1557925816, 2336888723,
    ]
    assert [ceil(max(row.after_rows) / repeat.P.STEP) for row in phases] == [895497, 1790994, 2686491]
    assert ceil(first / repeat.P.STEP) == 867955
    assert max(phases[-1].after_rows) < F(3843, 10**9)
    assert ceil(max(phases[-1].before_rows) / repeat.P.STEP) == 127427
    assert phases[-1].after_with_drop_rows[0] > phases[-1].after_rows[0]

    points = repeat._upper_points(repeat.AFTER_CAP, state.digits[0], state.output_scale)
    assert points.index(max(points)) == 0
    assert 2 * repeat._roots()[repeat.HALF] + 1 == state.index
    # Post-permutation bias is big at the destination even though that
    # destination's rotated source is far from the near-unit root.
    assert points[0] > 100 * points[repeat.HALF]


def test_repack_lane_replicas_and_v_padding():
    for rows, prefix in repeat.SHAPES:
        append = repeat._clear_append(rows, prefix).reshape(2, 64, 8, 4)
        d, row = np.indices((8, 4))
        token = (d + row) % 8
        expected = (token >= prefix - rows) & (token < prefix)
        assert np.array_equal(append, np.broadcast_to(expected, append.shape))
    prefill = repeat._clear_append(4, 4).reshape(-1, 8, 4)
    assert np.all(prefill[:, :4, 0]) and not np.any(prefill[:, 4:, 0])


def test_projection_preserves_physical_wrap_and_causal_row_zero():
    # One token-1 spike at the first physical feature. Positive BSGS rotates
    # it into output 0 and the last 63 outputs of replica 15. Replica-first
    # folding would put all 64 in one row. Causal row 0 excludes token 1.
    spike = repeat.GRID // 64
    point = (0,) * 4 + (spike,) + (0,) * (repeat.ORBIT - 5)
    rows = repeat._row_bounds(point, 4, 4)
    assert 7 * 2 * repeat.P.WEIGHT / 64 < rows[0] < 8 * 2 * repeat.P.WEIGHT / 64
    assert rows[1:] == (0, 0, 0)
    assert repeat._row_bounds(point, 4, 4, causal=True) == (0, 0, 0, 0)

    token_zero = (spike,) + (0,) * (repeat.ORBIT - 1)
    assert repeat._row_bounds(token_zero, 4, 4, causal=True) == rows


def test_mass_and_independent_generic_before_control(comparison):
    state, original, causal = comparison
    _, generic, scaled_causal = repeat.compare(attention_mass=F(3, 2), before_centered_cap=None,
                                                repeated_clear_sup=0)
    assert scaled_causal == F(3, 2) * causal
    for after, other in zip(original, generic, strict=True):
        assert other.after_peak == after.after_peak
        assert other.after_rows == tuple(F(3, 2) * r for r in after.after_rows)
        assert other.before_switch_peak > after.before_switch_peak
        assert other.before_total_peak == other.before_switch_peak + other.appends * state.rounding
    assert ceil(generic[-1].before_switch_peak * 10**18) == 1666


@pytest.mark.parametrize("kwargs", [
    {"attention_mass": True},
    {"attention_mass": 1.0},
    {"attention_mass": -1},
    {"repeated_clear_sup": float("nan")},
    {"before_centered_cap": -1},
    {"before_centered_cap": 10 * repeat.N + 1},
])
def test_reject_malformed_hypotheses(kwargs):
    with pytest.raises(ValueError):
        repeat.compare(**kwargs)


def test_warm_replay_requires_half_rotation(monkeypatch):
    repeat._checked_layout()
    monkeypatch.setattr(repeat.U, "ROTATION_KEYS", set(repeat.U.ROTATION_KEYS) - {repeat.HALF})
    with pytest.raises(ValueError, match="rotation profile"):
        repeat._checked_layout()


def test_reject_wrong_shape_or_points():
    with pytest.raises(ValueError, match="append shape"):
        repeat._clear_append(True, 5)
    with pytest.raises(ValueError, match="full-orbit"):
        repeat._row_bounds((0,) * repeat.PERIOD, 4, 4)
    with pytest.raises(ValueError, match="full-orbit"):
        repeat._row_bounds((0,) * (repeat.ORBIT - 1) + (2**63,), 4, 4)


@pytest.fixture(scope="module")
def masses():
    return repeat.generated_attention_masses()


def test_generated_mass_covers_clear_nonunit_witness_and_scales_physical_rows(masses, comparison):
    assert tuple((m.prefix, m.head) for m in masses) == ((4, 0), (4, 1), (5, 0), (5, 1), (6, 0), (6, 1))
    assert masses[4].clear_lower > F(1_000_002_864_941, 10**12)
    assert all(m.upper > m.clear_lower for m in masses)
    assert [ceil(m.upper / repeat.P.STEP) for m in masses] == [
        1_328_033_322_402, 1_325_381_214_500, 2_029_570_423_005,
        2_150_484_351_763, 1_747_342_322_707, 1_742_905_091_664,
    ]
    phase_masses = tuple(max(masses[i].upper, masses[i + 1].upper) for i in (0, 2, 4))
    _, phases, _ = repeat._compare(phase_masses, repeat.BEFORE_CAP, 1)
    for mass, phase, unit in zip(phase_masses, phases, comparison[1], strict=True):
        assert phase.after_peak == unit.after_peak
        assert phase.after_rows == tuple(mass * row for row in unit.after_rows)
        assert phase.after_with_drop_rows == tuple(mass * row for row in unit.after_with_drop_rows)
        assert phase.before_rows == tuple(mass * row for row in unit.before_rows)
    assert ceil(phases[-1].after_rows[0] / repeat.P.STEP) == 4_694_219


def test_route_mass_keeps_signed_weights_padding_and_wrap():
    weights = [(0, 0)] * 64
    weights[60] = (-3, -2)
    weights[0] = (1, 2)
    weights[20] = (-5, 4)
    weights[24] = (7, 7)  # Route 7 of destination 60; would be masked by ideal causality.
    weights[28] = (100, 100)  # Ninth route must not affect destination 60.
    assert tuple(repeat._route_masses(weights))[60] == (10, 17)
    with pytest.raises(ValueError, match="routes alias"):
        tuple(repeat._route_masses(weights[:16]))


def test_mass_includes_mixed_errors_and_retained_alignment_rounding():
    w = repeat.window
    head = repeat.base.generated_replay().heads[0]
    w_error, i_from_w, i_independent = F(2, 7), F(1, 5), F(1, 11)
    nodes = tuple(replace(node, clear=node.clear + w_error) if node.ssa == 110 else node
                  for node in head.reciprocal)
    caps = (*head.caps[:2], head.caps[2] + i_from_w, *head.caps[3:])
    sensitivity = w.SensitivityHead(F(0), replace(head, caps=caps, reciprocal=nodes), i_independent)
    ones = np.ones((2, repeat.PERIOD), dtype="<f8")
    weights = np.zeros_like(ones)
    weights[:, repeat.ROUTES] = (1, -1, 1, -1, 1, -1, 0, 0)
    clear = w.ClearHead(head.phase, head.index, b"", b"", suffix=w.ClearSuffix(
        b"", ones.tobytes(), b"", b"", (), F(1, 8)))
    endpoints = dict(zip(head.input_cuts[1:], (ones.tobytes(), weights.tobytes()), strict=True))
    public = repeat.parameters.public_profile()
    mass = repeat._head_mass(clear, head, sensitivity, endpoints, public)
    assert mass.clear_lower == 6

    gw = 1 + public.alignment_drift(27, 24, public.scalar(27, 24))
    gi = 1 + public.alignment_drift(23, 22, public.scalar(23, 22))
    rw = repeat.base._routed_l2(repeat.ROUTES) * repeat.wrap.ROUND / public.scale(24)
    ri = repeat.base._routed_l2((0,)) * repeat.wrap.ROUND / public.scale(22)
    ew = gw * w_error + rw  # Aggregate applies even if only the two padded routes are perturbed.
    ei = gi * (i_from_w + i_independent) + ri
    drift = prod(1 + public.product_drift(level) for level in (24, 23, 22))
    expected = drift * (1 + 8 * repeat.base.E) * (6 * gw * gi + 6 * gw * ei + gi * ew + ew * ei)
    assert mass.upper == expected
    assert mass.upper > drift * (1 + 8 * repeat.base.E) * (6 * gw * gi + 6 * gw * ei + gi * ew)


def test_generated_mass_rejects_swapped_head_bindings(masses, monkeypatch):
    replay, public, downstream = repeat.score._charged_suffix()
    monkeypatch.setattr(repeat.score, "_charged_suffix", lambda: (replay, public, downstream[::-1]))
    with pytest.raises(ValueError, match="binding differs"):
        repeat.generated_attention_masses()


def test_generated_mass_rejects_mixed_routed_budgets(masses, monkeypatch):
    replay, public, downstream = repeat.score._charged_suffix()
    clear, projected, budget, radii = downstream[0]
    bad_radii = (radii[0] + 1, *radii[1:])
    monkeypatch.setattr(repeat.score, "_charged_suffix",
                        lambda: (replay, public, ((clear, projected, budget, bad_radii), *downstream[1:])))
    with pytest.raises(ValueError, match="routed budgets differ"):
        repeat.generated_attention_masses()
