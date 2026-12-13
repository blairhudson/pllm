from fractions import Fraction as F
from math import ceil

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms


@pytest.fixture(scope="module")
def phases():
    return rms.replay()


@pytest.fixture(scope="module")
def prefix_six():
    public = rms.energy.parameters.public_profile()
    graph = rms.events._graphs()[-1]
    points = rms.energy._generated()[-1][3]
    candidate = rms.U._checked_generated_candidate(*rms.U._generated_composition_operands())
    wire = rms.U._audit_packed_wire(candidate.phases[-1][1], "finite RMS test")
    gamma = np.frombuffer(wire[-1], "<f8", offset=6)
    return public, graph, points, wire, gamma


def test_directed_pilots_and_padding_on_all_generated_phases(phases):
    assert [phase.shape for phase in phases] == [(4, 4), (1, 5), (1, 6)]
    assert [ceil(phase.active.t71 * 10**15) for phase in phases] == [9258075685, 9257577420, 9258699426]
    assert [ceil(phase.active.b71 * 10**15) for phase in phases] == [633205, 633025, 633430]
    assert [ceil(phase.gamma_raw_babies * 10**15) for phase in phases] == [
        10417252444, 10416691347, 10417954839,
    ]
    assert [ceil(phase.projected_b71 * 10**15) for phase in phases] == [4837601, 4836224, 4839323]
    assert phases[0].inactive_rows is None
    for phase in phases:
        assert phase.weight_gamma_mass == F(1001299, 131072)
        assert phase.projected_b71 <= F("0.006e-6")
        assert phase.active.gamma_t <= phase.gamma_raw_babies <= phase.gamma_reset_babies <= F("12e-6")
        assert len(phase.trace) == 158 and min(check.headroom for check in phase.trace) == 1864
        assert [(c.ssa, c.towers) for c in phase.trace if c.state == "left alignment trim"] == [
            (71, towers) for towers in range(54, 48, -1)
        ]
        assert [(c.ssa, c.state) for c in phase.trace if c.state.startswith("raw baby ")] == [
            (72, f"raw baby {i}") for i in range(1, 8)
        ]
        for region in (phase.active, phase.feature_padding, phase.inactive_rows):
            if region is not None:
                assert 0 < region.b71 < region.fresh_linear < region.drop_linear < region.t71 <= F("9.26e-6")
                assert region.gamma_input <= F("1.04")
        for padding in (phase.feature_padding, phase.inactive_rows):
            if padding is not None:
                assert 0 < padding.gamma_encoding <= padding.gamma_t < F("3e-15")
                assert float(padding.gamma_t) == np.nextafter(float(padding.gamma_encoding), np.inf)


def test_product_retains_full_error_cross_term():
    # Each operand has more total error than residual: the product must
    # include fresh*drop and drop*drop, not just the residual product.
    x = rms.Disk(rms.U._point(-3.), {}, np.asarray(0.125))
    y = rms.Disk(rms.U._point(2.), {}, np.asarray(0.25))
    out = rms._product(x, y, np.asarray(0.5), np.asarray(0.75))
    exact = 3 * F(1, 4) + 2 * F(1, 8) + F(1, 2) * F(3, 4)
    assert np.all(out.b >= float(exact))
    assert np.all(out.b < float(exact) + 1e-14)


def test_alignment_charges_full_operand_and_remainder_separately(prefix_six):
    public, graph, points, _, _ = prefix_six
    calc = rms.Replay(graph, public, points[33])
    event = calc.events[71, "left"]
    one = rms.U._point(1.)
    disk = rms.Disk(one, {rms._DY: one}, np.asarray(2.**-20))
    out = calc.apply_drop(disk, event)
    raw_scale = public.scale(54) * public.scalar(54, 47)
    gain = raw_scale / (public.q[47][0] * public.scale(47))
    drop = F(65536 + 4096 * 500) / public.scale(47)
    b = F(1, 2**20) + abs(gain - 1) * (1 + F(1, 2**20) + 64 * F(1, 2**29))
    assert b <= rms._maximum(out.b) < b + F("1e-20")
    assert b + 64 * F(1, 2**29) + drop <= rms._maximum(calc.total(out))
    assert [c.towers for c in calc.trace] == list(range(54, 46, -1))
    assert set(out.linear) == {rms._DY, (71, "left")}


def _finite_oracle(graph, public, states, slot):
    """Independent direct complex replay and forward directional derivatives."""
    root_ids = (slot + 4 * np.arange(1024)) % 65536
    y = graph.leaves[6][root_ids % 4096]
    dy = 64 * 2.**-29 * np.exp(1j * root_ids * 0.731)
    energy = np.dot(y, y)
    finite_energy = np.dot(y + dy, y + dy)
    delta_energy_linear = 2 * np.dot(y, dy)
    # Start with the finite fresh square, plus a permissible cumulative
    # nonfresh switch contribution smaller than just the routed relin cap.
    actual = {6: y[0] + dy[0], 33: finite_energy + (3 + 4j) * 1e-16}
    fresh_only = actual | {33: finite_energy}
    clear = {6: y[0], 33: energy}
    d_fresh = {6: dy[0], 33: delta_energy_linear}
    d_drop = {6: 0j, 33: 0j}
    events = {(e.ssa, e.edge): e for e in graph.events}

    def drop(ssa, edge, z, f, derivative):
        event = events.get((ssa, edge))
        if event is None:
            return z, f, derivative
        old_scale = public.scale(event.source)
        factor = old_scale if edge == "output" else public.scalar(event.source, event.target)
        target = public.scale(event.target)
        gain = float(old_scale * factor / (public.q[event.target][0] * target))
        # Deterministic complex vectors, intentionally correlated across sites.
        epsilon = complex(-0.72, 0.61) * float(F(65536 + 4096 * 500) / target)
        return gain * z + epsilon, gain * f, derivative + epsilon

    actual[33], fresh_only[33], d_drop[33] = drop(33, "output", actual[33], fresh_only[33], d_drop[33])
    local = slot % 4096
    for ssa in range(34, 72):
        op, left, rhs = graph.records[ssa - 1]
        a, fa, da = drop(ssa, "left", actual[left], fresh_only[left], d_drop[left])
        x, ex = clear[left], d_fresh[left]
        if op in (0, 1):
            b, fb, db = drop(ssa, "right", actual[rhs], fresh_only[rhs], d_drop[rhs])
            y, ey = clear[rhs], d_fresh[rhs]
        else:
            words = graph.coefficients[ssa]
            y = words[0 if words.size == 1 else local]
            # The wire-level constants are encoded at their operand level.
            before = states[ssa][0].towers
            noise = (8 if ssa in (34, 35) else 2) / float(public.scale(before))
            b, fb, db, ey = y + complex(0.5, -0.5) * noise, y, 0j, 0j
        multiply = op in (1, 3)
        clear[ssa] = x * y if multiply else x + y
        d_fresh[ssa] = x * ey + y * ex if multiply else ex + ey
        z, f, d = (a * b, fa * fb, x * db + y * da) if multiply else (a + b, fa + fb, da + db)
        actual[ssa], fresh_only[ssa], d_drop[ssa] = drop(ssa, "output", z, f, d)
    return clear[71], actual[71], fresh_only[71] - clear[71], d_fresh[71], d_drop[71]


def test_finite_complex_oracle_across_replicas_and_padding(prefix_six):
    public, graph, points, wire, gamma = prefix_six
    calc = rms.Replay(graph, public, points[33])
    states = rms.energy._states(graph.records, public, (33,))
    values = calc.start(graph, points)
    for ssa in range(34, 72):
        values[ssa] = calc.step(graph, ssa, states, values)
    end = values[71]
    reverse = rms.events._reverse(graph, rms.events._clear(graph))
    assert len(reverse) == 34
    for event, backward in zip(graph.events, reverse, strict=True):
        forward = end.linear[event.ssa, event.edge]
        assert np.all(forward[0] <= backward[1]) and np.all(backward[0] <= forward[1])
    total = calc.total(end)
    gamma_t, _, _, _ = calc.gamma(end, total, gamma)
    gain = (1 + public.product_drift(46)) * (1 + public.product_drift(45))
    gap = calc.fresh_reference_gap(end, graph, wire, gain)
    kernel = tuple(c / gain for c in rms.route._kernel(wire, graph.records, 1, public))
    for slot in (0, 4, 3584, 3585, 4096, 4097, 65528, 65535):
        clear, actual, physical_fresh, fresh_linear, drops = _finite_oracle(graph, public, states, slot)
        assert abs(actual - clear) <= total[slot]
        assert abs(actual - clear - fresh_linear - drops) <= end.b[slot]
        # The fresh route uses physical gains with its own clear baseline.
        if slot % 4 == 0 and slot % 4096 // 4 < rms.U.HIDDEN:
            # Remove the physical zero-error baseline bias from the observed
            # physical response before matching it to the signed fresh route.
            center = F(float(graph.leaves[33][slot % 4096]))
            y = graph.leaves[6][slot % 4096]
            physical_clear = float(rms.route._shift(kernel, center)[0]) * y
            response = physical_fresh - (physical_clear - clear)
            assert abs(response - fresh_linear) <= gap[slot]
            assert abs(actual - clear - response - drops) <= end.b[slot] + gap[slot]
        g = gamma[slot % 4096]
        perturbed = actual * (g + complex(0.6, 0.7) * 2.**-29)
        assert abs(perturbed - clear * g) <= gamma_t[slot]
