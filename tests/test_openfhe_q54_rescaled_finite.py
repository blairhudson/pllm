from dataclasses import astuple, replace
from fractions import Fraction as F
from struct import pack, unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms


E = rms.events
CUT = E.CUT


@pytest.fixture(scope="module")
def generated():
    return E._generated_refined(rms_rescale=4)


@pytest.fixture(scope="module")
def graphs(generated):
    return E._refined_graphs(*generated, rms_rescale=4)


def test_k4_bounds_and_trace_all_phases():
    phases = rms.refined_replay(rms_rescale=4)
    assert tuple(phase.shape for phase in phases) == rms.U.TWO_DECODE_SHAPES
    # Snapshot exact upward-rounded CLI values in units of 1e-15.
    expected = (
        ((248381074, 5868471575, 919334, 6117263937, 1029338283428650, 1917292, 6883836618),
         (122705957, 2459177105, 7225, 2581890279, 2581890279, 5, 5),
         None, 6883836618, 7364394912),
        ((248274293, 5868230542, 918935, 6117423768, 1029043622088164, 1916744, 6884018483),
         (122670830, 2458610695, 7220, 2581288745, 2581288745, 5, 5),
         (106624030, 2199857945, 10315, 2306492289, 2306492289, 5, 5), 6884018483, 7364576777),
        ((248514722, 5866666992, 919830, 6116101542, 1029706966013671, 1917979, 6882532214),
         (122749907, 2459885801, 7215, 2582642923, 2582642923, 5, 5),
         (106624030, 2199857945, 10315, 2306492289, 2306492289, 5, 5), 6882532214, 7363090509),
    )
    for phase, (active, padding, inactive, raw, reset) in zip(phases, expected, strict=True):
        for region, bounds in zip((phase.active, phase.feature_padding, phase.inactive_rows),
                                  (active, padding, inactive), strict=True):
            assert (None if region is None else tuple(map(rms._units, astuple(region)))) == bounds
        assert rms._units(phase.gamma_raw_babies) == raw
        assert rms._units(phase.gamma_reset_babies) == reset
        assert 0 < phase.active.b101 < phase.active.fresh_linear < phase.active.drop_linear
        assert phase.active.t101 < rms.PRE_GAMMA_PILOT
        assert phase.gamma_raw_babies < rms.GAMMA_PILOT
        assert phase.gamma_reset_babies > phase.gamma_raw_babies >= phase.active.gamma_t
        assert 0 < phase.feature_padding.t101 < phase.active.t101
        assert (phase.inactive_rows is None) == (phase.shape[0] == rms.ROWS)
        if phase.inactive_rows is not None:
            assert 0 < phase.inactive_rows.t101 < phase.active.t101
        assert len(phase.trace) == 224 and min(check.headroom for check in phase.trace) == 1864
        assert any((check.ssa, check.state, check.towers) == (101, "output reset", 46)
                   for check in phase.trace)
        assert [(check.ssa, check.towers) for check in phase.trace if check.state.startswith("raw gamma")] == [
            (102, 46),
        ]
        assert [check.towers for check in phase.trace if check.state.startswith("baby")
                and check.state.endswith("reset")] == [45] * 8


def _sample(graph, public, states, slots, y):
    """Independent complex replay of clear, finite, and both linear responses."""
    roots = np.arange(rms.ORBIT)
    full_y = y[roots % rms.PERIOD]
    fresh_y = float(64 * rms.FRESH) * (0.45j + 0.5 * np.exp(0.731j * roots))
    a54_sq = float(public.scale(54)**2)
    raw_energy = {7: (full_y + fresh_y)**2 + (0.5 + 0.5j) * 20 * rms.energy.N * (1 + rms.SECRET) / a54_sq}
    for ssa in range(8, CUT + 1):
        op, left, right = graph.records[ssa - 1]
        if op == 5:
            raw_energy[ssa] = np.roll(raw_energy[left], -right) + (0.6 - 0.7j) * rms.CAP / a54_sq
        else:
            assert op == 0
            raw_energy[ssa] = raw_energy[left] + raw_energy[right]

    lanes = slots % rms.PERIOD
    orbit = (slots[:, None] + rms.ROWS * np.arange(1024)) % rms.ORBIT
    dx = fresh_y[slots] / 4
    values = {4: (y[lanes] / 4, y[lanes] / 4 + dx, dx, 0j),
              CUT: (graph.leaves[CUT][lanes], raw_energy[CUT][slots],
                    2 * np.sum(full_y[orbit] * fresh_y[orbit], axis=1), 0j)}
    ledger = {(event.ssa, event.edge): event for event in graph.events}
    applied = []

    def drop(ssa, edge, value):
        event = ledger.get((ssa, edge))
        if event is None:
            return value
        applied.append(event.identity)
        clear, actual, fresh, linear = value
        scale = public.scale(event.source)
        lift = scale if edge == "output" else public.scalar(event.source, event.target)
        target = public.scale(event.target)
        gain = float(scale * lift / (public.q[event.target][0] * target))
        delta = 0.93 * np.exp(1j * (0.143 * ssa + 0.217 * slots + (edge == "right")))
        delta *= float(F(rms.REMAINDER) / target)
        return clear, gain * actual + delta, fresh, linear + delta

    values[CUT] = drop(CUT, "output", values[CUT])
    for ssa in range(CUT + 1, graph.output + 1):
        op, left, right = graph.records[ssa - 1]
        x, a, dx, da = drop(ssa, "left", values[left])
        if op == 4:
            values[ssa] = -x, -a, -dx, -da
            continue
        level = states[ssa][0]
        if op in (0, 1):
            z, b, dz, db = drop(ssa, "right", values[right])
        else:
            coefficient = graph.coefficients[ssa]
            z = coefficient[0] if coefficient.size == 1 else coefficient[lanes]
            radius = (8 if ssa in (34, 35) else 2) / float(public.scale(level.towers))
            b, dz, db = z + (0.7 + 0.6j) * radius, 0j, 0j
        if op in (1, 3):
            actual = a * b
            if op == 1:
                actual += (0.5 - 0.5j) * 20 * rms.energy.N * (1 + rms.SECRET) / float(level.physical)
            out = x * z, actual, x * dz + z * dx, x * db + z * da
        else:
            out = x + z, a + b, dx + dz, da + db
        values[ssa] = drop(ssa, "output", out)
    assert applied == [event.identity for event in graph.events]
    return values[graph.output]


def test_full_energy_direct_correlation_and_complex_perturbations(graphs, generated):
    candidate, weights = generated
    public = rms.energy.parameters.public_profile()
    for graph, (_, _, _, points), (source, plan, *_) in zip(
            graphs, rms.energy._generated(), candidate.phases, strict=True):
        assert graph.direct_ssa == 4 and graph.output == 101
        assert graph.records[6] == (1, 6, 6)
        assert graph.records[101] == (3, 101, 0)
        full_y = 64 * source
        assert np.array_equal(graph.leaves[4], full_y / 4)
        assert np.array_equal(graph.leaves[CUT], points[CUT].square_sum[:rms.PERIOD] / 256)
        assert len({e.identity for e in graph.events}) == len(graph.events) == 55
        assert [(e.ssa, e.edge, e.source_ssa) for e in graph.events[-2:]] == [
            (101, "left", 4), (101, "output", 101),
        ]

        states = rms.energy._states(graph.records, public, (CUT,))
        replay = rms.Replay(graph, public, points[CUT])
        assert np.array_equal(replay.y, full_y)
        assert replay.dy == 64 * rms.FRESH
        end = replay.run(graph, points, states)
        fresh_bound, drop_bound = replay.linear_parts(end)
        total = replay.total(end)
        reverse = E._reverse(graph, E._clear(graph))
        for key, backward in zip(replay.applied, reverse, strict=True):
            forward = end.linear[key]
            assert np.all(forward[0] <= backward[1]) and np.all(backward[0] <= forward[1])

        # Isolate the signed direct/offset-zero cancellation. This leaves only
        # the other roots' impulses. A divided energy or post-abs combination
        # changes the answer, including on an active lane with nonzero y.
        correlated = replay.fresh_linear(rms.U._point(-2 * full_y), rms.U._point(1.))
        other = points[CUT].abs_sum[:rms.PERIOD] / 16 - abs(full_y)
        expected = float(64 * rms.FRESH) * 2 * other
        np.testing.assert_allclose(correlated, expected, rtol=1e-14, atol=1e-28)

        bases = np.array([0, 1, 3, 4, 3580, 3584, 3585, 4095, 4096, 4097, 65535])
        slots = (bases[None, :] + rms.ROWS * np.arange(8)[:, None]) % rms.ORBIT
        lanes = slots.ravel()
        clear, actual, fresh, drops = _sample(graph, public, states, lanes, full_y)
        assert np.all(abs(fresh) <= fresh_bound[lanes])
        assert np.all(abs(drops) <= drop_bound[lanes])
        assert np.all(abs(actual - clear) <= total[lanes])
        assert np.all(abs(actual - clear - fresh - drops) <= end.b[lanes])
        assert actual[0] != actual[8] and lanes[0] % rms.PERIOD == lanes[8] % rms.PERIOD

        gamma = rms._packed_gamma(rms.U._audit_packed_wire(plan, "K4 sample gamma"), graph.phase[0], weights)
        gamma_t, _, raw, reset = replay.gamma(end, total, gamma)
        g = gamma[lanes % rms.PERIOD]
        product = actual * (g + (0.6 + 0.7j) * float(rms.GAMMA_ENCODING))
        reference = clear * g
        assert np.all(abs(product - reference) <= gamma_t[lanes])
        raw_scale = public.scale(46)**2
        gain = float(raw_scale / (public.q[45][0] * public.scale(45)))
        remainder = float(F(rms.REMAINDER) / public.scale(45))
        for i, (a, x) in enumerate(zip(product.reshape(8, -1), reference.reshape(8, -1), strict=True)):
            baby = a + i * (0.5 + 0.5j) * rms.CAP / float(raw_scale)
            assert np.all(abs(baby - x) <= float(raw))
            assert np.all(abs(gain * baby + (0.6 - 0.7j) * remainder - x) <= float(reset))


@pytest.mark.parametrize(("change", "reason"), [
    ("source", "energy source differs"),
    ("coefficient", "program payload binding differs"),
    ("direct", "owner cut differs"),
    ("gamma", "gamma payload differs"),
])
def test_k4_rejects_mutated_binding(generated, change, reason):
    candidate, gamma = generated
    phases = []
    for source, plan, *rest in candidate.phases:
        wire = rms.U._audit_packed_wire(plan, "K4 binding mutation")
        if change == "source":
            source = source.copy()
            source[0] = np.nextafter(source[0], np.inf)
        elif change == "coefficient":
            wire[33] = wire[33][:-1] + bytes([wire[33][-1] ^ 1])
        elif change == "direct":
            op, _, inverse = unpack_from("<HHH", wire[-2])
            wire[-2] = pack("<HHH", op, 6, inverse)
        else:
            wire[-1] = wire[-1][:-8] + pack("<d", 1.)
        phases.append((source, plan[:2] + b"".join(wire), *rest))
    with pytest.raises(ValueError, match=reason):
        E._refined_graphs(replace(candidate, phases=tuple(phases)), gamma, rms_rescale=4)


def test_k4_rejects_changed_energy_replica(monkeypatch):
    E._pinned_inputs()
    generated = rms.energy._generated

    def changed():
        (rows, prefix, records, points), *rest = generated()
        points = points.copy()
        squares = points[CUT].square_sum.copy()
        squares[rms.PERIOD] += 1
        points[CUT] = replace(points[CUT], square_sum=squares)
        return (rows, prefix, records, points), *rest

    monkeypatch.setattr(rms.energy, "_generated", changed)
    with pytest.raises(ValueError, match="finite RMS energy binding differs"):
        rms.refined_replay(rms_rescale=4)


def test_k4_rejects_variant_mismatch(generated):
    with pytest.raises(ValueError, match="refined Q54 schedule"):
        E._refined_graphs(*generated)
    with pytest.raises(ValueError, match="refined Q54 schedule"):
        E._refined_graphs(*E._generated_refined(), rms_rescale=4)
    with pytest.raises(ValueError, match="unknown refined RMS rescale"):
        rms.refined_replay(rms_rescale=True)


@pytest.mark.parametrize("mutation", ["order", "owner", "handoff"])
def test_k4_reconciles_independent_schedule(generated, monkeypatch, mutation):
    checked = E.comparison._check_refined_packed_schedule

    def changed(candidate, gamma, *, rms_rescale):
        first, *rest = checked(candidate, gamma, rms_rescale=rms_rescale)
        if mutation == "order":
            first = replace(first, drops=(*first.drops[:-2], *reversed(first.drops[-2:])))
        elif mutation == "owner":
            first = replace(first, drops=(*first.drops[:-2], replace(first.drops[-2], owner_ssa=6), first.drops[-1]))
        else:
            first = replace(first, gamma_degree=1)
        return first, *rest

    monkeypatch.setattr(E.comparison, "_check_refined_packed_schedule", changed)
    with pytest.raises(ValueError, match="gamma handoff differs" if mutation == "handoff" else "ordered events differ"):
        E._refined_preflight(*generated, rms_rescale=4)
