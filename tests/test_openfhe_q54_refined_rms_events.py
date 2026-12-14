from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from math import ceil
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_events as rms


@pytest.fixture(scope="module")
def generated():
    staged, binding, skip = rms.U._generated_composition_operands()
    candidate = rms.U._candidate(staged, binding, skip, tail_profile=rms.U.TailProfile.CONTINUATION_PRE64,
                                 refined=True, refined_rms=True)
    return candidate, staged[1]


def test_generated_refined_event_geometry():
    public = rms.energy.parameters.public_profile()
    shapes = rms.U.TWO_DECODE_SHAPES
    phases = rms.refined_preflight()
    assert tuple(phase.shape for phase in phases) == shapes
    for phase in phases:
        events = phase.events
        assert {event.phase for event in events} == {phase.shape}
        assert len({event.identity for event in events}) == len(events) == 55
        assert Counter(event.edge for event in events) == {"output": 32, "left": 22, "right": 1}
        right, = (event for event in events if event.edge == "right")
        assert (right.ssa, right.source_ssa, right.source, right.divisor_towers, right.target) == (45, 36, 52, 51, 50)
        assert right.trim == (public.q[51][0],)
        assert right.prime == public.q[50][0]
        assert right.scalar == 4398048608319
        assert right.divided_metadata != right.target_scale == public.scale(50)
        assert [(e.ssa, e.edge, e.source_ssa) for e in events[-2:]] == [(100, "left", 6), (100, "output", 100)]
        assert {e.drift > 0 for e in events if e.drift} == {True, False}
        for event in events:
            assert event.drift == event.physical / (event.prime * event.target_scale) - 1
            assert event.divided_metadata == F(float(event.metadata / event.prime))
        scale = public.scale(46)
        assert phase.gamma == rms.energy.Level(46, 2, scale**2, F(float(scale**2)))
        assert phase.eager_gamma == rms.energy.Level(45, 1, public.scale(45), public.scale(45))


@pytest.mark.parametrize(("edge", "ssa", "change", "reason"), [
    ("right", 45, {"edge": "left"}, "ordered events differ"),
    ("right", 45, {"trim": ()}, "trim or prime"),
    ("output", 100, {"metadata": F(1)}, "predivision physical or metadata"),
    ("right", 45, {"drift": F(0)}, "reset or signed physical drift"),
])
def test_refined_preflight_rejects_corrupted_event(generated, monkeypatch, edge, ssa, change, reason):
    drop = rms._drop

    def altered(*args):
        event = drop(*args)
        return replace(event, **change) if (event.edge, event.ssa) == (edge, ssa) else event

    monkeypatch.setattr(rms, "_drop", altered)
    with pytest.raises(ValueError, match=reason):
        rms._refined_preflight(*generated)


def test_refined_preflight_rejects_uniform_operand_swap(generated):
    candidate, gamma = generated
    phases = []
    for source, plan, *suffix in candidate.phases:
        records = rms.U._audit_packed_wire(plan, "refined RMS test")
        assert records[44] == pack("<HHH", 0, 44, 36)
        records[44] = pack("<HHH", 0, 36, 44)
        phases.append((source, plan[:2] + b"".join(records), *suffix))
    with pytest.raises(ValueError, match="RMS public drop binding differs"):
        rms._refined_preflight(replace(candidate, phases=tuple(phases)), gamma)


def test_refined_preflight_rejects_reordered_packed_cuts(generated, monkeypatch):
    check = rms.comparison._check_refined_packed_schedule

    def reordered(candidate, gamma):
        schedules = check(candidate, gamma)
        return tuple(replace(schedule, drops=(*schedule.drops[:-2], *reversed(schedule.drops[-2:])))
                     for schedule in schedules)

    monkeypatch.setattr(rms.comparison, "_check_refined_packed_schedule", reordered)
    with pytest.raises(ValueError, match="ordered events differ"):
        rms._refined_preflight(*generated)


@pytest.fixture(scope="module")
def refined_graphs(generated):
    return rms._refined_graphs(*generated)


@pytest.fixture(scope="module")
def refined_sensitivities():
    return rms.refined_replay()


def test_refined_signed_sensitivity_diagnostics(refined_sensitivities):
    expected = (
        ((28391774155690, 28358652140327, 28389377435254, 28355903305613),
         (2027383282789, 2029220351314, 2027896670188, 2029294039174)),
        ((28366239039118, 1894391479438, 1894391479438, 1894391479438), (2028999382654,)),
        ((28340508028639, 1894391479438, 1894391479438, 1894391479438), (2029662716023,)),
    )
    for phase, (rows, padding) in zip(refined_sensitivities, expected, strict=True):
        assert tuple(ceil(x * 10**12) for x in phase.row_bound) == rows
        assert tuple(ceil(x * 10**12) for x in phase.active_feature_padding) == padding
        assert all(x > rms.LIMIT for x in phase.row_bound[:phase.shape[0]])
        assert min(site.derivative[0].min() for site in phase.sensitivities) < 0
        assert max(site.derivative[1].max() for site in phase.sensitivities) > 0


def _forward_exact(graph, event, slot):
    """Exact scalar forward-mode injection, independent of the interval reverse sweep."""
    x = {ssa: F(lanes[slot]) for ssa, lanes in graph.leaves.items()}
    dx = {6: F(0), 33: F(event.ssa == 33)}
    for ssa in range(34, 101):
        op, left, right = graph.records[ssa - 1]
        a = x[left]
        da = dx[left] + ((ssa, "left") == (event.ssa, event.edge))
        if op == 4:
            x[ssa], dx[ssa] = -a, -da
        else:
            if op in (0, 1):
                b = x[right]
                db = dx[right] + ((ssa, "right") == (event.ssa, event.edge))
            else:
                coeffs = graph.coefficients[ssa]
                b, db = F(coeffs[0 if len(coeffs) == 1 else slot]), F(0)
            if op in (1, 3):
                x[ssa], dx[ssa] = a * b, da * b + a * db
            else:
                x[ssa], dx[ssa] = a + b, da + db
        dx[ssa] += (ssa, "output") == (event.ssa, event.edge)
    return x[100], dx[100]


def test_refined_intervals_contain_exact_forward_injections(refined_graphs, refined_sensitivities):
    for graph, phase in zip(refined_graphs, refined_sensitivities, strict=True):
        assert any(op == 4 for op, _, _ in graph.records)
        lo, hi = rms._clear(graph)[100]
        rows, _ = graph.phase
        for slot in (0, 3, (rms.U.HIDDEN - 1) * rms.U.ROWS, rms.U.HIDDEN * rms.U.ROWS, rms.U.SLOTS - 1):
            for site in phase.sensitivities:
                value, tangent = _forward_exact(graph, site.event, slot)
                dlo, dhi = site.derivative
                assert F(lo[slot]) <= value <= F(hi[slot])
                assert F(dlo[slot]) <= tangent <= F(dhi[slot])
                row = slot % rms.U.ROWS
                assert abs(tangent) <= site.row_max[row]
                if slot // rms.U.ROWS >= rms.U.HIDDEN and row < rows:
                    assert abs(tangent) <= site.active_feature_padding_max[row]


@pytest.mark.parametrize(("change", "reason"), [
    ("source", "energy source differs"),
    ("prefix", "energy prefix differs"),
    ("coefficient", "sensitivity suffix differs"),
    ("edge", "public drop binding differs"),
])
def test_refined_replay_refuses_unbound_input(generated, monkeypatch, change, reason):
    candidate, gamma = generated
    phases = []
    for source, plan, *suffix in candidate.phases:
        records = rms.U._audit_packed_wire(plan, "refined RMS test")
        if change == "source":
            source = source.copy()
            source[0] = np.nextafter(source[0], np.inf)
        elif change == "coefficient":
            assert records[33][:6] == pack("<HHH", 3, 33, 0)
            records[33] = records[33][:-1] + bytes([records[33][-1] ^ 1])
        elif change == "edge":
            records[44] = pack("<HHH", 0, 36, 44)
        phases.append((source, plan[:2] + b"".join(records), *suffix))
    if change == "prefix":
        # Simulate a mismatched cached cut provider; the refined structural
        # audit already rejects changes to the candidate's energy geometry.
        pinned = rms._pinned_inputs()
        phase, wire, source, cut = pinned[0]
        monkeypatch.setattr(rms, "_pinned_inputs", lambda: (
            (phase, (pack("<HHH", 0, 0, 1), *wire[1:]), source, cut), *pinned[1:],
        ))
    monkeypatch.setattr(rms, "_generated_refined", lambda: (replace(candidate, phases=tuple(phases)), gamma))
    with pytest.raises(ValueError, match=reason):
        rms.refined_replay()
