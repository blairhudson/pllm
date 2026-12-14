from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from struct import pack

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
