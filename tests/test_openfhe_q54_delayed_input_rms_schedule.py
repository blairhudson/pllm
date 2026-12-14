"""CPU checks of the native schedule tables against the pinned plans and model."""

import re
from pathlib import Path
from struct import unpack_from

from examples.benchmarks import openfhe_q54_execution_error_rms_events as rms


PROVIDER = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"


def _table(name):
    source = PROVIDER.read_text()
    match = re.search(rf"\b{name}\{{\{{\s*([\d,{{}}\s]+)\n\}}\}};", source)
    assert match is not None
    return tuple(map(int, re.findall(r"\d+", match[1])))


def test_native_delayed_input_rms_sites_match_all_three_pinned_plans():
    outputs = _table("q54_delayed_rms_outputs")
    words = _table("q54_delayed_rms_alignments")
    assert len(words) % 4 == 0
    alignments = tuple(words[i:i + 4] for i in range(0, len(words), 4))
    public = rms.energy.parameters.public_profile()
    upstream = rms.U
    candidate = upstream._checked_generated_candidate(*upstream._generated_composition_operands())

    observed = []
    for phase, (_, plan, *_) in zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True):
        records = tuple(unpack_from("<HHH", record) for record in upstream._audit_packed_wire(plan, "Norm"))
        raw_rotations = tuple(rotation for op, _, rotation in records[:rms.CUT] if op == 5)
        assert len(raw_rotations) == 16
        assert set(raw_rotations) == set(rms.energy.KEYS)
        events = rms._event_schedule(phase, records, public)
        assert tuple(e.ssa for e in events if e.edge == "output") == outputs
        assert tuple((e.ssa, e.source_ssa, e.source, e.target) for e in events if e.edge == "left") == alignments
        assert all(e.edge in ("output", "left") for e in events)

        states = rms.energy._states(records, public, (rms.CUT,))
        eager = rms.energy._states(records, public, (rms.energy.SQUARE,))
        for ssa, ((_, delayed), (_, original)) in enumerate(zip(states, eager, strict=True)):
            raw = rms.energy.SQUARE <= ssa < rms.CUT
            assert delayed.towers == original.towers + raw
            assert delayed.degree == 1 + raw
        assert states[rms.OUTPUT][1].towers == 46
        assert states[-1][1].towers == 45
        observed.extend(events)

    assert len(observed) == 102
