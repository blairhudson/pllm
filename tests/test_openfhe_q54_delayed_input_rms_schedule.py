"""CPU checks of the native schedule tables against the pinned plans and model."""

import re
from collections import Counter
from hashlib import blake2b
from pathlib import Path
from struct import unpack_from

from examples.benchmarks import openfhe_q54_execution_error_rms_events as rms


PROVIDER = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
ROUNDING = PROVIDER.with_name("q54_rms_rounding.h")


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
        assert records[-1] == (3, rms.OUTPUT, 0)
        assert (states[-1][0].towers, states[-1][0].degree) == (46, 2)
        assert states[-1][1].towers == 45
        assert all(e.ssa < len(records) for e in events)
        observed.extend(events)

    assert len(observed) == 102


def test_native_rms_pairs_are_unchanged_and_terminal_publishes_raw_owner():
    source = PROVIDER.read_text()
    delayed = source.split("struct Q54DelayedRms {", 1)[1].split("\n};", 1)[0]
    assert "ssa == end ? 2 : 1" in delayed
    before = "audit.observe(phase, ssa, edge, source_ssa, true, *value)"
    after = "audit.observe(phase, ssa, edge, source_ssa, false, *value)"
    assert delayed.count("audit.observe(") == 2
    assert delayed.index(before) < delayed.index("ModReduceInternalInPlace(value, 1)") < delayed.index(after)

    evaluator = source.split("Ciphertext<DCRTPoly> evaluate_packed_plan(", 1)[1].split("\n}", 1)[0]
    assert "ssa == cut || (ssa != end && !raw_energy(ssa) && product)" in delayed
    assert "Q54DelayedRms::output_drop(ssa, rms_terminal, rms_product)" in evaluator
    assert evaluator.index("check_rms_owner(result, towers, Q54DelayedRms::degree(ssa, rms_terminal))") < evaluator.index(
        "values.push_back(std::move(result))"
    )
    assert "rms_sites->exhausted()" in evaluator
    assert "std::none_of(values.begin(), values.end() - 1" in evaluator
    assert "return std::move(values.back());" in evaluator


def test_k4_payload_and_ordered_drop_sites_match_all_three_generated_plans():
    source = PROVIDER.read_text()
    pins = re.search(r'\bbody_pins\{\{(.*?)\}\};', source, re.DOTALL)[1]
    body_pins = re.findall(r'"([0-9a-f]{64})"', pins)
    table = re.search(r'\bgenerated_k4_sites\{\{(.*?)\}\};', ROUNDING.read_text(), re.DOTALL)[1]
    sites = [
        (int(ssa), edge.lower(), int(left), int(right), int(towers), int(target), int(word))
        for ssa, left, right, towers, target, word, edge in
        re.findall(r"\{(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), Edge::(\w+)\}", table)
    ]
    candidate, _ = rms._generated_refined(rms_rescale=4)
    public = rms.energy.parameters.public_profile()
    for phase, (_, plan, *_) in enumerate(candidate.phases):
        wire = rms.U._audit_packed_wire(plan, "Norm")
        records = tuple(unpack_from("<HHH", record) for record in wire)
        gamma_size = len(wire[-1]) - 6
        assert blake2b(plan[:-gamma_size], digest_size=32).hexdigest() == body_pins[phase]
        events, raw_gamma, eager_gamma = rms._event_schedule(
            rms.U.TWO_DECODE_SHAPES[phase], records, public, refined=True, rms_rescale=4,
        )
        assert sites == [
            (e.ssa, e.edge, *records[e.ssa - 1][1:], e.source, e.target, e.scalar or 0)
            for e in events
        ]
        assert [(e.ssa, e.edge, e.source_ssa, e.source, e.divisor_towers, e.target)
                for e in events if e.ssa in (45, 101)] == [
            (45, "right", 36, 52, 51, 50),
            (101, "left", 4, 54, 48, 47),
            (101, "output", 101, 47, 47, 46),
        ]
        assert records[44] == (0, 44, 36) and records[-2:] == ((1, 4, 100), (3, 101, 0))
        assert (raw_gamma.towers, raw_gamma.degree) == (46, 2)
        assert (eager_gamma.towers, eager_gamma.degree) == (45, 1)
        uses = Counter(owner for record in records for owner in rms.energy._dependencies(record))
        assert uses[4] == 3 and uses[6] == 2 and uses[102] == 0
        assert all(uses[owner] > 0 for owner in range(102))


def test_k4_shared_evaluator_admits_then_uses_the_ordered_clones():
    evaluator = PROVIDER.read_text().split("Ciphertext<DCRTPoly> evaluate_packed_plan(", 1)[1].split("\n}", 1)[0]
    assert evaluator.index("check_q54_delayed_rms_plan(plan, *crypto, audit.profile())") < evaluator.index(
        "check_q54_k4_rms_payload(plan, delayed_rms->phase)"
    ) < evaluator.index("audit.require_phase(") < evaluator.index("rms_sites.emplace(schedule)")
    clone = evaluator.index("aligned = values[site.owner()]->Clone()")
    assert clone < evaluator.index("LevelReduceInternalInPlace(aligned, site.source - site.drop_input())", clone)
    assert clone < evaluator.index("delayed_rms->drop(context, *crypto, aligned, site", clone)
    assert re.search(r'if \(aligned && !align_right\) \{[^}]*result = std::move\(aligned\);', evaluator)
    assert re.search(r'EvalAdd\(left, align_right \? aligned : values\[step.rhs\]\);\s+aligned.reset\(\);', evaluator)
    assert re.search(
        r'EvalMultNoRelin\(left, align_right \? aligned : values\[step.rhs\]\);\s+aligned.reset\(\);'
        r'[^}]*\}\s+context->RelinearizeInPlace\(result\);',
        evaluator,
    )
