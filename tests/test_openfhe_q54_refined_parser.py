"""Generated-only wire fixture for the standalone Q54 refined parser."""

import re
from collections import Counter
from hashlib import blake2b
from pathlib import Path
from struct import pack

import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


_NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_parser_refined.inc"
_MANIFEST = b"pllm/q54-refined-parser/v1\0"


def _digest(data):
    return blake2b(data, digest_size=32).hexdigest()


@pytest.fixture(scope="module")
def refined_candidate():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True,
    )
    return candidate, staged[1]


def test_generated_refined_parser_fixture(refined_candidate, tmp_path_factory):
    """Emit refined.plan under pytest's base temp directory for a reviewed native run."""
    candidate, _ = refined_candidate
    native = _NATIVE.read_text()
    pins = re.search(r"q54_refined_pins\{\{(.*?)\}\};", native, re.S)
    assert pins is not None
    assert upstream.TWO_DECODE_SHAPES == ((4, 4), (1, 5), (1, 6))
    parts, digests = [_MANIFEST], []
    for phase, ((rows, prefix), (_, norm, _, attention, _), quote) in enumerate(zip(
        upstream.TWO_DECODE_SHAPES, candidate.phases, candidate.quotes, strict=True,
    )):
        assert (len(norm), len(attention)) == (721584, 164972)
        rms_quote = quote["input_norm"]
        assert (rms_quote["operations"], rms_quote["live_towers"], rms_quote["live_tower_cap"]) == (101, 505, 671)
        assert quote["attention"]["operations"] == 143
        for program, inputs, keys in (
            (norm, (54,), comparison._RMS_STAGE_KEYS),
            (attention, (43, 43, 24), comparison._RMS_STAGE_KEYS[:-1]),
        ):
            _, coefficients, _, _ = comparison._packed_cuts(program, inputs, keys)
            assert all((abs(plain) <= 2).all() for plain in coefficients.values() if plain is not None)
        parts.extend((pack("<4H2I", phase, rows, prefix, prefix - rows, len(norm), len(attention)), norm, attention))
        digests.extend((_digest(norm), _digest(attention)))
    assert digests == re.findall(r'"([0-9a-f]{64})"', pins[1])
    assert digests[2] == digests[4]  # Decode phases have identical RMS; attention separates them.
    assert len(set(digests[1::2])) == 3
    wire = b"".join(parts)
    assert len(wire) == len(_MANIFEST) + 3 * (16 + 721584 + 164972)
    (tmp_path_factory.getbasetemp() / "refined.plan").write_bytes(wire)


def test_native_refined_census_pins_match_python_preflight(refined_candidate):
    candidate, gamma = refined_candidate
    native = _NATIVE.read_text()
    schedules = comparison._check_refined_packed_schedule(candidate, gamma)
    edges = {"output": 0, "left": 1, "right": 2}
    for (_, _, _, attention, _), schedule in zip(candidate.phases, schedules, strict=True):
        assert Counter(d.edge for d in schedule.drops) == {"output": 32, "left": 22, "right": 1}
        right, = (d for d in schedule.drops if d.edge == "right")
        assert (right.ssa, right.operands, right.owner_ssa) == (45, (44, 36), 36)
        assert (right.source_towers, right.drop_input_towers, right.target_towers, right.scalar_word) == (
            52, 51, 50, 4398048608319,
        )
        assert (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree) == (101, 46, 2)
        events = b"".join(
            pack("<8HQ", d.ssa, edges[d.edge], d.owner_ssa, *d.operands,
                 d.source_towers, d.drop_input_towers, d.target_towers, d.scalar_word)
            for d in schedule.drops
        )
        assert re.search(r'q54_refined_rms_drop_pin\[\]\s*=\s*"' + _digest(events) + '"', native)

        nodes, coefficients, levels, uses = comparison._packed_cuts(
            attention, (43, 43, 24), comparison._RMS_STAGE_KEYS[:-1],
        )
        assert tuple(nodes) == tuple(range(3, 146))
        graph = b"".join(pack("<5H", ssa, *nodes[ssa], levels[ssa]) for ssa in nodes)
        assert re.search(r'q54_refined_attention_graph_pin\[\]\s*=\s*"' + _digest(graph) + '"', native)
        assert uses[16] == [17, 18, 25] and uses[23] == [24]
        assert uses[2] == [129] and uses[103] == [104, 105, 129]
        value_run = upstream._delayed_value_schedule(attention)
        assert tuple(step.ssa for step in value_run) == tuple(range(129, 137))
        assert [(step.ssa, len(step.before_reduce.q), len(step.output.q)) for step in value_run if step.reduce_after] == [
            (136, 24, 23),
        ]
        assert all(nodes[i] == (0, i - 1, i - 1) for i in range(137, 144))
        assert (coefficients[144] == 1.8795172847491508).all()
        assert nodes[145] == (1, 144, 128) and levels[145] == 21
