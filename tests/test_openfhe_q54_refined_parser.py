"""Generated-only wire fixture for the standalone Q54 refined parser."""

import re
from collections import Counter
from hashlib import blake2b
from pathlib import Path
from struct import pack

import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


_NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"


def _native_source():
    return "\n".join((_NATIVE / name).read_text() for name in ("q54_parser_refined.inc", "q54_refined_plan.inc"))


def _digest(data):
    return blake2b(data, digest_size=32).hexdigest()


def _native_pins(native, name):
    pins = re.search(rf"{name}\{{\{{(.*?)\}}\}};", native, re.S)
    assert pins is not None
    return re.findall(r'"([0-9a-f]{64})"', pins[1])


@pytest.fixture(scope="module", params=[1, 4], ids=["k1", "k4"])
def refined_candidate(request):
    rescale = request.param
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True, rms_rescale=rescale,
    )
    return candidate, staged[1], rescale


def test_generated_refined_parser_fixture(refined_candidate, tmp_path_factory):
    """Emit both standalone fixture files under pytest's base temp directory."""
    candidate, _, rescale = refined_candidate
    native = _native_source()
    suffix = "_k4" if rescale == 4 else ""
    manifest = (b"pllm/q54-refined-parser-k4/v1\0" if rescale == 4 else b"pllm/q54-refined-parser/v1\0")
    assert f'q54_refined{suffix}_manifest[] = "{manifest[:-1].decode()}";' in native
    rms_bytes, rms_operations = (721598, 102) if rescale == 4 else (721584, 101)
    assert upstream.TWO_DECODE_SHAPES == ((4, 4), (1, 5), (1, 6))
    parts, rms_digests, attention_digests = [manifest], [], []
    for phase, ((rows, prefix), (_, norm, _, attention, _), quote) in enumerate(zip(
        upstream.TWO_DECODE_SHAPES, candidate.phases, candidate.quotes, strict=True,
    )):
        assert (len(norm), len(attention)) == (rms_bytes, 164972)
        rms_quote = quote["input_norm"]
        assert (rms_quote["operations"], rms_quote["live_towers"], rms_quote["live_tower_cap"]) == (
            rms_operations, 505, 671,
        )
        assert quote["attention"]["operations"] == 143
        for program, inputs, keys in (
            (norm, (54,), comparison._RMS_STAGE_KEYS),
            (attention, (43, 43, 24), comparison._RMS_STAGE_KEYS[:-1]),
        ):
            _, coefficients, _, _ = comparison._packed_cuts(program, inputs, keys)
            assert all((abs(plain) <= 2).all() for plain in coefficients.values() if plain is not None)
        parts.extend((pack("<4H2I", phase, rows, prefix, prefix - rows, len(norm), len(attention)), norm, attention))
        rms_digests.append(_digest(norm))
        attention_digests.append(_digest(attention))
    assert rms_digests == _native_pins(native, f"q54_refined_k{rescale}_rms_pins")
    other = 4 if rescale == 1 else 1
    assert set(rms_digests).isdisjoint(_native_pins(native, f"q54_refined_k{other}_rms_pins"))
    assert attention_digests == _native_pins(native, "q54_refined_attention_pins")
    assert rms_digests[1] == rms_digests[2]  # Decode phases have identical RMS; attention separates them.
    assert len(set(attention_digests)) == 3
    wire = b"".join(parts)
    assert len(wire) == len(manifest) + 3 * (16 + rms_bytes + 164972)
    (tmp_path_factory.getbasetemp() / f"refined{suffix}.plan").write_bytes(wire)


def test_native_refined_census_pins_match_python_preflight(refined_candidate):
    candidate, gamma, rescale = refined_candidate
    native = _native_source()
    schedules = comparison._check_refined_packed_schedule(candidate, gamma, rms_rescale=rescale)
    suffix = "_k4" if rescale == 4 else ""
    product_ssa, source = (101, 4) if rescale == 4 else (100, 6)
    edges = {"output": 0, "left": 1, "right": 2}
    for (_, norm, _, attention, _), schedule in zip(candidate.phases, schedules, strict=True):
        assert Counter(d.edge for d in schedule.drops) == {"output": 32, "left": 22, "right": 1}
        right, = (d for d in schedule.drops if d.edge == "right")
        assert (right.ssa, right.operands, right.owner_ssa) == (45, (44, 36), 36)
        assert (right.source_towers, right.drop_input_towers, right.target_towers, right.scalar_word) == (
            52, 51, 50, 4398048608319,
        )
        linear, output = schedule.drops[-2:]
        assert (linear.ssa, linear.edge, linear.owner_ssa, linear.operands, linear.scalar_word) == (
            product_ssa, "left", source, (source, product_ssa - 1), 4398112834714,
        )
        assert (linear.source_towers, linear.drop_input_towers, linear.target_towers) == (54, 48, 47)
        assert (output.ssa, output.edge, output.owner_ssa, output.source_towers, output.target_towers) == (
            product_ssa, "output", product_ssa, 47, 46,
        )
        assert (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree, schedule.eager_gamma_towers) == (
            product_ssa + 1, 46, 2, 45,
        )
        if rescale == 4:
            _, _, _, rms_uses = comparison._packed_cuts(norm, (54,), comparison._RMS_STAGE_KEYS)
            assert rms_uses[4] == [5, 5, 101] and rms_uses[6] == [7, 7]
        events = b"".join(
            pack("<8HQ", d.ssa, edges[d.edge], d.owner_ssa, *d.operands,
                 d.source_towers, d.drop_input_towers, d.target_towers, d.scalar_word)
            for d in schedule.drops
        )
        assert re.search(rf'q54_refined{suffix}_rms_drop_pin\[\]\s*=\s*"{_digest(events)}"', native)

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


def test_refined_preflight_rejects_other_profile(refined_candidate):
    candidate, gamma, rescale = refined_candidate
    with pytest.raises(ValueError, match="requires combined PRE64"):
        comparison._check_refined_packed_schedule(candidate, gamma, rms_rescale=4 if rescale == 1 else 1)
