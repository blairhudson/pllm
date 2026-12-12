"""Generated 14:2, D=64 ordinary attention witness; no checkpoint coefficients."""

import json
from hashlib import sha256
from itertools import product
from math import isqrt, sqrt
from pathlib import Path
from struct import pack, unpack

import pytest

from oracle import Trace, ieee_q12, rotary as execute_rotary
from program_pin_reference import attention_scale, nearest_even, program_witness
from semantic_plan_reference import PLAN_SCHEMA, _plan, canonical_stream, normalized_config, tensor_shapes

HEADS, KV_HEADS, WIDTH = 14, 2, 64
CONFIG = {**normalized_config(), "hidden_size": HEADS * WIDTH, "intermediate_size": 8,
          "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS}


def tensors(plan):
    def chunks(name, shape):
        if len(shape) == 1:
            if name.endswith("norm.weight"):
                yield b"\x80\x3f" * shape[0]  # BF16 1
            else:
                yield b"\x80\x3b\x80\xbb" * (shape[0] // 2)  # BF16 +/- 1/256
            return
        height, width = shape
        for row in range(height):
            column = row % width
            value = b"\x80\x3d" if row % 2 == 0 else b"\x80\xbd"  # BF16 +/- 1/16
            yield bytes(2 * column) + value + bytes(2 * (width - column - 1))

    return {name: ("bf16", tuple(shape), lambda name=name, shape=shape: chunks(name, shape))
            for name, shape in tensor_shapes(plan, "prefill", CONFIG["vocab_size"]).items()}


def rotary_tables():
    def words(pattern, shift, identity):
        half = tuple(pattern[(i + shift) % len(pattern)] for i in range(WIDTH // 2))
        return tuple(pack(">f", n / 8192).hex() for n in (identity,) * WIDTH + half * 2)

    return {f"layer.0.rope_{role}": (
        CONFIG["rope_theta"], (2, WIDTH),
        words((6145, -3071, 1235, -2001), shift, 8192),
        words((-6657, 2049, 4095, -1251), shift, 0),
    ) for shift, role in enumerate(("k", "q"))}


def test_attention_scale_matches_stepwise_binary32():
    def f32(value):
        return unpack("<f", pack("<f", value))[0]

    assert [attention_scale(d) for d in (2, 64, 4096)] == [2896, 512, 64]
    assert all(attention_scale(d) == round(f32(1 / f32(sqrt(d))) * 4096)
               for d in range(1, 4097))
    assert [nearest_even(n, 2) for n in (1, 3, 5, 7)] == [0, 2, 2, 4]
    for invalid in (0, 4097, True, 64.0):
        with pytest.raises(ValueError, match="invalid attention head dimension"):
            attention_scale(invalid)


def test_grouped_attention_generated_program():
    pins = json.loads(Path(__file__).with_name("grouped_attention_program_pins.json").read_text())
    plan, tables = _plan(CONFIG), rotary_tables()
    assert sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest() == pins["semantic"]
    nodes, seals, ledger, program = program_witness(
        plan, tensors=tensors(plan), rotary=tables, expected_source=(pins["ieee"], pins["source"]),
    )
    by_id = {node.id.removeprefix("layer.0."): node for node in nodes}
    for phase, visible in (("prefill", 1), ("decode", 2)):
        ops = {op["id"].removeprefix("layer.0."): op for op in plan[phase]["operations"]}
        assert tuple(ops["attention_scores"]["output_shape"]) == (1, 14, 1, visible)
        assert tuple(ops["value_view"]["output_shape"]) == (1, 2, visible, 64)
        assert ops["attention_values"]["attributes"]["group_size"] == 7
        assert ops["attention_scale"]["attributes"]["head_dim"] == 64

    scores, values = by_id["attention_scores"], by_id["attention_values"]
    assert (scores.shape, scores.code[3], scores.dot.inner) == ((1, 14, 2, 2), 7, 64)
    assert (scores.dot.left, scores.dot.right) == (by_id["rope_q"].energy, by_id["key_view"].energy)
    scale = by_id["attention_scale"]
    assert scale.code[2] == 512
    assert scale.scalar == (scores.scalar[0] // 8, scores.scalar[1] // 8) == (-2426, 2425)
    assert (values.shape, values.code[3], values.dot.inner) == ((1, 14, 2, 64), 7, 2)
    v = by_id["value_view"]
    assert values.dot.right == 2 * max(map(abs, v.scalar)) ** 2
    assert v.energy < values.dot.right < 2 * v.energy  # Neither one whole row nor two.
    # Two legal physical V rows can saturate the same feature in one KV head.
    # Gather that feature across time, not across the two KV heads.
    kv_rows = (([v.scalar[0], 0], [v.scalar[0], 0]), ([0, 1], [0, -1]))
    columns = [tuple(row[0] for row in head) for head in kv_rows]
    assert sum(x * x for x in columns[0]) == values.dot.right
    assert sum(x * x for x in columns[0]) > v.energy
    assert [sum(columns[h // values.code[3]]) for h in range(14)] == [-15418] * 7 + [0] * 7
    merged = by_id["attention_hidden"]
    assert (merged.shape, merged.energy) == ((1, 2, 896), 14 * values.energy)
    assert values.energy < merged.energy

    for role in ("q", "k"):
        _, _, cos, sin = tables[f"layer.0.rope_{role}"]
        c, s = ([ieee_q12("f32", word) for word in words] for words in (cos, sin))
        low, high = by_id[f"{role}_heads"].scalar
        endpoints = []
        for ci, si in zip(c, s, strict=True):
            for x, y in product((low, high), repeat=2):
                endpoints.extend((x * ci // 4096 + (-y * si) // 4096,
                                  x * ci // 4096 + (y * si) // 4096))
        rope = by_id[f"rope_{role}"]
        radius = isqrt(rope.energy)
        assert rope.scalar == (max(min(endpoints), -radius), min(max(endpoints), radius))
        assert rope.energy > by_id[f"{role}_heads"].energy  # Decode coefficients matter.

    # The first K pair is (3072, -3328), rounded independently from half ties.
    _, _, cos, sin = tables["layer.0.rope_k"]
    assert (ieee_q12("f32", cos[64]), ieee_q12("f32", sin[64])) == (3072, -3328)
    c, s = ([[ieee_q12("f32", word) for word in words[start:start + WIDTH]]
             for start in (0, WIDTH)] for words in (cos, sin))
    row = [1, -13, *([0] * 30), 1, 5, *([0] * 30)]
    first, second = execute_rotary([[row, row]], c, s, Trace(), "generated")[0]
    assert first == row
    assert (second[0], second[1], second[32], second[33]) == (0, 2, -1, -6)
    assert (3072 + 3328) // 4096 == 1  # A single combined floor gives a different result.
    assert sha256(b"".join(seals)).hexdigest() == pins["ordered_seals"]
    assert (ledger, program) == (pins["ledger"], pins["program"])
