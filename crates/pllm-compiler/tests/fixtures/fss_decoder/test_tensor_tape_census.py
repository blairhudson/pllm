"""Tiny ordinary 1+2 tape pins. No model files or native extension.

Only the per-lane SiLU deltas extrapolate: 3*C records and 1184*C + 52*W
payload bytes over the ten-bit minimum, plus 40 bytes per new tape record.
One generated layer, four lanes twice; no full-width C/W or frame prediction.
"""

from collections import Counter
from hashlib import sha256
from struct import pack
from unittest.mock import patch

import program_pin_reference as proof
from source_digest_reference import ROTARY, source_digests
from test_checked_energy_tape_reference import PRODUCT, TAPE_OVERHEAD, selection_packets, silu_packets


def scheduled_frames(plan, clamp, *, generated=False):
    """Per-holder peer frames for this width-two, two-row fixture only.

    Each ready depth fits one group. A predicate opens then ANDs (2 frames);
    its arithmetic bit conversion adds one. Other secret steps cost one.
    Parallel branches share the maximum cost at each depth.
    """
    compare = 2 + 1
    # norm_exact_energy::compile_tree: parallel bounds, member, keep, square;
    # one checked merge (children_ok overlaps keep); norm::index runs all
    # comparisons and shifts together, then chains 49 mantissa/exponent muxes.
    screen = compare + 3
    merge = compare + 2
    index = max(compare, 2) + 49
    finish = 1 + 1 + 2  # rsqrt, multiply, two floors; validity mux overlaps.
    tree = screen + merge + index + finish
    # runtime::Norm: ordinary tensors both rows, generated visits each alone.
    # Both still append one sticky validity AND per padded row.
    norm = tree * (2 if generated else 1) + 2
    # gates::softmax_inner: cap, parallel low/high exp tables (longer high
    # branch), product and positive floor, reciprocal, normalized product.
    mux = compare + 1
    exp = max(1 + 1, 2 + 1) + 1 + 2
    softmax = mux + exp + (2 + 1) + (1 + 2)
    costs = {
        "token_lookup": 2,  # One atomic vector per padded row.
        "rms_norm": norm,
        "linear": 1, "output_head": 1, "attention_scale": 1,
        "rotary_embedding": 1,  # All four terms per pair floored together.
        "attention_scores": 2, "attention_values": 2, "multiply": 2,
        "silu": 1 + mux + clamp * mux + 1,  # Floor, abs, clamp, lookup.
        "greedy_token_selection": 2 * mux,  # Three leaves, two levels.
    }
    operations = plan["prefill"]["operations"]
    result = {}
    for selection in range(2):
        for node, op in enumerate(operations):
            kind = op["operator"]
            if kind == "softmax":
                # Two queries; only the last query of selection 1 needs max.
                result[selection, node] = 2 * softmax + selection * mux
            elif kind in costs:
                result[selection, node] = costs[kind]
    result[1, len(operations)] = 1  # Both final token masks in one group.
    return result


def test_generated_frame_reference():
    plan = proof.semantic_plan()
    generated = scheduled_frames(plan, 0, generated=True)
    ordinary = scheduled_frames(plan, 0)
    assert sum(generated.values()) == 951  # exact_energy_completion_tests.rs
    assert [v - ordinary[k] for k, v in generated.items() if v != ordinary[k]] == [67] * 6


def census(word):
    plan = proof.semantic_plan()
    gate = "model.layers.0.mlp.gate_proj.weight"
    dtype, shape, words = proof.TENSORS[gate]
    with patch.dict(proof.TENSORS, {gate: (dtype, shape, (*words[:-1], word))}):
        nodes, _, _, program = proof.program_witness(plan)
        ieee, q12 = source_digests(proof.TENSORS, ROTARY)
    activation, = (i for i, node in enumerate(nodes) if node.id.endswith(".silu"))
    lo, hi = nodes[nodes[activation].code[1]].scalar
    lower, upper = lo // 64, hi // 64
    clamp = int(lower < -1023 or upper > 1023)
    excess = max(0, 1 + max(upper, ~lower).bit_length() - 10) * (1 + clamp)
    ledger = sha256()
    frames = scheduled_frames(plan, clamp)
    records = payload = 0
    for selection, prefix in enumerate((1, 2)):
        rows, lanes = selection_packets(plan, prefix, 2, by_node=True)
        assert lanes == 4 and rows[activation] == Counter(silu_packets(0, 0) * lanes)
        rows[activation] = Counter(silu_packets(lo, hi) * lanes)
        if selection == 1:
            rows[len(nodes)] = Counter([PRODUCT] * 2)
        assert set(rows) == {n for s, n in frames if s == selection}
        for node, histogram in rows.items():
            ledger.update(pack("<3Q", selection, node, frames[selection, node]))
            for size, count in sorted(histogram.items()):
                ledger.update(pack("<4Q", selection, node, size, count))
                records += count
                payload += size * count
    assert records == 4037 + 8 * 3 * clamp
    assert payload == 3975644 + 8 * (1184 * clamp + 52 * excess)
    return (word, program, ledger.hexdigest(), lo, hi, clamp, excess, records,
            sum(frames.values()), payload, records * TAPE_OVERHEAD, ieee, q12)


def test_tensor_tape_census():
    import json
    from pathlib import Path

    pins = json.loads(Path(__file__).with_name("tensor_tape_census.json").read_text())
    assert pins == [list(census(word)) for word in ("b800", "c800", "cc00")]
