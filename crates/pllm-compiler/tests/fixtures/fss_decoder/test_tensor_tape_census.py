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
from test_checked_energy_tape_reference import PRODUCT, TAPE_OVERHEAD, selection_packets, silu_packets


def census(word):
    plan = proof.semantic_plan()
    gate = "model.layers.0.mlp.gate_proj.weight"
    dtype, shape, words = proof.TENSORS[gate]
    with patch.dict(proof.TENSORS, {gate: (dtype, shape, (*words[:-1], word))}):
        nodes, _, _, program = proof.program_witness(plan)
    activation, = (i for i, node in enumerate(nodes) if node.id.endswith(".silu"))
    lo, hi = nodes[nodes[activation].code[1]].scalar
    lower, upper = lo // 64, hi // 64
    clamp = int(lower < -1023 or upper > 1023)
    excess = max(0, 1 + max(upper, ~lower).bit_length() - 10) * (1 + clamp)
    ledger = sha256()
    records = payload = 0
    for selection, prefix in enumerate((1, 2)):
        rows, lanes = selection_packets(plan, prefix, 2, by_node=True)
        assert lanes == 4 and rows[activation] == Counter(silu_packets(0, 0) * lanes)
        rows[activation] = Counter(silu_packets(lo, hi) * lanes)
        if selection == 1:
            rows[len(nodes)] = Counter([PRODUCT] * 2)
        for node, histogram in rows.items():
            for size, count in sorted(histogram.items()):
                ledger.update(pack("<4Q", selection, node, size, count))
                records += count
                payload += size * count
    # Existing native base pin; predicate opening + Boolean AND, B2A and
    # select per clamped selection (four lanes share each wavefront round).
    assert records == 4037 + 8 * 3 * clamp
    assert payload == 3975644 + 8 * (1184 * clamp + 52 * excess)
    return (word, program, ledger.hexdigest(), lo, hi, clamp, excess, records,
            951 + 8 * clamp, payload, records * TAPE_OVERHEAD)


def test_tensor_tape_census():
    import json
    from pathlib import Path

    pins = json.loads(Path(__file__).with_name("tensor_tape_census.json").read_text())
    assert pins == [list(census(word)) for word in ("b800", "c800", "cc00")]
