"""Offline check of delayed attention's K4 schedule and persistent owners."""

import re
from collections import Counter
from pathlib import Path

import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


_NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_parser_refined.inc"


def _native_schedule(name):
    source = _NATIVE.read_text()
    rows = re.search(rf"{name}\{{\{{(.*?)\}}\}};", source, re.S)[1]
    return [tuple(map(int, row.split(","))) for row in re.findall(r"\{([^{}]+)\}", rows)]


@pytest.mark.parametrize("phase", range(len(upstream.TWO_DECODE_SHAPES)))
def test_k4_delayed_attention_schedule(phase):
    plan = upstream.PackedSchedule(upstream.SLOTS, 43, value_towers=24)
    output = upstream.mean_centered_attention_context(
        plan, 0, 1, 2, ordinal=phase, shapes=upstream.TWO_DECODE_SHAPES, refined=True,
    )
    wire = plan.encode(output, output_towers=21, early_reductions=True)
    cuts = (43, 43, 24)
    nodes, _, levels, consumers = comparison._packed_cuts(wire, cuts, comparison._RMS_STAGE_KEYS[:-1])
    assert tuple(nodes) == upstream._REFINED_ORDER == tuple(range(3, 146))
    assert consumers[2] == [129]
    assert consumers[16] == [17, 18, 25] and consumers[23] == [24]
    assert consumers[103] == [104, 105, 129] and consumers[110] == [111]
    assert nodes[129] == (1, 103, 2)
    assert all(nodes[ssa] == (0, ssa - 1, ssa - 1) for ssa in range(137, 144))
    assert nodes[145] == (1, 144, 128)

    states = {ssa: (towers, 1) for ssa, towers in enumerate(cuts)}
    uses = Counter({ssa: len(edges) for ssa, edges in consumers.items()})
    uses.update((1, 2))  # Caller-held K and V; sibling charged below.
    live = peak = sum(cuts)
    alignments, rotations = [], []
    post_drops = {18: (16, False), 23: (23, False), 110: (103, True)}
    for ssa, (op, left, right) in nodes.items():
        binary = op in (0, 1)
        product = op in (1, 3)
        towers, degree = states[left]
        if binary:
            other_towers, other_degree = states[right]
            assert degree == other_degree
            if towers != other_towers:
                assert degree == 1
                higher = left if towers > other_towers else right
                alignments.append((ssa, higher, max(towers, other_towers), min(towers, other_towers)))
                towers = min(towers, other_towers)
        if op == 5:
            chain = upstream.ROTATION_CHAINS.get(right, (right,))
            assert sum(chain) == right and len(set(chain)) == 1
            rotations.append((ssa, len(chain), chain[0]))
        assert not product or degree == 1
        degree += product
        delayed = ssa <= 23 or 103 <= ssa <= 110 or 129 <= ssa <= 136
        if delayed:
            assert (towers, degree) == (levels[ssa] + 1, 2)
        live += towers
        peak = max(peak, live)
        if (product and not delayed) or ssa in (110, 136):
            towers -= 1
            degree -= 1
            live -= 1
        states[ssa] = (towers, degree)
        for operand in (left, right) if binary else (left,):
            uses[operand] -= 1
            if uses[operand] == 0:
                live -= states[operand][0]
        if ssa in post_drops:
            owner, clone = post_drops[ssa]
            basis, degree = states[owner]
            assert uses[owner] == 1 and degree == 2
            if clone:
                peak = max(peak, live + basis)
            states[owner] = (basis - 1, 1)
            live -= 1

    assert alignments == _native_schedule("q54_k4_attention_alignments")
    assert rotations == _native_schedule("q54_k4_attention_rotations")
    assert all(states[ssa] == (24, 2) for ssa in range(129, 136))
    assert all(states[ssa] == (23, 1) for ssa in range(136, 144))
    assert (states[144], states[145]) == ((22, 1), (21, 1))
    assert +uses == Counter({1: 1, 2: 1}) and live == 43 + 24 + 21
    assert (peak + 43, peak + 20) == (313, 290)
