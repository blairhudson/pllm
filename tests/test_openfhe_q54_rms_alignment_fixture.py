from pathlib import Path
import re

import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_events as rms

PARSER = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/native/openfhe_refresh/q54_parser_test.cpp"
)


def _native_schedule():
    source = PARSER.read_text()
    _, table = source.split("q54_rms_alignments{{")
    table, _ = table.split("}};", 1)
    row = re.compile(
        r"\s*\{\s*(\d+), PackedOp::(Add|Multiply),\s*(\d+),\s*(\d+),"
        r"\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\},"
    )
    edges = []
    for line in table.strip().splitlines():
        match = row.fullmatch(line)
        assert match is not None, line
        ssa, op, *words = match.groups()
        edges.append((int(ssa), int(op == "Multiply"), *map(int, words)))
    return tuple(edges)


def test_native_alignment_table_matches_all_generated_delayed_norm_edges():
    public = rms.energy.parameters.public_profile()
    graphs = rms._graphs()
    assert tuple(graph.phase for graph in graphs) == ((4, 4), (1, 5), (1, 6))
    assert public.q[0][0] == 1152921504606584833
    for graph in graphs:
        edges = []
        for event in graph.events:
            if event.edge == "output":
                continue
            op, left, right = graph.records[event.ssa - 1]
            prime, root = public.q[event.target]
            assert event.edge == "left" and event.source_ssa == left
            assert event.divisor_towers == event.target + 1 and event.prime == prime
            assert event.trim == tuple(p for p, _ in reversed(public.q[event.target + 1:event.source]))
            edges.append((event.ssa, op, left, right, event.source, event.target, prime, root, event.scalar))
        assert _native_schedule() == tuple(edges)
    assert [len(event.trim) for event in graphs[0].events if event.edge == "left"] == [0] * 7 + [6]


@pytest.mark.parametrize("component", [0, 1])
def test_retained_prime_recovery_distinguishes_half_cells_and_trim_poison(component):
    public = rms.energy.parameters.public_profile()
    q0 = public.q[0][0]
    for _, _, _, _, source, target, d, _, h in _native_schedule():
        assert q0 > d and h % d != 0
        half = d // 2
        boundary = [half, half + 1, -half, -half - 1, q0 * d - 1, q0 * d + half + 1]
        values = boundary if component == 0 else [2 * d - x for x in reversed(boundary)]
        for scaled in values:
            x0 = scaled * pow(h, -1, q0) % q0
            borrowed = scaled * pow(h, -1, d) % d
            # Center the borrowed residue independently of the retained
            # quotient, which follows exact nearest division by odd d.
            expected = (h * borrowed + half) % d - half
            y0 = ((scaled + half) // d) % q0
            recovered = (h * x0 - d * y0 + q0 // 2) % q0 - q0 // 2
            assert recovered == expected
            if source > target + 1:
                # Poison actual trimmed towers with nonzero constants; an
                # off-by-one borrow would yield nonzero at coefficient zero.
                for tower in range(target + 1, source):
                    poison = 1 + tower + 54 * component
                    assert (h * poison) % d != 0
