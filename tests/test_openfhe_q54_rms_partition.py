"""CPU cross-checks for the partition contract; no C++ replay is executed."""

from pathlib import Path

import pytest

from examples.benchmarks import openfhe_q54_measurement_rms as rms


HEADER = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_rms_partition.h"


@pytest.mark.parametrize(("q", "births", "peaks"), [
    (54, 970, (365, 222, 567)),
    (49, 895, (335, 207, 522)),
])
def test_serial_stock_partition_matches_rms_model(q, births, peaks):
    trace = rms._Trace()
    trace.site = rms.Site(7 if q == 54 else 56, "convolution")
    trace.add("product_pair", 2 * q * rms.MIB)
    third = trace.add("product", q * rms.MIB)
    switched = rms._stock_switch(trace, q, trace.site.ssa)
    trace.retire(third, *switched)

    # The quote model represents the maximum of each serial fill as q output
    # generations plus one Minus. Count q actual Minus births in each fill.
    assert sum(e.size // rms.MIB for e in trace.events if e.action == "allocate") + 2 * (q - 1) == births
    active = {}
    observed = [0, 0, 0]
    for event in trace.events:
        if event.action == "allocate":
            active[event.backing] = event
        else:
            assert event.action == "retire"
            del active[event.backing]
        assert all(rms._bucket(e.kind) in ("arithmetic", "hybrid") for e in active.values())
        arithmetic = sum(e.size // rms.MIB for e in active.values() if e.kind not in rms.HYBRID)
        hybrid = sum(e.size // rms.MIB for e in active.values() if e.kind in rms.HYBRID)
        observed = [max(peak, live) for peak, live in zip(observed, (arithmetic, hybrid, arithmetic + hybrid))]
    assert tuple(observed) == peaks
    assert sum(event.size // rms.MIB for event in active.values()) == 2 * q


def test_partition_uses_independent_worst_cases_and_immutable_caps():
    source = HEADER.read_text()
    assert "arithmetic_cap == 416 * mib" in source
    assert "shared_cap = 296 * mib" in source
    assert "add(a_bytes + fixed, metadata, bounds.arithmetic_upper_bytes)" in source
    assert "add(h_bytes, metadata, bounds.hybrid_upper_bytes)" in source
    assert "step.peak - resident_bytes" in source
    assert "arithmetic_upper_bytes <= arithmetic_cap && hybrid_upper_bytes <= shared_cap" in source
    assert "peaks.observe(2 * q + 1, 0)" in source  # 98 originals + the first of 96 serial drop temps.


def test_partition_source_exposes_refusal_points_for_parser_controls():
    source = HEADER.read_text()
    assert "window.import_finished > window.start" in source
    assert "find(journal, row->death)" in source and "prior->death == row->death" in source
    assert "resident != entry_limbs || retired != entry_limbs_retired" in source
    assert "!detail::convolution_endpoint(*scratch, output, q)" in source
    assert "after < row->death && row->death < finish" in source
    assert "cursor.retire(minus, times.begin->birth)" in source
    assert "cursor.retire(down == 0 ? extended0 : extended1, ready)" in source
    assert "after[component][tower] != id || !detail::live(*original, window.finish)" in source
    assert "cursor.retire({original, original + 1}, ready)" in source
    assert source.count("!cursor.valid || cursor.next != scratch->end") == 2
