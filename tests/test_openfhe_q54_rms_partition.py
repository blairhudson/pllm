"""CPU cross-checks for the partition contract; no C++ replay is executed."""

from pathlib import Path

import pytest

from examples.benchmarks import openfhe_q54_measurement_repack as repack
from examples.benchmarks import openfhe_q54_measurement_rms as rms


HEADER = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_rms_partition.h"


def _limb_peaks(trace, entering=0):
    active = {}
    observed = [entering, 0, entering]
    for event in trace.events:
        if event.action == "allocate":
            active[event.backing] = event
        else:
            assert event.action == "retire"
            del active[event.backing]
        assert all(rms._bucket(e.kind) in ("arithmetic", "hybrid") for e in active.values())
        arithmetic = entering + sum(e.size // rms.MIB for e in active.values() if e.kind not in rms.HYBRID)
        hybrid = sum(e.size // rms.MIB for e in active.values() if e.kind in rms.HYBRID)
        observed = [max(peak, live) for peak, live in zip(observed, (arithmetic, hybrid, arithmetic + hybrid))]
    return tuple(observed), sum(event.size // rms.MIB for event in active.values())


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
    assert _limb_peaks(trace) == (peaks, 2 * q)


@pytest.mark.parametrize(("q", "entering", "births", "peaks"), [
    (54, 0, 956, (277, 222, 479)),
    (46, 0, 844, (245, 198, 423)),
    (45, 0, 830, (241, 195, 416)),
    (44, 88, 816, (325, 192, 497)),
    (25, 50, 460, (211, 90, 281)),
])
def test_serial_stock_rotation_partition_matches_quote(q, entering, births, peaks):
    trace = rms._Trace()
    rms._stock_switch(trace, q, 11, rotate=True)
    modeled_births = sum(e.size // rms.MIB for e in trace.events if e.action == "allocate")
    # The quote accounts for one live Minus per down; stock allocates one per tower.
    assert modeled_births + 2 * (q - 1) == births
    assert _limb_peaks(trace, entering) == (peaks, 2 * q)
    # Held predecessors have no effect on scratch. Carrying the raw repack
    # term into a successor instead adds two complete, still-live components.
    if entering:
        assert tuple(a - b for a, b in zip(peaks, _limb_peaks(trace)[0])) == (2 * q, 0, 2 * q)


def test_fourfold_kv_witness_uses_a_successor_with_a_live_giant_accumulator():
    fourfold, *decode = repack.U.TWO_DECODE_SHAPES
    offsets = repack._mask_offsets(*fourfold, query=False)
    assert sorted(offsets) == [3, 6, 9, 23, 26, 29, 32]
    rows = repack.repack.ROWS
    assert 32 // rows > 29 // rows > 26 // rows
    assert (26 % rows, 29 % rows) == (2, 1)
    for shape in decode:
        assert len(repack._mask_offsets(*shape, query=False)) <= len(offsets)
    for shape in repack.U.TWO_DECODE_SHAPES:
        query = repack._mask_offsets(*shape, query=True)
        assert len(query) <= len(offsets) and all(offset % rows == 0 for offset in query)


def test_partition_uses_independent_worst_cases_and_immutable_caps():
    source = HEADER.read_text()
    assert "arithmetic_cap == 416 * mib" in source
    assert "shared_cap = 296 * mib" in source
    assert "add(a_bytes + fixed + persistent, metadata, bounds.arithmetic_upper_bytes)" in source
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
    assert source.count("!cursor.valid || cursor.next != scratch->end") == 3
    assert "output[component][tower] != times.begin->birth" in source
    assert "scratch_input ? 2 * q : 0" in source
    assert "window.import_finished >= window.start" in source
