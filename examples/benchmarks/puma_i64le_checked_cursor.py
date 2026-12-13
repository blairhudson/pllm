"""Generated PUMA checked scanner cursor and same-root I/O debit census."""

import hashlib
import json
import os
import struct
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from puma_bf16_row_spans import call, ctl
from puma_i64le_batched_raw import CAP, SLOT, Tensor, pinned_ledger, raw_window, traversal
from puma_i64le_row_span_quote import (
    ADVANCE, REBASE, SPLIT, WORD, Debit, check_prefixes, driver, frame_invoice, intersections,
    ledger as row_span_ledger, scan,
)
from puma_scanner_geometry import FRAME_BYTES, FRAME_WORDS, SLAB_BYTES
from puma_verified_frame_lender import Refused, fixture

# Same ctl/call rules as f3094461, with every index separately checked.
# The read/store payload and Q18/field work remain in the common subtotal.
BRANCH = ctl(2 * WORD + 2, 2)
READ = 2 * BRANCH + ctl(WORD)  # loop test, raw index check, shared lane slot
STORE_ADVANCE = BRANCH + ctl(WORD) + ctl(3 * WORD)  # output check/slot, cursor increment
REMOVED_SPAN = 2 * call(4 * 2 * WORD) + 2 * call(6 * WORD) + call(16 * WORD) + call(20 * WORD)
CURSOR_SPAN = SPLIT - REMOVED_SPAN
CURSOR_SPAN += 3 * ctl(3 * WORD) + call(3 * WORD) + ctl(3 * WORD) + 3 * BRANCH
# Frame-relative start/end, frame length/extent validation, and checked span
# endpoints. Model typed lane slices; Python byte-offset arithmetic is separate.


def cursor_lanes(frame, left, right, events=None):
    words, trailing = divmod(len(frame), 4)
    if trailing or words > FRAME_WORDS or not 0 <= left < right <= words:
        raise Refused("cursor span")
    if events is not None:
        events["span_entries"] += 1
    cursor = left
    while cursor < right:
        if events is not None:
            events["lane_reads"] += 1
        yield cursor, struct.unpack_from("<I", frame, 4 * cursor)[0]
        cursor += 1
        if events is not None:
            events["successful_advances"] += 1
    if events is not None:
        events["terminal_tests"] += 1


def cursor_quote(start, end, width, bad=None, *, entered=True, publish=True, seal_slab=False):
    """Replace only the iterator and span-control terms in the common quote."""
    total = frame_invoice(start, end, width, bad, entered=entered, publish=publish, seal_slab=seal_slab)
    if not entered:
        return total
    for left, right, _ in intersections(start, end, width):
        if bad is not None and left <= bad[0] < right:
            done = bad[0] - left
            avoided = SPLIT + driver(done, refused=True) + REBASE
            return total + CURSOR_SPAN + done * (READ + STORE_ADVANCE) + READ - avoided
        words = right - left
        total += CURSOR_SPAN + words * (READ + STORE_ADVANCE) + BRANCH - (SPLIT + driver(words))
    return total


def cursor_replay(start, end, width, bad, publish, entered, seal_slab=False):
    """Independent scalar walk: no span slicing, delta or baseline quote."""
    if not entered:
        return 4096
    total = 2 * 4096 + 14 * FRAME_BYTES + 2
    for index in range(start, end):
        if index == start or index % width == 0:
            total += 4 * 97 + 49 + 110 + 158  # shared row seam
            total += 4 * 97 + 49 + 3 * 110  # cursor span setup
        total += 2 * 110 + 33  # loop and raw index checks, raw ref
        if bad is not None and index == bad[0]:
            total += 101 + 146 + 4  # finite gate, prefix Err, raw payload
            total += 63 if bad[1] == "range" else 0
            return total + (4096 if index > start else 0)
        total += 110 + 33 + 97  # output index, output ref, increment
        total += 1010 + 160 + 20  # unchanged encoder, stats and payload
        row_end = (index + 1) % width == 0
        if row_end or index + 1 == end:
            total += 110 + 97  # terminal test and span advance
        if row_end:
            total += 762 + 272
    total += 2 * 4096
    if publish:
        total += (end - start) * 8 + 4096
        if seal_slab:
            total += 4144
    return total


def checked_scan(raw, rows, columns, debit, *, events=None, **options):
    return scan(raw, rows, columns, debit, quote_frame=cursor_quote, replay_frame=cursor_replay,
                lanes=lambda frame, left, right: cursor_lanes(frame, left, right, events), **options)


@contextmanager
def trace_pass(source, files):
    """Observe executed backend, hash and retirement events on the same root."""
    events = Counter()
    pread, fstat, sha256 = os.pread, os.fstat, hashlib.sha256

    def read(fd, length, offset):
        events["read_attempts"] += 1
        events["requested_bytes"] += length
        data = pread(fd, length, offset)
        if type(data) is bytes:
            events["read_bytes"] += len(data)
        else:
            events["invalid_read_buffers"] += 1
        return data

    def observe(fd):
        events["observations"] += 1
        return fstat(fd)

    class Hash:
        def __init__(self, data=b""):
            self.state = sha256(data)
            if data:
                events["sha_one_shot_bytes"] += len(data)
                events["sha_one_shot_inputs"] += 1

        def update(self, data):
            events["sha_stream_bytes"] += len(data)
            events["sha_updates"] += 1
            self.state.update(data)

        def digest(self):
            events["sha_finalizations"] += 1
            return self.state.digest()

    def tracked_close(file, close):
        was_open = not file.closed
        events["close_attempts"] += 1
        try:
            return close()
        finally:
            if was_open and file.closed:
                events["backings_retired"] += 1

    def retire(close):
        was_sponsored = source._backing.sponsored
        events["logical_burns"] += 1
        try:
            return close()
        finally:
            if was_sponsored and not source._backing.sponsored:
                events["owner_retirements"] += 1

    def prepay(offered, required):
        charge(offered, required)
        events["debits"] += 1
        events["charged_units"] += offered

    charge = source.debit.prepay

    with ExitStack() as stack:
        stack.enter_context(patch.object(os, "pread", read))
        stack.enter_context(patch.object(os, "fstat", observe))
        stack.enter_context(patch.object(hashlib, "sha256", Hash))
        for file in files:
            stack.enter_context(patch.object(file, "close", side_effect=lambda f=file, c=file.close: tracked_close(f, c)))
        close = source._backing.retire
        stack.enter_context(patch.object(source._backing, "retire", side_effect=lambda: retire(close)))
        stack.enter_context(patch.object(source.debit, "prepay", prepay))
        yield events


def fixture_breakdown(events, scratch):
    # SHA and retirement are observed inside the existing combined tariff;
    # they never receive another debit or a fitted rate here.
    entered = bool(events["debits"])
    work = {
        "fixed_byte_allowance": 64 * events["requested_bytes"],
        "attempt_control_allowance": SLOT * events["read_attempts"],
        "pass_setup_and_terminal_allowance": SLOT * entered,
        "scratch_allowance": 4 * scratch * entered,
    }
    assert events["debits"] == events["read_attempts"] + entered
    assert sum(work.values()) == events["charged_units"]
    return work


def expected_pass(phase, length, window):
    """Independent successful-pass counts based on quotient and tail."""
    full, tail = divmod(length, window)
    count = full + bool(tail)
    common = Counter(read_attempts=count, requested_bytes=length, read_bytes=length)
    common.update(debits=count + 1, charged_units=64 * length + SLOT * (count + 1) + 4 * window)
    if phase == "raw":
        return common + Counter(observations=2 * count, sha_stream_bytes=length,
                                sha_updates=count, sha_finalizations=1, close_attempts=1, backings_retired=1)
    common.update(sha_one_shot_bytes=length, sha_one_shot_inputs=count, sha_finalizations=count)
    if phase == "eof":
        return common + Counter(observations=2, sha_stream_bytes=length, sha_updates=count, sha_finalizations=1)
    common["observations"] = 2 * count
    if phase == "readout":
        common.update(close_attempts=1, backings_retired=1, logical_burns=1, owner_retirements=1)
    return common


def generated(rows=131, columns=131):
    reference = fixture(rows * columns)
    old, new = Debit(CAP), Debit(CAP)
    events = Counter()
    baseline = scan(reference.raw, rows, columns, old)
    candidate = checked_scan(reference.raw, rows, columns, new, events=events)
    assert candidate == baseline and candidate[0][0] == reference
    # Count a seam by scanning actual lane indices, independent of intersections.
    seams = sum(index % columns == 0 or index % FRAME_WORDS == 0 for index in range(rows * columns))
    assert events == Counter(span_entries=seams, lane_reads=rows * columns,
                             successful_advances=rows * columns, terminal_tests=seams)

    phase_breakdown = {}
    tensor = Tensor("tied", (rows, columns), *candidate[0])
    oracle = sum((i + 1) * v for i, (v,) in enumerate(struct.iter_unpack("<q", reference.encoded))) % (1 << 64)
    with traversal([tensor], batched=True) as (source, scope, files):
        raw_bytes, encoded_bytes = len(reference.raw), len(reference.encoded)
        window = raw_window(raw_bytes)
        phases = (
            ("raw", raw_bytes, window, lambda: source.adopt(scope, 0)),
            ("eof", encoded_bytes, SLAB_BYTES, lambda: source.finish(scope)),
            ("lookup", encoded_bytes, SLAB_BYTES, lambda: source.use(scope, "lookup")),
            ("readout", encoded_bytes, SLAB_BYTES, lambda: source.use(scope, "readout")),
        )
        for phase, length, scratch, run in phases:
            with trace_pass(source, files[0]) as observed:
                result = run()
            assert result == ((oracle, oracle) if phase == "readout" else None)
            assert observed == expected_pass(phase, length, scratch), (phase, observed)
            work = fixture_breakdown(observed, scratch)
            phase_breakdown[phase] = {"events": dict(observed), "fixture_units": work,
                                      "root_spent": source.debit.spent}
            assert source.debit.spent == sum(sum(p["fixture_units"].values()) for p in phase_breakdown.values())
        assert source.debit.retired and source.debit.remaining + source.debit.spent == CAP
    return {"shape": [rows, columns], "cursor_events": dict(events), "row_span_work": old.spent,
            "cursor_work": new.spent, "same_root_fixture": phase_breakdown}


def pinned():
    prior = row_span_ledger()
    batching = pinned_ledger()
    row_span = prior["row_span"]
    words, spans = prior["unmodified"]["lanes"], row_span["spans"]
    cursor = words * (READ + STORE_ADVANCE) + spans * (CURSOR_SPAN + BRANCH + ADVANCE)
    saved = row_span["new_driver_work"] + row_span["split_advance_work"] - cursor
    assert saved > 0
    read = prior["unqualified_slot_sensitivity"]["read"]
    physical = read["raw_read_destinations"] + read["encoded_eof_read_destinations"] + read["encoded_use_read_destinations"]
    hashed = (read["independent_raw_sha"] + read["encoded_eof_full_sha"]
              + read["encoded_eof_slab_sha"] + read["encoded_use_slab_sha"])
    assert physical == batching["physical_bytes_unchanged"]
    return {
        "cursor_driver_and_split_work": cursor,
        "cursor_work_saved": saved,
        "batched_unqualified_slot_deficit_after_cursor": batching["unqualified_slot_deficit"] - saved,
        "fixed_read_byte_floor_over_full_cap": batching["fixed_64_byte_only_over_full_cap"],
        "fixed_64_byte_deficit_after_carried_scanner_and_cursor":
            batching["fixed_64_byte_only_deficit_after_carried_scanner_partial"] - saved,
        "fixed_physical_bytes": physical,
        "fixed_hash_input_bytes": hashed,
    }


if __name__ == "__main__":
    print(json.dumps({"prefix_checks": check_prefixes(cursor_quote, cursor_replay),
                      "generated": generated(1081, 263), "pinned": pinned()}, indent=2))
