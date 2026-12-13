"""Generated-only I64LE row-span discriminator. Run directly with Python.

The invoice models source events on a 64-bit target. Python allocations and
control overhead are not the modeled Rust slots. No native time or admission.
"""

import hashlib
import json
import math
import os
import struct
from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

from puma_bf16_row_spans import call, ctl
from puma_scanner_geometry import (
    FRAME_BYTES, FRAME_WORDS, MAX_WORD, SLAB_BYTES, Counts, framed, framed_q18,
    oracle_q18, prove_geometry, qwen_4_plus_2_ledger, qwen_4_plus_2_plain_matrices,
)
from puma_verified_frame_lender import Fixture, Import, Receipt, Refused, rejects, sha, write_fixtures

WORD = 8
YIELD = 3 * WORD  # index, shared raw lane, exclusive encoded lane
# Two two-word slice iterators, Zip's two index/length words, Enumerate's index.
# Layout model, not size_of evidence from the pinned native toolchain.
ITERATOR = (2 + 2 + 2 + 1) * WORD
DRIVER_POOL = ITERATOR + 3 * YIELD  # iterator, Option, item, destructured bindings
FIELD_WORK = 2 * (4 * 8 + 2 * 8 + 2 * 16)  # min/max, row_sum and row_square_sum
CLOSE_FIELDS = 2 * (5 * 8 + 6 * 16)
OLD_ROW_TEST = 3 * ctl(3 * WORD) + ctl(2 * WORD + 2, 2)

# Source rates from proven_full_frame_lane_quote. Close carries only the
# incremental row work; a refusal includes Err construction instead of a store.
PASS = 1411 - OLD_ROW_TEST + FIELD_WORK
CLOSE = 762 + CLOSE_FIELDS
FINITE = call(12) + ctl(12) + call(6) + ctl(2, 2)
RANGE = call(12) + ctl(6, 2)
REFUSE = ctl(WORD + 2 * WORD, 2)

# Candidate span: div/rem at entry, distance to row end, min with remaining
# words, close test, two range-to-slice calls and advance. A failed inner loop
# skips advance/close and reconstructs the frame-relative index only once.
SPLIT = ctl(3 * WORD) * 4 + call(3 * WORD) + ctl(2 * WORD + 2, 2)
SPLIT += 2 * call(4 * 2 * WORD)  # borrow paired sub-slices
SPLIT += 2 * call(6 * WORD) + call(16 * WORD) + call(20 * WORD)  # iter, zip, enumerate
SPLIT += ctl(3 * WORD + 2, 2)  # outer span loop condition and branch
ADVANCE = ctl(3 * WORD)
REBASE = ctl(3 * WORD) + ctl(WORD + 2 * WORD, 2)


def intersections(start, end, width):
    while start < end:
        remaining = width - start % width
        stop = start + min(end - start, remaining)
        yield start, stop, stop - start == remaining
        start = stop


def driver(words, refused=False):
    # One pool lifetime per span. The refused lane yields but there is no
    # terminal next(None). Enter, next, bind, terminal next (success), drop.
    return ctl(DRIVER_POOL, 2 * words + (4 if refused else 3))


def frame_invoice(start, end, width, bad=None, *, entered=True, publish=True, seal_slab=False):
    """Exact prefix of the modeled scanner loop, with fixed frame allowances."""
    # Diagnostic reservations, not native K/V/P for outside-the-loop owners.
    # Each entered frame allocates/wipes the same full encoded scratch.
    work = 4096  # guard/debit/refusal/retirement control allowance
    if not entered:
        return work
    work += 2 * FRAME_BYTES + ctl(2 * FRAME_BYTES, 2)  # payload and typed shells
    work += 4096  # frame views, fill closure result/receipt and terminal control
    stop = end if bad is None else bad[0]
    for left, right, closes in intersections(start, end, width):
        if bad is not None and left <= stop < right:
            work += SPLIT + driver(stop - left, refused=True) + REBASE
            work += FINITE + REFUSE + (RANGE if bad[1] == "range" else 0)
            break
        work += SPLIT + driver(right - left) + ADVANCE + CLOSE * closes
    # Covered raw loads and encoded stores. Valid-prefix SHA on encoder
    # refusal belongs to diagnostic full SHA, never to published slab SHA.
    work += (stop - start) * (PASS + 4 + 8 + 8)
    if bad is not None:
        work += 4
    if stop > start:
        work += 4096  # one full/prefix SHA update incl. typed state/view
    if bad is None:
        work += 4096  # common pre-write gate, writer invocation/result allowance
        if publish:
            work += (end - start) * 8 + 4096  # scanner slab view and update
            if seal_slab:
                work += 4096 + 48  # finalize and write table entry
    return work


def replay_invoice(start, end, width, fault, publish, entered, seal_slab=False):
    """Independent lane walk; does not use span geometry or the quote formula."""
    if not entered:
        return 4096
    total = 4096 + 14 * FRAME_BYTES + 2 + 4096
    for index in range(start, end):
        if index == start or index % width == 0:
            # Split/close-test/paired slice, driver enter and its one lifetime.
            total += 4 * 97 + 49 + 110 + 2 * 129 + 2 * 97 + 257 + 321 + 158
            total += 2 * 256 + 1
        total += 2 * 257  # next(Some) and destructure
        if fault is not None and index == fault[0]:
            total += 257 + 97 + 146 + 247 + 4  # drop/rebase/Err/raw
            total += 63 if fault[1] == "range" else 0
            return total + (4096 if index > start else 0)
        total += 1010 + 160 + 20
        row_end = (index + 1) % width == 0
        if row_end or index + 1 == end:
            total += 2 * 257 + 97  # next(None), drop, span advance
        if row_end:
            total += 762 + 272
    total += 2 * 4096
    if publish:
        total += (end - start) * 8 + 4096
        if seal_slab:
            total += 4144
    return total


@dataclass
class Debit:
    remaining: int
    spent: int = 0
    retired: bool = False

    def prepay(self, offered, required):
        if self.retired or not required <= offered <= self.remaining:
            self.retired = True
            raise Refused("scanner quote")
        self.remaining -= offered
        self.spent += offered


def span_lanes(frame, left, right):
    for index, (bits,) in enumerate(struct.iter_unpack("<I", frame[4 * left:4 * right]), left):
        yield index, bits


def scan(raw, rows, width, debit, *, fault=None, underquote_at=None,
         quote_frame=frame_invoice, replay_frame=replay_invoice, lanes=span_lanes):
    """Private generated scan. Failure returns only diagnostics, never a receipt."""
    if len(raw) != rows * width * 4 or not prove_geometry(rows, width, Counts()):
        debit.retired = True
        raise Refused("scanner geometry")
    full, slab = hashlib.sha256(), hashlib.sha256()
    output, digests = bytearray(), []
    low, high = MAX_WORD, -MAX_WORD
    l1 = l2 = max_l1 = max_l2 = energy = 0
    failure = None
    bytes_view = memoryview(raw)
    for start in range(0, rows * width, FRAME_WORDS):
        end = min(start + FRAME_WORDS, rows * width)
        seal_slab = end * 8 % SLAB_BYTES == 0 or end == rows * width
        quote = quote_frame(start, end, width, seal_slab=seal_slab)
        required = replay_frame(start, end, width, None, True, True, seal_slab)
        try:
            debit.prepay(quote - (start == underquote_at), required)
        except Refused:
            failure = (start, "scanner quote")
            break
        if fault == (start, "cancel"):
            failure = fault
            break
        scratch = bytearray(FRAME_BYTES)
        frame = bytes_view[4 * start:4 * end]
        for left, stop, closes in intersections(start, end, width):
            for index, bits in lanes(frame, left - start, stop - start):
                try:
                    word = framed_q18(struct.pack("<I", bits))
                except ValueError:
                    # F32 × 2^18 becomes nonfinite at raw exponent 110,
                    # even when the input itself is finite.
                    exponent = (bits >> 23) & 255
                    failure = (start + index, "nonfinite" if exponent >= 127 + 110 else "range")
                    break
                struct.pack_into("<q", scratch, index * 8, word)
                low, high = min(low, word), max(high, word)
                l1 += abs(word)
                l2 += word * word
            if failure is not None:
                break
            if closes:
                max_l1, max_l2 = max(max_l1, l1), max(max_l2, l2)
                energy += l1 * l1
                l1 = l2 = 0
        if failure is not None:
            full.update(memoryview(scratch)[:8 * (failure[0] - start)])
            break
        payload = memoryview(scratch)[:8 * (end - start)]
        full.update(payload)
        if fault == (start, "write"):
            failure = fault
            break
        output.extend(payload)
        slab.update(payload)
        if seal_slab:
            digests.append(slab.digest())
            slab = hashlib.sha256()
    debit.retired = True
    stats = (low, high, max_l1, max_l2, energy, l1, l2)
    published = None if failure else (Fixture(raw, bytes(output)), (full.digest(), tuple(digests)))
    return published, len(output) // 8, full.digest(), stats, failure


def check_prefixes(quote_frame=frame_invoice, replay_frame=replay_invoice):
    checked = 0
    for width in (1, 3, 17, 131, FRAME_WORDS + 1):
        for start, end in ((0, 19), (FRAME_WORDS - 11, FRAME_WORDS + 19),
                           (FRAME_WORDS, 2 * FRAME_WORDS)):
            # All prefixes on small frames and the beginning/end of a full one.
            indices = range(start, end) if end - start < FRAME_WORDS else (
                start, start + 1, end - 2, end - 1
            )
            success = quote_frame(start, end, width, seal_slab=True)
            assert replay_frame(start, end, width, None, True, True, True) == success
            for index in indices:
                for reason in ("nonfinite", "range"):
                    fault = (index, reason)
                    quote = quote_frame(start, end, width, fault)
                    assert replay_frame(start, end, width, fault, False, True) == quote < success
                    checked += 1
            for entered in (False, True):
                quote = quote_frame(start, end, width, entered=entered, publish=False)
                assert replay_frame(start, end, width, None, False, entered) == quote < success
                checked += 1
    return checked


def check_generated():
    rows, width = 131, 131
    pattern = (0, 0x80000000, 1, 0x3EAAAAAB, 0xBEAAAAAB, 0x4A800000, 0xCA800000)
    bits = [pattern[i % len(pattern)] for i in range(rows * width)]
    bits[-1] = 0x80000000
    raw = struct.pack(f"<{len(bits)}I", *bits)
    raw_words = [struct.pack("<I", value) for value in bits]
    oracle = struct.pack(f"<{len(bits)}q", *map(oracle_q18, bits))
    cap = 10**12
    for odd_width in (1, 3, 17, FRAME_WORDS + 1):
        odd_rows = FRAME_WORDS // odd_width + 2
        words = [struct.pack("<I", pattern[i % len(pattern)]) for i in range(odd_rows * odd_width)]
        receipt, committed, digest, stats, failure = scan(b"".join(words), odd_rows, odd_width, Debit(cap))
        assert (receipt[0].encoded, stats, digest, failure, committed) == framed(words, odd_rows, odd_width)[:-1]
    result, offset, digest, stats, error = scan(raw, rows, width, Debit(cap))
    word_loop = framed(raw_words, rows, width)
    assert (oracle, stats, digest, error, offset) == word_loop[:-1]
    fixture, commitments = result
    assert fixture.encoded == oracle and digest == sha(oracle)
    assert commitments[1] == tuple(sha(oracle[i:i + SLAB_BYTES]) for i in range(0, len(oracle), SLAB_BYTES))

    final_start = len(bits) // FRAME_WORDS * FRAME_WORDS
    prior = sum(
        frame_invoice(i, i + FRAME_WORDS, width, seal_slab=(i + FRAME_WORDS) * 8 % SLAB_BYTES == 0)
        for i in range(0, final_start, FRAME_WORDS)
    )
    final_quote = frame_invoice(final_start, len(bits), width, seal_slab=True)
    for invalid, reason in ((0x7FC00000, "nonfinite"), (0x7F7FFFFF, "nonfinite"), (0x4A800001, "range")):
        bad_words = [*raw_words[:-1], struct.pack("<I", invalid)]
        debit = Debit(cap)
        receipt, offset, digest, stats, error = scan(b"".join(bad_words), rows, width, debit)
        old = framed(bad_words, rows, width)
        assert (stats, digest, error[0], offset) == old[1:-1]
        assert receipt is None and error == (len(bits) - 1, reason)
        assert debit.retired and debit.spent == prior + final_quote
    for reason in ("cancel", "write", "scanner quote"):
        debit = Debit(cap)
        receipt, offset, digest, _, error = scan(
            raw, rows, width, debit, fault=(final_start, reason),
            underquote_at=final_start if reason == "scanner quote" else None,
        )
        assert receipt is None and offset == final_start and error == (final_start, reason)
        assert digest == sha(oracle if reason == "write" else oracle[:offset * 8])
        assert debit.retired and debit.remaining + debit.spent == cap
        assert debit.spent == prior + (0 if reason == "scanner quote" else final_quote)
        rejects(lambda: debit.prepay(final_quote, final_quote), "scanner quote")

    def importer(backing, scanner=commitments):
        root = object()
        owner = Import(root, [backing], SLAB_BYTES)
        receipt = Receipt(root, 0, *backing, fixture, SLAB_BYTES, scanner=scanner)
        owner.accept(receipt)
        return owner

    def tied(lender, extent):
        # Consume eligibility before I/O. Rearm readout only after lookup
        # completes; a failed later slab cannot publish the private fold.
        next_edge = "lookup"

        def use(edge, consumer):
            nonlocal next_edge
            expected, next_edge = next_edge, None
            if expected is None or edge != expected:
                lender.cancel()
                raise Refused("tied eligibility")
            lender.consume(0, 0, extent, consumer)
            if edge == "lookup":
                next_edge = "readout"
            else:
                lender.cancel()

        return use

    with ExitStack() as stack:
        raw_file, encoded_file = backing = write_fixtures(stack.enter_context, [fixture])[0]
        owner = importer(backing)
        reads = []
        pread = os.pread

        def tracked(fd, size, start):
            data = pread(fd, size, start)
            reads.append((fd, start, size, id(data)))
            return data

        extent = len(oracle)
        expected = [(encoded_file.fileno(), i, min(SLAB_BYTES, extent - i))
                    for i in range(0, extent, SLAB_BYTES)]
        assert len(expected) == 2 and 0 < expected[-1][2] < SLAB_BYTES
        with patch.object(os, "pread", side_effect=tracked):
            lender, coverage, _ = owner.finish()
            assert coverage == [(2, extent)]
            use = tied(lender, extent)
            for edge in ("lookup", "readout"):
                def consume(view):
                    _, at, length, identity = reads[-1]
                    assert view.readonly and id(view.obj) == identity
                    assert view == memoryview(oracle)[at:at + length], edge

                use(edge, consume)
            rejects(lambda: use("readout", None), "tied eligibility")
        assert [record[:3] for record in reads] == expected * 3
        lender.cancel()
        rejects(lambda: lender.consume(0, 0, extent, None), "retired lender")

        # Cancellation and short read at the tail retire the importer even
        # after the full slab passed. There is no second attempt or lender.
        for reason in ("cancelled", "short read"):
            owner = importer(backing)
            attempted = []

            def refuse_tail(fd, length, at):
                attempted.append(at)
                if at == SLAB_BYTES:
                    if reason == "cancelled":
                        raise Refused(reason)
                    return pread(fd, length - 1, at)
                return pread(fd, length, at)

            with patch.object(os, "pread", side_effect=refuse_tail):
                rejects(owner.finish, reason)
            assert attempted == [0, SLAB_BYTES]
            rejects(owner.finish, "retired importer")

        # Signed-zero mutation leaves Q18 and extent unchanged.
        assert oracle_q18(bits[-1]) == oracle_q18(0)
        assert os.pwrite(raw_file.fileno(), bytes(4), len(raw) - 4) == 4
        rejects(lambda: importer(backing), "raw digest")
        assert os.pwrite(raw_file.fileno(), raw[-4:], len(raw) - 4) == 4
        owner = importer(backing, (bytes(32), commitments[1]))
        rejects(owner.finish, "tensor digest")
        rejects(owner.finish, "retired importer")
        lender, _, _ = importer(backing).finish()
        use = tied(lender, extent)
        use("lookup", lambda view: None)
        assert os.pwrite(encoded_file.fileno(), b"\x01", 0) == 1
        # Readout must reauthenticate even after successful lookup.
        callbacks = []
        rejects(lambda: use("readout", callbacks.append), "encoded window digest")
        assert not callbacks
        rejects(lambda: use("readout", None), "tied eligibility")
        assert os.pwrite(encoded_file.fileno(), oracle[:1], 0) == 1
        owner = importer(backing)
        assert os.pwrite(encoded_file.fileno(), b"\x01", extent - 1) == 1
        rejects(owner.finish, "encoded window digest")
        rejects(owner.finish, "retired importer")
    return {"rows": rows, "columns": width, "encoded_bytes": extent, "tail_bytes": expected[-1][2],
            "sha256": commitments[0].hex(), "physical_encoded_reads": len(reads)}


def ledger():
    census = qwen_4_plus_2_ledger()
    physical = census["joint_physical_read_sensitivity"]
    slab = census["authenticated_window_discriminator"]["arms_by_window_bytes"][SLAB_BYTES]
    matrices = qwen_4_plus_2_plain_matrices()
    lanes = sum(rows * columns for rows, columns in matrices)
    closes = sum(rows for rows, _ in matrices)
    frames = lanes // FRAME_WORDS
    assert all(rows * columns % FRAME_WORDS == 0 for rows, columns in matrices)
    spans = sum(
        rows + rows * columns // FRAME_WORDS - rows * columns // math.lcm(columns, FRAME_WORDS)
        for rows, columns in matrices
    )
    free_reads = physical["prior_room"] + physical["displaced_raw_fixture_debit"]
    omitted_driver_floor = 2 * 3 * YIELD * 2  # two visits through three slots; free iterator
    omitted_floor = lanes * (omitted_driver_floor + FIELD_WORK)
    assert (lanes, omitted_driver_floor, FIELD_WORK, omitted_floor, free_reads, OLD_ROW_TEST) == (
        471_941_120, 288, 160, 211_429_621_760, 170_988_052_737, 401
    )
    # Lower bound independent of the private Zip layout: two slice iterators
    # plus Enumerate's index. Give split/close/terminal work away for this test.
    driver_min = 2 * (3 * YIELD + 5 * WORD) * 2 + 2
    at_eight = physical["room_at_target_before_unaffected_open_terms"]
    assert lanes * (driver_min + FIELD_WORK - OLD_ROW_TEST) > at_eight

    # Compare homologous success loops. Everything else in the preceding
    # ledger, including Q/K and gamma and writer payload, stays carried.
    old_driver = frames * driver(FRAME_WORDS)
    new_driver = lanes * (4 * DRIVER_POOL + 2) + spans * (8 * DRIVER_POOL + 3)
    assert closes == 431_488 and frames == 115_220
    shared = lanes * PASS + closes * CLOSE
    splits = spans * (SPLIT + ADVANCE)
    quoted_word_loop = shared + old_driver + lanes * OLD_ROW_TEST
    quoted_span_loop = shared + new_driver + splits
    charged_before = census["partial_units"]["geometry_scan"]
    assert charged_before == 1411 * lanes + 762 * closes
    row_span_delta = quoted_span_loop - charged_before

    raw_bytes = physical["raw_physical_bytes"]
    eof_bytes = physical["encoded_eof_physical_bytes"]
    use_bytes = physical["encoded_use_physical_bytes_including_tied_head"]
    raw_frames = census["geometry"]["frames"]
    tensors = census["geometry"]["tensors"]
    eof_windows = slab["physical_eof"]["attempts"]
    loans = slab["use"]["attempts"]
    use_ranges = slab["use"]["ranges"]
    # Keep each kind of work visible. One scratch per pass/range, not per
    # read, under the modeled streaming owner; use brackets each loan with
    # observations, as in the generated Rust control.
    read_work = {
        "raw_read_destinations": raw_bytes,
        "independent_raw_sha": raw_bytes,
        "encoded_eof_read_destinations": eof_bytes,
        "encoded_eof_full_sha": eof_bytes,
        "encoded_eof_slab_sha": eof_bytes,
        "encoded_use_read_destinations": use_bytes,
        "encoded_use_slab_sha": use_bytes,
        "read_attempt_slots": 4096 * (raw_frames + eof_windows + loans),
        "identity_extent_and_authorization_slots": 4096 * (2 * raw_frames + 2 * tensors + 2 * loans),
        "scratch_init_and_wipe": 2 * (tensors * FRAME_BYTES // 2 + (tensors + use_ranges) * SLAB_BYTES),
        "scratch_typed_array_and_move_slots": ctl(FRAME_BYTES, 2) * tensors
        + ctl(2 * SLAB_BYTES, 2) * (tensors + use_ranges),
        "sha_update_slots": 4096 * (raw_frames + 2 * eof_windows + loans),
        "digest_finalize_and_compare_slots": (4096 + 32) * (2 * tensors + eof_windows + loans),
        "table_record_reads": 48 * (eof_windows + loans),
        "loan_and_release_slots": 2 * 4096 * loans,
        "pass_retirement_slots": 4096 * (2 * tensors + use_ranges),
    }
    issue = {
        "scanner_issued_slab_sha_byte_view": eof_bytes,
        "slab_sha_update_slots": 4096 * raw_frames,
        "slab_digest_finalize_slots": 4096 * eof_windows,
        "digest_table_record_writes": 48 * eof_windows,
    }
    # Payload scratch and successful full SHA already in the previous
    # ledger's scanner-view term. Typed scratch endpoints and wrapper/guard
    # slots are extra. The writer fixed minimum was already carried there.
    additional = {
        "scanner_scratch_typed_shells": frames * ctl(2 * FRAME_BYTES, 2),
        "scanner_frame_guard_fill_sha_and_write_slots": frames * 4 * 4096,
    }
    modeled_room = free_reads - row_span_delta - sum(read_work.values()) - sum(issue.values())
    modeled_room -= sum(additional.values())
    assert modeled_room < 0
    at_fixture_rate = 64 * (raw_bytes + eof_bytes + use_bytes)
    assert at_fixture_rate > census["live_units"]["cap"]
    return {
        "decision": "no-go; no qualified favorable read tariff or exact outer quote",
        "unmodified": {
            "lanes": lanes, "driver_min_work_per_lane": omitted_driver_floor,
            "field_work_per_lane": FIELD_WORK, "omitted_work_floor": omitted_floor,
            "free_read_room": free_reads, "free_read_deficit": omitted_floor - free_reads,
        },
        "row_span": {
            "frames": frames, "spans": spans, "row_closes": closes,
            "removed_work_per_lane": OLD_ROW_TEST, "driver_pool_bytes": DRIVER_POOL,
            "old_driver_work": old_driver, "new_driver_work": new_driver, "split_advance_work": splits,
            "row_close_work_including_referents": closes * CLOSE,
            "old_loop_work": quoted_word_loop, "new_loop_work": quoted_span_loop,
            "new_work_over_previously_charged_lane_partial": row_span_delta,
            "deficit_at_8_before_split_close_and_typed_controls":
                lanes * (driver_min + FIELD_WORK - OLD_ROW_TEST) - at_eight,
        },
        "unqualified_slot_sensitivity": {
            "read": read_work, "issue": issue, "extra_scanner": additional,
            "remaining": modeled_room,
        },
        "unchanged_64_per_byte_comparison": {
            "physical_bytes": raw_bytes + eof_bytes + use_bytes,
            "read_byte_work_alone": at_fixture_rate,
            "over_full_cap": at_fixture_rate - census["live_units"]["cap"],
        },
        "storage": {
            **physical["64MiB_owner_payload"],
            "encoded_disk": eof_bytes,
            "raw_disk": raw_bytes,
            "actual_digest_table_layout_if_48_byte_entries": 48 * eof_windows,
            "typed_32KiB_zeroizing_shells_union": 2 * FRAME_BYTES,
            "payload_union_plus_entry_overhead_and_extra_array_shell":
                physical["64MiB_owner_payload"]["one_owner_payload_union"] + 16 * eof_windows + FRAME_BYTES,
            "open": ["allocator, live owners, quote sponsorship and directory/backing retirement"],
        },
    }


if __name__ == "__main__":
    print(json.dumps({"ledger": ledger(), "prefix_checks": check_prefixes(),
                      "generated": check_generated()}, indent=2))
