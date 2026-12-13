"""Generated-only CPU regressions for PUMA raw receipt batching."""

import gc
import os
import struct
import sys
import tempfile
import unittest
import weakref
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

BENCHMARKS = Path(__file__).resolve().parents[1] / "examples" / "benchmarks"
with patch.object(sys, "path", [str(BENCHMARKS), *sys.path]):
    from puma_i64le_batched_raw import (
        CAP, RAW_FRAME, SLAB_BYTES, Tensor, compare, fixture_work, generated_source, pinned_ledger, raw_window, traversal,
    )
    from puma_i64le_checked_cursor import (
        check_prefixes, checked_scan, cursor_lanes, cursor_quote, cursor_replay,
        expected_pass, fixture_breakdown, generated, pinned, trace_pass,
    )
    from puma_i64le_row_span_quote import Debit, scan
    from puma_scanner_geometry import FRAME_WORDS
    from puma_verified_frame_lender import BackingSponsor, Refused, confirm_backing_release


class BatchedRawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batched = generated_source(1081, 263)
        cls.tied = generated_source(131, 131)
        cls.tail = generated_source(1, 7, "tail")

    def assert_retired(self, source, scope, files, spent):
        self.assertTrue(source.debit.retired)
        self.assertTrue(all(file.closed for pair in files for file in pair))
        with self.assertRaisesRegex(Refused, "retired traversal"):
            source.finish(scope)
        with self.assertRaisesRegex(Refused, "retired traversal"):
            source.use(scope, "readout")
        self.assertEqual(source.debit.spent, spent)

    def test_measured_bytes_and_charges_and_pinned_gap(self):
        arms = compare(self.batched)["arms"]
        old, new = arms["f3094461"], arms["batched"]
        self.assertEqual((old["raw_attempts"], new["raw_attempts"], new["raw_tail"]), (70, 35, 23_100))
        self.assertEqual((old["encoded_tail"], new["encoded_attempts"]), (46_200, 54))
        self.assertEqual(old["physical_bytes"], new["physical_bytes"])
        self.assertEqual(old["work"] - new["work"], 77_824)
        self.assertEqual(raw_window(len(self.tail.reference.raw)), RAW_FRAME)
        pinned = pinned_ledger()
        self.assertEqual(pinned["batched_raw_attempts"], 17_548)
        self.assertEqual(pinned["fixture_work_saved"], 379_654_144)
        self.assertEqual(pinned["fixed_64_byte_only_over_full_cap"], 24_663_650_304)
        self.assertGreater(pinned["unqualified_slot_deficit"], 0)

    def test_scope_refusal_after_lookup_preserves_debits(self):
        for field, value in (("root", object()), ("directory", object()), ("request", object()),
                             ("role", 2), ("epoch", 5)):
            with self.subTest(field=field), traversal([self.tied], batched=True) as (source, scope, files):
                source.adopt(scope, 0)
                source.finish(scope)
                self.assertIsNone(source.use(scope, "lookup"))
                spent = source.debit.spent
                with patch.object(os, "pread") as io, self.assertRaisesRegex(Refused, "authority or order"):
                    source.use(replace(scope, **{field: value}), "readout")
                io.assert_not_called()
                self.assert_retired(source, scope, files, spent)

    def test_order_alias_replay_and_incomplete_eof(self):
        for case in ("wrong ordinal", "wrong key", "wrong shape", "alias", "replay", "incomplete"):
            with self.subTest(case=case), tempfile.TemporaryFile() as alias:
                with traversal([self.tied, self.tail], batched=True) as (source, scope, files):
                    expected = "receipt order"
                    operation = lambda: source.adopt(scope, 1)
                    if case == "wrong key" or case == "wrong shape":
                        source._receipts[1].root = (
                            (scope, "wrong", (1, 7)) if case == "wrong key" else (scope, "tail", (7, 1))
                        )
                        source.adopt(scope, 0)
                        expected = "receipt binding"
                    if case == "alias":
                        alias.write(self.tail.reference.encoded)
                        alias.flush()
                        source._receipts[1].files = files[1][0], alias
                        source.adopt(scope, 0)
                        expected = "receipt binding"
                    if case in ("replay", "incomplete"):
                        source.adopt(scope, 0)
                        if case == "replay":
                            operation = lambda: source.adopt(scope, 0)
                        else:
                            operation = lambda: source.finish(scope)
                            expected = "incomplete EOF"
                    spent = source.debit.spent
                    with patch.object(os, "pread") as io, self.assertRaisesRegex(Refused, expected):
                        operation()
                    io.assert_not_called()
                    self.assert_retired(source, scope, files, spent)

    def test_manifest_requires_unique_keys_and_exactly_one_tied_first(self):
        for tensors in ([], [self.tail], [self.tail, self.tied], [self.tied, self.tied],
                        [self.tied, self.tail, self.tail], [self.tied, replace(self.tail, key="")]):
            with self.subTest(keys=[tensor.key for tensor in tensors]):
                with patch.object(os, "pread") as io, self.assertRaisesRegex(Refused, "manifest keys"):
                    with traversal(tensors, batched=True):
                        self.fail("invalid manifest was admitted")
                io.assert_not_called()
        with traversal([self.tied, self.tail], batched=True) as (source, scope, files):
            source.adopt(scope, 0)
            source.adopt(scope, 1)
            source.finish(scope)
            self.assertIsNone(source.use(scope, "lookup"))
            self.assertIsNotNone(source.use(scope, "readout"))
            self.assert_retired(source, scope, files, source.debit.spent)

    def test_backing_retirement_and_exact_readout_prefix(self):
        length = len(self.tied.reference.encoded)
        for case in ("before", "after", "no confirmation", "cancelled", "success"):
            with self.subTest(case=case):
                sponsor = BackingSponsor()
                cancelled = False
                unconfirmed = case in ("before", "no confirmation")
                with traversal([self.tied, self.tail], batched=True, sponsor=sponsor,
                               cancel=lambda: cancelled) as (source, scope, files):
                    source.adopt(scope, 0)
                    source.adopt(scope, 1)
                    source.finish(scope)
                    self.assertIsNone(source.use(scope, "lookup"))
                    before = source.debit.spent
                    first, second = files[0][1], files[1][1]
                    close = first.close
                    owner = source._backing

                    def retire():
                        nonlocal cancelled
                        self.assertTrue(source.debit.retired)
                        self.assertEqual(sponsor.owners, (owner,))
                        if case == "before":
                            raise OSError("before close")
                        if case != "no confirmation":
                            close()
                        sponsor.confirm_releases()
                        self.assertTrue(sponsor.holds(owner))
                        if case == "after":
                            raise OSError("after close")
                        cancelled = case == "cancelled"

                    with patch.object(first, "close", side_effect=retire) as close_once:
                        with trace_pass(source, (*files[0], *files[1])) as events:
                            if case == "success":
                                lookup, readout = source.use(scope, "readout")
                                self.assertEqual(lookup, readout)
                            else:
                                reason = "cancelled" if case == "cancelled" else "backing retirement"
                                with self.assertRaisesRegex(Refused, reason):
                                    source.use(scope, "readout")
                            with self.assertRaisesRegex(Refused, "retired traversal"):
                                source.use(scope, "readout")
                        source.close()
                        close_once.assert_called_once_with()
                    self.assertTrue(second.closed)  # a failed first close cannot strand a later backing
                    self.assertEqual(first.closed, not unconfirmed)
                    expected = expected_pass("readout", length, SLAB_BYTES)
                    expected["close_attempts"] = 2
                    expected["backings_retired"] = 1 if unconfirmed else 2
                    expected["owner_retirements"] = 0 if unconfirmed else 1
                    self.assertEqual(events, expected)
                    units = sum(fixture_breakdown(events, SLAB_BYTES).values())
                    self.assertEqual(units, fixture_work(length, SLAB_BYTES))
                    self.assertEqual(source.debit.spent, before + units)
                    self.assertEqual(source.debit.spent + source.debit.remaining, CAP)

                if unconfirmed:
                    del owner, source  # The supervisor, not the traversal, keeps the owner alive.
                    sponsor.confirm_releases()
                    self.assertEqual(len(sponsor.owners), 1)
                    retained, = sponsor.owners
                    self.assertIs(retained.scope, scope)
                    self.assertTrue(retained.debit.retired)
                    self.assertEqual(retained.debit.spent, before + units)
                    self.assertEqual(retained.pending, 1)
                    close()  # External test cleanup; guard does not retry.
                    sponsor.confirm_releases()
                self.assertEqual(sponsor.owners, ())

    def test_raw_close_failure_consumes_receipt_and_preserves_backing_sponsor(self):
        length = len(self.tied.reference.raw)
        sponsor = BackingSponsor()
        with traversal([self.tied], batched=True, sponsor=sponsor) as (source, scope, files):
            raw, encoded = files[0]
            close = raw.close
            with patch.object(raw, "close", side_effect=OSError("before raw close")) as close_once:
                with trace_pass(source, files[0]) as events, self.assertRaisesRegex(Refused, "backing retirement"):
                    source.adopt(scope, 0)
                with self.assertRaisesRegex(Refused, "retired traversal"):
                    source.adopt(scope, 0)
                close_once.assert_called_once_with()
            expected = expected_pass("raw", length, RAW_FRAME)
            expected.update(close_attempts=1, logical_burns=1)
            self.assertEqual(events, expected)
            self.assertEqual(source.debit.spent, sum(fixture_breakdown(events, RAW_FRAME).values()))
        self.assertFalse(raw.closed)
        self.assertTrue(encoded.closed)
        self.assertTrue(sponsor.holds(source._backing))
        close()
        sponsor.confirm_releases()
        self.assertFalse(sponsor.holds(source._backing))

    def test_transient_sponsor_survives_gc_until_backing_release_is_confirmed(self):
        def fail_raw_close():
            with traversal([self.tied], batched=True, sponsor=BackingSponsor()) as (source, scope, files):
                raw, encoded = files[0]
                with patch.object(raw, "close", side_effect=OSError("before raw close")) as attempt:
                    with self.assertRaisesRegex(Refused, "backing retirement"):
                        source.adopt(scope, 0)
                    attempt.assert_called_once_with()
                self.assertTrue(encoded.closed)
                owner = source._backing
                return raw, tuple(map(weakref.ref, (owner, owner._sponsor, scope, source.debit)))

        raw, refs = fail_raw_close()
        self.addCleanup(confirm_backing_release, raw)
        self.addCleanup(raw.close)
        with patch.object(raw, "close", side_effect=AssertionError("unexpected close retry")) as attempt:
            confirm_backing_release(raw)
            gc.collect()
            self.assertFalse(raw.closed)
            attempt.assert_not_called()
            owner_ref, sponsor_ref, scope_ref, debit_ref = refs
            self.assertIsNotNone(owner_ref())
            self.assertTrue(sponsor_ref().holds(owner_ref()))
            self.assertIs(owner_ref().scope, scope_ref())
            self.assertIs(owner_ref().debit, debit_ref())
            self.assertTrue(debit_ref().retired)
            self.assertEqual(debit_ref().spent, fixture_work(len(self.tied.reference.raw), RAW_FRAME))

        raw.close()
        confirm_backing_release(raw)
        confirm_backing_release(raw)  # Confirmation is idempotent.
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_invalid_readout_buffers_refuse_before_length_hash_or_authorized_use(self):
        class BytesSubclass(bytes):
            def __len__(self):
                raise AssertionError("untrusted length hook")

        class Malformed:
            def __init__(self, _):
                pass

            def __len__(self):
                raise AssertionError("untrusted length hook")

        encoded_length = len(self.tied.reference.encoded)
        for factory in (bytearray, BytesSubclass, Malformed):
            for offset in (0, SLAB_BYTES):
                with self.subTest(buffer=factory.__name__, offset=offset):
                    invalid = None
                    mutated = False
                    read = os.pread

                    def pread(fd, count, position):
                        nonlocal invalid
                        data = read(fd, count, position)
                        if position == offset:
                            invalid = factory(data)
                            return invalid
                        return data

                    def authorize(phase, position, _):
                        nonlocal mutated
                        if phase == "readout" and position is None and type(invalid) is bytearray:
                            invalid[0] ^= 1
                            mutated = True

                    with traversal([self.tied], batched=True, authorize=authorize) as (source, scope, files):
                        source.adopt(scope, 0)
                        source.finish(scope)
                        self.assertIsNone(source.use(scope, "lookup"))
                        before = source.debit.spent
                        with patch.object(os, "pread", pread), trace_pass(source, files[0]) as events:
                            with self.assertRaisesRegex(Refused, "invalid read buffer"):
                                source.use(scope, "readout")
                        self.assertIsNotNone(invalid)
                        self.assertFalse(mutated)
                        self.assertIsNone(source._lookup)
                        complete = offset // SLAB_BYTES
                        requested = min(offset + SLAB_BYTES, encoded_length)
                        spent = 64 * requested + 4096 * (complete + 2) + 4 * SLAB_BYTES
                        self.assertEqual(events, Counter(
                            observations=2 * complete + 1, read_attempts=complete + 1,
                            requested_bytes=requested, read_bytes=offset, invalid_read_buffers=1,
                            sha_one_shot_bytes=offset, sha_one_shot_inputs=complete, sha_finalizations=complete,
                            debits=complete + 2, charged_units=spent, close_attempts=1,
                            backings_retired=1, logical_burns=1, owner_retirements=1,
                        ))
                        self.assertEqual(sum(fixture_breakdown(events, SLAB_BYTES).values()), spent)
                        self.assert_retired(source, scope, files, before + spent)
                        self.assertEqual(source.debit.spent + source.debit.remaining, CAP)

    def test_reentrant_raw_close_cannot_detach_sponsor_or_publish(self):
        sponsor = BackingSponsor()
        with traversal([self.tied], batched=True, sponsor=sponsor) as (source, scope, files):
            raw, _ = files[0]
            close = raw.close

            def reenter():
                close()
                # The file says closed, but the consuming callback has not
                # returned. Even reentrant retirement cannot detach custody yet.
                with self.assertRaisesRegex(Refused, "backing retirement"):
                    source.close()
                sponsor.confirm_releases()
                self.assertTrue(sponsor.holds(source._backing))

            with patch.object(raw, "close", side_effect=reenter) as attempt:
                with self.assertRaisesRegex(Refused, "retired traversal"):
                    source.adopt(scope, 0)
                attempt.assert_called_once_with()
            self.assertFalse(sponsor.holds(source._backing))
            self.assertFalse(source._adopted)
            self.assert_retired(source, scope, files, fixture_work(len(self.tied.reference.raw), RAW_FRAME))

    def test_signed_zero_change_refuses_after_full_raw_debit(self):
        reference = self.batched.reference
        length = len(reference.raw)
        self.assertEqual(reference.raw[-4:], b"\x00\x00\x00\x80")
        self.assertEqual(reference.encoded[-8:], bytes(8))
        with traversal([self.batched], batched=True) as (source, scope, files):
            self.assertEqual(os.pwrite(files[0][0].fileno(), bytes(4), length - 4), 4)
            with self.assertRaisesRegex(Refused, "raw digest"):
                source.adopt(scope, 0)
            self.assert_retired(source, scope, files, fixture_work(length, raw_window(length)))

    def test_short_read_and_credit_refuse_without_retry(self):
        length = len(self.batched.reference.raw)
        window = raw_window(length)
        charge = fixture_work(length, window)
        last = length // window * window
        for short_read in (False, True):
            credit = CAP if short_read else charge - 1
            with self.subTest(short_read=short_read), traversal(
                [self.batched], batched=True, credit=credit
            ) as (source, scope, files):
                read = os.pread
                attempts = []

                def attempt(fd, count, offset):
                    attempts.append(offset)
                    return read(fd, count - (offset == last), offset)

                with patch.object(os, "pread", attempt), trace_pass(source, files[0]) as events:
                    with self.assertRaisesRegex(Refused, "short read" if short_read else "scanner quote"):
                        source.adopt(scope, 0)
                self.assertEqual(attempts, list(range(0, last, window)) + ([last] if short_read else []))
                spent = charge if short_read else charge - (4096 + 64 * (length - last))
                complete = last // window
                self.assertEqual(events, Counter(
                    observations=2 * complete + 1,
                    read_attempts=complete + short_read,
                    requested_bytes=length if short_read else last,
                    read_bytes=length - 1 if short_read else last,
                    sha_stream_bytes=last, sha_updates=complete,
                    debits=1 + complete + short_read, charged_units=spent,
                    close_attempts=2, backings_retired=2, logical_burns=1, owner_retirements=1,
                ))
                self.assertEqual(sum(fixture_breakdown(events, window).values()), spent)
                self.assert_retired(source, scope, files, spent)
                self.assertEqual(source.debit.remaining + source.debit.spent, credit)

    def test_setup_refusal_burns_root_without_read_hash_or_debit(self):
        credit = 4096 + 4 * RAW_FRAME - 1
        with traversal([self.tied], batched=True, credit=credit) as (source, scope, files):
            with trace_pass(source, files[0]) as events, self.assertRaisesRegex(Refused, "scanner quote"):
                source.adopt(scope, 0)
            self.assertEqual(events, Counter(
                close_attempts=2, backings_retired=2, logical_burns=1, owner_retirements=1,
            ))
            self.assertEqual(sum(fixture_breakdown(events, RAW_FRAME).values()), 0)
            self.assertEqual(source.debit.remaining, credit)
            self.assert_retired(source, scope, files, 0)

    def test_eof_validates_census_extent_and_both_digests(self):
        for case in ("census", "shorter", "trailing", "slab", "full"):
            with self.subTest(case=case), traversal([self.tied], batched=True) as (source, scope, files):
                source.adopt(scope, 0)
                file, length, digest, slabs = source._adopted[0]
                before = source.debit.spent
                expected_work = 4096 + 4 * SLAB_BYTES
                if case == "census":
                    source._adopted[0] = file, length, digest, slabs[:-1]
                    expected_work = 0
                    expected = "slab census"
                elif case in ("shorter", "trailing"):
                    file.truncate(length + (1 if case == "trailing" else -1))
                    expected = "extent"
                else:
                    if case == "slab":
                        self.assertEqual(os.pwrite(file.fileno(), b"\x01", length - 1), 1)
                    else:
                        source._adopted[0] = file, length, bytes(32), slabs
                    expected = "slab digest" if case == "slab" else "tensor digest"
                    expected_work = fixture_work(length, SLAB_BYTES)
                with self.assertRaisesRegex(Refused, expected):
                    source.finish(scope)
                self.assert_retired(source, scope, files, before + expected_work)

    def test_late_corruption_after_lookup_refuses_readout(self):
        with traversal([self.tied], batched=True) as (source, scope, files):
            source.adopt(scope, 0)
            self.assertTrue(files[0][0].closed)
            source.finish(scope)
            self.assertIsNone(source.use(scope, "lookup"))
            before = source.debit.spent
            length = len(self.tied.reference.encoded)
            self.assertEqual(os.pwrite(files[0][1].fileno(), b"\x01", length - 1), 1)
            with self.assertRaisesRegex(Refused, "slab digest"):
                source.use(scope, "readout")
            self.assert_retired(source, scope, files, before + fixture_work(length, SLAB_BYTES))

    def test_cancellation_after_authorization_and_terminal_observation(self):
        for phase in ("raw", "eof", "readout"):
            with self.subTest(phase=phase):
                cancelled = False

                def authorize(current, offset, length):
                    nonlocal cancelled
                    cancelled |= current == phase and offset not in (None, 0)

                with traversal([self.tied], batched=True, cancel=lambda: cancelled,
                               authorize=authorize) as (source, scope, files):
                    if phase != "raw":
                        source.adopt(scope, 0)
                    if phase == "readout":
                        source.finish(scope)
                        source.use(scope, "lookup")
                    before = source.debit.spent
                    window = RAW_FRAME if phase == "raw" else SLAB_BYTES
                    action = {"raw": lambda: source.adopt(scope, 0), "eof": lambda: source.finish(scope),
                              "readout": lambda: source.use(scope, "readout")}
                    with patch.object(os, "pread", wraps=os.pread) as io:
                        with self.assertRaisesRegex(Refused, "cancelled"):
                            action[phase]()
                    self.assertEqual([call.args[2] for call in io.call_args_list], [0])
                    self.assert_retired(source, scope, files, before + 2 * 4096 + 68 * window)

        # Cancellation becomes visible only after the final extent observation
        # returns; being past the last read grants no publication authority.
        cancelled = False
        with traversal([self.tied], batched=True, cancel=lambda: cancelled) as (source, scope, files):
            source.adopt(scope, 0)
            source.finish(scope)
            source.use(scope, "lookup")
            before = source.debit.spent
            length = len(self.tied.reference.encoded)
            observe = source._identity
            observations = 0

            def identity(file, extent):
                nonlocal observations, cancelled
                result = observe(file, extent)
                observations += 1
                cancelled = observations == 4  # two observations per slab
                return result

            with patch.object(source, "_identity", identity), self.assertRaisesRegex(Refused, "cancelled"):
                source.use(scope, "readout")
            self.assert_retired(source, scope, files, before + fixture_work(length, SLAB_BYTES))


class CheckedCursorTests(unittest.TestCase):
    def test_prefix_replay_and_same_root_costs(self):
        self.assertEqual(check_prefixes(cursor_quote, cursor_replay), 560)
        result = generated()
        self.assertLess(result["cursor_work"], result["row_span_work"])
        phases = result["same_root_fixture"]
        self.assertEqual([p["events"]["read_attempts"] for p in phases.values()], [5, 2, 2, 2])
        self.assertEqual([p["events"]["sha_finalizations"] for p in phases.values()], [1, 3, 2, 2])
        self.assertEqual(phases["readout"]["events"]["owner_retirements"], 1)
        self.assertEqual(sum(p["events"]["read_bytes"] for p in phases.values()), 7 * 4 * 131 * 131)
        ledger = pinned()
        self.assertEqual(ledger["cursor_work_saved"], 10_539_174_880)
        self.assertEqual(ledger["batched_unqualified_slot_deficit_after_cursor"], 45_702_177_527)
        self.assertEqual(ledger["fixed_read_byte_floor_over_full_cap"], 24_663_650_304)

    def test_cursor_geometry_is_checked_without_visiting_a_lane(self):
        for raw, left, right in ((b"x", 0, 1), (bytes(4), -1, 1), (bytes(4), 0, 2),
                                 (bytes(4), 0, 0), (bytes(4 * (FRAME_WORDS + 1)), 0, 1)):
            events = Counter()
            with self.subTest(length=len(raw), left=left, right=right), self.assertRaisesRegex(Refused, "cursor span"):
                next(cursor_lanes(raw, left, right, events))
            self.assertFalse(events)
        debit = Debit(CAP)
        with self.assertRaisesRegex(Refused, "scanner geometry"):
            checked_scan(bytes(4), 0, 1, debit)
        self.assertTrue(debit.retired)
        self.assertEqual(debit.spent, 0)

    def test_bad_lane_cancel_write_and_one_short_do_not_issue(self):
        rows, columns = 131, 131
        tensor = generated_source(rows, columns)
        raw = tensor.reference.raw
        start = (rows * columns // FRAME_WORDS) * FRAME_WORDS
        for bits, reason in ((0x7FC00000, "nonfinite"), (0x7F7FFFFF, "nonfinite"), (0x4A800001, "range")):
            data = raw[:-4] + struct.pack("<I", bits)
            debit, events = Debit(CAP), Counter()
            with self.subTest(bits=bits):
                result = checked_scan(data, rows, columns, debit, events=events)
                self.assertEqual(result, scan(data, rows, columns, Debit(CAP)))
                self.assertIsNone(result[0])
                self.assertEqual(result[-1], (rows * columns - 1, reason))
                self.assertEqual(events["lane_reads"], rows * columns)
                self.assertEqual(events["successful_advances"], rows * columns - 1)
                self.assertEqual(events["terminal_tests"], events["span_entries"] - 1)
                self.assertTrue(debit.retired)
        for reason in ("cancel", "write", "scanner quote"):
            debit, events = Debit(CAP), Counter()
            options = {"underquote_at": start} if reason == "scanner quote" else {"fault": (start, reason)}
            with self.subTest(reason=reason):
                result = checked_scan(raw, rows, columns, debit, events=events, **options)
                self.assertEqual(result, scan(raw, rows, columns, Debit(CAP), **options))
                self.assertIsNone(result[0])
                self.assertEqual(result[-1], (start, reason))
                self.assertEqual(events["lane_reads"], rows * columns if reason == "write" else start)
                self.assertEqual(debit.remaining + debit.spent, CAP)
                self.assertTrue(debit.retired)

    def test_same_root_trace_shows_readout_rehash_and_failure_retirement(self):
        rows, columns = 131, 131
        reference = generated_source(rows, columns).reference
        receipt, *_ = checked_scan(reference.raw, rows, columns, Debit(CAP))
        with traversal([Tensor("tied", (rows, columns), *receipt)], batched=True) as (source, scope, files):
            source.adopt(scope, 0)
            source.finish(scope)
            self.assertIsNone(source.use(scope, "lookup"))
            length = len(reference.encoded)
            before = source.debit.spent
            self.assertEqual(os.pwrite(files[0][1].fileno(), b"\x01", length - 1), 1)
            with trace_pass(source, files[0]) as events:
                with self.assertRaisesRegex(Refused, "slab digest"):
                    source.use(scope, "readout")
            self.assertEqual(events, Counter(
                read_attempts=2, requested_bytes=length, read_bytes=length, observations=3,
                sha_one_shot_bytes=length, sha_one_shot_inputs=2, sha_finalizations=2,
                owner_retirements=1, backings_retired=1, close_attempts=1, logical_burns=1,
                debits=3, charged_units=fixture_work(length, SLAB_BYTES),
            ))
            self.assertEqual(source.debit.spent, before + fixture_work(length, SLAB_BYTES))
            self.assertTrue(source.debit.retired)
            with self.assertRaisesRegex(Refused, "retired traversal"):
                source.use(scope, "readout")
