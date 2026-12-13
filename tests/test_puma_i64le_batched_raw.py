"""Generated-only CPU regressions for PUMA raw receipt batching."""

import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

BENCHMARKS = Path(__file__).resolve().parents[1] / "examples" / "benchmarks"
with patch.object(sys, "path", [str(BENCHMARKS), *sys.path]):
    from puma_i64le_batched_raw import (
        CAP, RAW_FRAME, SLAB_BYTES, compare, fixture_work, generated_source, pinned_ledger, raw_window, traversal,
    )
    from puma_verified_frame_lender import Refused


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

    def test_backing_retirement_failure_or_cancellation_blocks_publication(self):
        length = len(self.tied.reference.encoded)
        for failure in ("cancelled", "backing retirement"):
            with self.subTest(failure=failure):
                observed_files = []

                def cancelled():
                    return failure == "cancelled" and bool(observed_files) and all(
                        file.closed for file in observed_files
                    )

                with traversal([self.tied], batched=True, cancel=cancelled) as (source, scope, files):
                    observed_files.extend(files[0])
                    source.adopt(scope, 0)
                    source.finish(scope)
                    self.assertIsNone(source.use(scope, "lookup"))
                    before = source.debit.spent
                    close = source._stack.close

                    def retire():
                        close()
                        if failure == "backing retirement":
                            raise OSError("injected retirement failure")

                    with patch.object(source._stack, "close", side_effect=retire) as close_once:
                        with self.assertRaisesRegex(Refused, failure):
                            source.use(scope, "readout")
                        self.assert_retired(source, scope, files, before + fixture_work(length, SLAB_BYTES))
                        close_once.assert_called_once_with()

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

                with patch.object(os, "pread", attempt), self.assertRaisesRegex(
                    Refused, "short read" if short_read else "scanner quote"
                ):
                    source.adopt(scope, 0)
                self.assertEqual(attempts, list(range(0, last, window)) + ([last] if short_read else []))
                spent = charge if short_read else charge - (4096 + 64 * (length - last))
                self.assert_retired(source, scope, files, spent)
                self.assertEqual(source.debit.remaining + source.debit.spent, credit)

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
