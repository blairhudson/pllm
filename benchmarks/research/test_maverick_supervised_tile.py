"""Non-native tests: python -B -m unittest benchmarks.research.test_maverick_supervised_tile."""

from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from . import maverick_supervised_tile as control


PIN = "02" * 32


class WorkerFixture:
    files = (b"config", b"complete index", b"original shard and unused extent")
    _raw_disk_bytes = sum(map(len, files))

    def __init__(self):
        self.candidates = [bytearray() for _ in self.files]
        self.slot = SimpleNamespace(closed=False)
        self.sealed = False
        self.prove_retirement = True
        self.verify_calls = 0
        self.close_calls = 0

    def _test_maverick_prepare_fixture(self, pin):
        if pin.hex() != PIN:
            raise ValueError("unapproved fixture")
        return self

    def _retain(self, native):
        assert native is self

    def _end_operation(self):
        pass

    def _admit_disk_inflight(self):
        pass

    def _test_raw_inventory(self, file):
        data = self.files[file]
        return len(data), sha256(data).digest(), 9

    def _test_raw_chunk(self, file, offset):
        return self.files[file][offset:offset + 17]

    def append(self, file, offset, chunk):
        assert len(self.candidates[file]) == offset
        self.candidates[file].extend(chunk)

    def finish(self):
        assert tuple(self.candidates) == self.files
        self.sealed = True

    def _test_maverick_tile(self, pin, late_fault):
        assert self.sealed and pin.hex() == PIN
        self.verify_calls += 1
        if late_fault:
            raise ValueError("late cancellation")
        return list(control._expected_dots())

    def close(self):
        self.close_calls += 1
        self.slot.closed = True

    def _close_preserving(self, error):
        self.close()

    def _test_raw_snapshot(self):
        if not self.prove_retirement:
            return (4, 1, 1, 0, 0, 0, 0, 1, 1, 9)
        return (5, 0, 0, 0, 0, 0, 0, 1, 0, 0)

    def run(self, pin=PIN, *, late_fault=False):
        return control._run_owned_worker(
            bytes.fromhex(pin), late_fault, self, lambda: self.slot, lambda slot: self,
        )


class SupervisedTileTests(unittest.TestCase):
    def test_worker_exact_inventory_and_retirement(self):
        fixture = WorkerFixture()
        self.assertEqual(fixture.run(), {
            "approval": PIN, "verified_dots": 128, "source_retired": True,
        })
        self.assertEqual(fixture.close_calls, 1)
        self.assertEqual(fixture.verify_calls, 1)

    def test_missing_approval_does_not_start_supervisor(self):
        with patch.object(control, "_resource_scope") as scope:
            with self.assertRaisesRegex(ValueError, "select"):
                control.run(None)
            scope.assert_not_called()

    def test_wrong_approval_never_reads_inventory(self):
        fixture = WorkerFixture()
        fixture._test_raw_inventory = Mock(side_effect=AssertionError("read"))
        with self.assertRaisesRegex(ValueError, "unapproved"):
            fixture.run("03" * 32)
        fixture._test_raw_inventory.assert_not_called()
        self.assertEqual(fixture.close_calls, 1)

    def test_corrupted_tail_cannot_seal(self):
        fixture = WorkerFixture()
        original = fixture._test_raw_chunk
        fixture._test_raw_chunk = lambda file, offset: (
            b"x" + original(file, offset)[1:] if file == 2 and offset == 17
            else original(file, offset)
        )
        with self.assertRaisesRegex(ValueError, "file identity"):
            fixture.run()
        self.assertFalse(fixture.sealed)
        self.assertEqual(fixture.close_calls, 1)

    def test_late_fault_and_unproven_retirement_return_no_ack(self):
        for late_fault, prove_retirement in [(True, True), (False, False)]:
            with self.subTest(late_fault=late_fault):
                fixture = WorkerFixture()
                fixture.prove_retirement = prove_retirement
                with self.assertRaisesRegex(ValueError, "late cancellation|retirement unproven"):
                    fixture.run(late_fault=late_fault)
                self.assertEqual(fixture.verify_calls, 1)
                self.assertEqual(fixture.close_calls, 1)

    def test_report_requires_worker_ack_and_supervisor_success(self):
        ack = (
            b'{"approval": "' + PIN.encode()
            + b'", "verified_dots": 128, "source_retired": true}\n'
        )
        for stdout, status, late_fault, terminal_failure in [
            (b"", 1, False, False),  # wrong approval or uncertain retirement
            (b"", 1, True, False),   # actual late fault
            (ack, 0, True, False),   # even a purported fault-run ACK is refused
            (ack, 0, False, True),   # owner ACK cannot authorize publication
            (ack, 0, False, False),
        ]:
            with self.subTest(status=status, late_fault=late_fault, terminal_failure=terminal_failure):
                scope = Mock()
                scope._scopefull.records = {"retire": "retire"}
                scope.launch.return_value.returncode = status
                scope.communicate.return_value = stdout, b""
                scope.freeze_diagnostics.return_value = {"healthy": True}
                if terminal_failure:
                    scope.finish.side_effect = ValueError("supervisor failure")
                with patch.object(control, "_resource_scope", return_value=scope):
                    if status or late_fault or terminal_failure:
                        with self.assertRaises(ValueError):
                            control.run(PIN, late_fault=late_fault)
                        scope._success_handoff.assert_not_called()
                        scope._scopefull.fail.assert_called_once()
                    else:
                        report = control.run(PIN)
                        self.assertEqual(report["verified_dots"], 128)
                        self.assertTrue(report["source_retired"])
                        scope._success_handoff.assert_called_once()
