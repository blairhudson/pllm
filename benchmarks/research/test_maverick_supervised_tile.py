"""Non-native tests: python -B -m unittest benchmarks.research.test_maverick_supervised_tile."""

from hashlib import sha256
from io import BytesIO
import sys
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
            raise ValueError("generated Maverick cancelled after lift")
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
    def test_unsupported_profile_stops_before_supervision(self):
        with (patch.object(control.platform, "machine", return_value="x86_64"),
              patch.object(control.subprocess, "Popen") as spawn,
              self.assertRaisesRegex(ValueError, "unsupported generated tile resource profile")):
            control.run(PIN)
        spawn.assert_not_called()

    def test_generated_launch_floor_rejects_before_worker_creation(self):
        from pllm._benchmark_contract import RESOURCE_AVAILABILITY
        from pllm.runtime import benchmark_resources, host_swap

        # Build a structurally valid sample one page below launch admission,
        # while still above the ongoing reserve.
        page = 16384
        available = (3 << 30) - page
        observation = dict(
            schema="pllm.host_swap_observation.v1", abi=host_swap.ABI,
            counter_source=host_swap.COUNTER_SOURCE,
            available_estimate_source=RESOURCE_AVAILABILITY, free_source=host_swap.FREE_SOURCE,
            page_size_source=host_swap.PAGE_SOURCE, headroom_metric="available_estimate_bytes",
            page_bytes=page, free_count_including_speculative=available // page,
            inactive_count=0, speculative_count=0, free_bytes=available,
            available_estimate_bytes=available, physical_total_bytes=32 << 30,
            swap_used_bytes=0, swapout_pages=0, swapout_bytes=0, pageout_bytes_diagnostic=0,
            pressure="normal",
        )
        with (patch.object(sys, "platform", "darwin"),
              patch.object(sys, "version_info", (3, 13)),
              patch.object(sys, "abiflags", "", create=True),
              patch.object(control.platform, "machine", return_value="arm64"),
              patch.object(host_swap, "host_snapshot", return_value=observation),
              patch.object(benchmark_resources.ExecutionResourceScope, "launch") as launch,
              patch("builtins.print") as output,
              patch.object(sys, "argv", ["tile", "--approval", PIN])):
            scope = control._resource_scope()
            with (patch.object(control, "_resource_scope", return_value=scope),
                  self.assertRaisesRegex(
                      benchmark_resources.ResourcePolicyViolation, "phase=launch",
                  )):
                control.main()
        policy = scope.policy
        self.assertEqual(policy.launch_available_bytes, 3 << 30)
        self.assertEqual(policy.ongoing_available_bytes, 2 << 30)
        self.assertEqual(policy.aggregate_rss_bytes, 8 << 30)
        self.assertEqual(policy.allowed_swap_growth_bytes, 0)
        self.assertEqual(policy.interval_seconds, 0.1)
        self.assertEqual(policy.availability_identity, RESOURCE_AVAILABILITY)
        launch.assert_not_called()
        output.assert_not_called()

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

    def test_late_fault_retires_and_returns_no_report(self):
        fixture = WorkerFixture()
        self.assertIsNone(fixture.run(late_fault=True))
        self.assertEqual(fixture.verify_calls, 1)
        self.assertEqual(fixture.close_calls, 1)
        self.assertTrue(fixture.slot.closed)

    def test_unproven_retirement_rejects_both_paths(self):
        for late_fault in (False, True):
            with self.subTest(late_fault=late_fault):
                fixture = WorkerFixture()
                fixture.prove_retirement = False
                with self.assertRaisesRegex(ValueError, "retirement unproven"):
                    fixture.run(late_fault=late_fault)
                self.assertEqual(fixture.verify_calls, 1)
                self.assertEqual(fixture.close_calls, 1)

    def test_late_fault_requires_exact_native_cancellation_and_closed_slot(self):
        fixture = WorkerFixture()
        fixture.finish = Mock(side_effect=ValueError("generated Maverick cancelled after lift"))
        with self.assertRaisesRegex(ValueError, "cancelled after lift"):
            fixture.run(late_fault=True)
        self.assertEqual(fixture.verify_calls, 0)
        for dots, error, message in [
            (None, ValueError("ordinary native failure"), "ordinary native failure"),
            ([0] * 128, None, "did not withhold"),
        ]:
            with self.subTest(message=message):
                fixture = WorkerFixture()
                fixture._test_maverick_tile = Mock(return_value=dots, side_effect=error)
                with self.assertRaisesRegex(ValueError, message):
                    fixture.run(late_fault=True)
                self.assertTrue(fixture.slot.closed)
        fixture = WorkerFixture()
        fixture.close = Mock()
        with self.assertRaisesRegex(ValueError, "retirement unproven"):
            fixture.run(late_fault=True)

    def test_cli_late_fault_is_silent_on_both_sides(self):
        request = b'["' + PIN.encode() + b'",true]'
        with (patch.object(sys, "argv", ["tile", "--worker"]),
              patch.object(sys, "stdin", SimpleNamespace(buffer=BytesIO(request))),
              patch.object(control, "_run_worker", return_value=None) as worker,
              patch("builtins.print") as output):
            with self.assertRaises(SystemExit) as status:
                control.main()
            self.assertEqual(status.exception.code, control._RETIRED_AFTER_LATE_CANCEL)
            worker.assert_called_once_with(bytes.fromhex(PIN), True)
            output.assert_not_called()
            worker.side_effect = SystemExit(control._RETIRED_AFTER_LATE_CANCEL)
            sys.stdin.buffer.seek(0)
            with self.assertRaisesRegex(ValueError, "unexpected generated worker exit"):
                control.main()

        with (patch.object(sys, "argv", ["tile", "--approval", PIN, "--late-fault"]),
              patch.object(control, "run", return_value=None) as run,
              patch("builtins.print") as output):
            control.main()
            run.assert_called_once_with(PIN, late_fault=True)
            output.assert_not_called()

    def test_report_requires_worker_ack_and_supervisor_success(self):
        ack = (
            b'{"approval": "' + PIN.encode()
            + b'", "verified_dots": 128, "source_retired": true}\n'
        )
        retired = control._RETIRED_AFTER_LATE_CANCEL
        for stdout, stderr, status, late_fault, terminal_failure, accepted in [
            (b"", b"", 1, False, False, False),
            (b"", b"", 1, True, False, False),
            (ack, b"", retired, True, False, False),
            (b"", b"diagnostic", retired, True, False, False),
            (b"", b"", retired, False, False, False),
            (b"", b"", retired, True, True, False),
            (b"", b"", retired, True, False, True),
            (ack, b"", 0, False, True, False),
            (ack, b"", 0, False, False, True),
        ]:
            with self.subTest(status=status, late_fault=late_fault, terminal_failure=terminal_failure):
                scope = Mock()
                scope._scopefull.records = {"retire": "retire"}
                scope.launch.return_value.returncode = status
                scope.communicate.return_value = stdout, stderr
                scope.freeze_diagnostics.return_value = {"healthy": True}
                if terminal_failure:
                    scope.finish.side_effect = ValueError("supervisor failure")
                with patch.object(control, "_resource_scope", return_value=scope):
                    if not accepted:
                        with self.assertRaises(ValueError):
                            control.run(PIN, late_fault=late_fault)
                        scope._success_handoff.assert_not_called()
                        scope._scopefull.fail.assert_called_once()
                    else:
                        report = control.run(PIN, late_fault=late_fault)
                        if late_fault:
                            self.assertIsNone(report)
                            scope.freeze_diagnostics.assert_not_called()
                            scope.publication_eligible.assert_not_called()
                        else:
                            self.assertEqual(report["verified_dots"], 128)
                            self.assertTrue(report["source_retired"])
                            scope.publication_eligible.assert_called_once()
                        scope._scopefull.run.assert_called_once_with("retire")
                        scope.finish.assert_called_once()
                        scope._success_handoff.assert_called_once()

    def test_cli_withholds_report_on_late_resource_veto(self):
        from pllm.runtime.benchmark_resources import ResourcePolicyViolation

        for veto in ("publication_eligible", "finish", "_success_handoff"):
            with self.subTest(veto=veto):
                scope = Mock()
                scope._scopefull.records = {"retire": "retire"}
                scope.launch.return_value.returncode = 0
                scope.communicate.return_value = (
                    b'{"approval": "' + PIN.encode()
                    + b'", "verified_dots": 128, "source_retired": true}\n', b"",
                )
                getattr(scope, veto).side_effect = ResourcePolicyViolation("late resource veto")
                with (patch.object(control, "_resource_scope", return_value=scope),
                      patch.object(sys, "argv", ["tile", "--approval", PIN]),
                      patch("builtins.print") as output,
                      self.assertRaisesRegex(ResourcePolicyViolation, "late resource veto")):
                    control.main()
                scope._scopefull.run.assert_called_once_with("retire")
                scope._scopefull.fail.assert_called_once()
                output.assert_not_called()
