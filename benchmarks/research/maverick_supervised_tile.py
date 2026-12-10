"""Opt-in generated D31 source-to-tile control.

From the checkout with a lifecycle-test-support install, run
``python -B -m benchmarks.research.maverick_supervised_tile --approval HEX``.
Select the generated approval explicitly (32 repetitions of byte 0x02).
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import platform
import subprocess
import sys

from .maverick_numeric_encoding_oracle import decode_bf16, q8_i64


_MODULE = "benchmarks.research.maverick_supervised_tile"
_DOT_COUNT = 128
_TIMEOUT = 600
_CANCELLED_AFTER_LIFT = "generated Maverick cancelled after lift"
_RETIRED_AFTER_LATE_CANCEL = 42  # Private worker exit status; both pipes stay empty.
_MIB = 1 << 20
_MAX_FIXTURE_FILE_BYTES = _MIB

# One supervisor and one serial worker, Darwin arm64 CPython 3.13. Import-only
# high-water observations on this profile were 34,275,328 and 64,356,352 bytes
# respectively (separate processes, existing wheel). Leave room for watcher,
# Python allocator, native library/runtime, and cleanup beyond those imports.
# The 64 MiB native program admission covers the live source, fixture/import
# staging and single tile/capsule together; it is a logical charge, not RSS.
_GENERATED_PEAK_MIB = {
    "controller_runtime": 128,
    "worker_runtime": 256,
    "native_source_import_and_tile": 64,
    "stack_and_native_allocation_overhead": 16,
    "pipes_oracle_and_report_staging": 16,
    "sealed_file_cache": 3,  # Three generated files, at most 1 MiB each.
}
_GENERATED_PEAK_BYTES = sum(_GENERATED_PEAK_MIB.values()) * _MIB
_ONGOING_RESERVE_BYTES = 2 << 30
# Budget 1 GiB for the estimated peak plus uncertainty (541 MiB margin).
_LAUNCH_MARGIN_BYTES = (1 << 30) - _GENERATED_PEAK_BYTES


def _approval(text):
    if not isinstance(text, str) or len(text) != 64:
        raise ValueError("select a nonzero 32-byte fixture approval in hex")
    pin = bytes.fromhex(text)
    if len(pin) != 32 or not any(pin):
        raise ValueError("select a nonzero 32-byte fixture approval in hex")
    return pin


def _expected_dots():
    # Fixture generator repeats these BF16 words across the original 64×64 Q.
    words = (0x3F80, 0x4000, 0x4080, 0x4100, 0x3F00, 0x3E80)
    codes = tuple(q8_i64(decode_bf16(word).value) for word in words)
    inputs = ((-3, -2, -1, 0, 1, 2, 3), (-2, 1, -3, 0, 3, -1, 2))
    result = tuple(
        sum(codes[(row * 64 + column) % len(codes)] * pattern[column % len(pattern)]
            for column in range(64))
        for pattern in inputs for row in range(64)
    )
    if any(not -(1 << 127) <= dot < (1 << 127) for dot in result):
        raise ValueError("independent dot exceeds i128")
    return result


def _admit_inventory(holder, native):
    inventory = tuple(native._test_raw_inventory(file) for file in range(3))
    if not all(0 < size <= _MAX_FIXTURE_FILE_BYTES and len(digest) == 32 and 0 < count <= 64
               for size, digest, count in inventory):
        raise ValueError("unexpected generated inventory")
    if len({count for _, _, count in inventory}) != 1:
        raise ValueError("inconsistent generated descriptor count")
    if native._raw_disk_bytes != sum(size for size, _, _ in inventory):
        raise ValueError("generated disk quote differs from inventory")
    holder._admit_disk_inflight()
    return inventory


def _verify(holder, native, inventory, approval, late_fault):
    for file, (size, expected, _) in enumerate(inventory):
        digest = sha256()
        for offset in range(0, size, 17):
            chunk = native._test_raw_chunk(file, offset)
            if type(chunk) is not bytes or len(chunk) != min(17, size - offset):
                raise ValueError("unexpected generated chunk")
            digest.update(chunk)
            holder.append(file, offset, chunk)
        if digest.digest() != expected:
            raise ValueError("generated file identity differs")
    holder.finish()
    if tuple(native._test_raw_inventory(file) for file in range(3)) != inventory:
        raise ValueError("sealed inventory differs")
    try:
        dots = native._test_maverick_tile(approval, late_fault)
    except ValueError as error:
        if late_fault and type(error) is ValueError and error.args == (_CANCELLED_AFTER_LIFT,):
            return
        raise
    if late_fault:
        raise ValueError("late cancellation did not withhold tile output")
    if type(dots) is not list or any(type(dot) is not int for dot in dots):
        raise ValueError("invalid generated dots")
    if tuple(dots) != _expected_dots():
        raise ValueError("generated tile differs from independent integer oracle")


def _run_worker(approval, late_fault):
    from pllm import _native
    from pllm.deployment.resources import reserve_cleanup_slot
    from pllm.runtime.replicated_source import _RawPublisherOwner

    return _run_owned_worker(
        approval, late_fault, _native.ReplicatedPublisher, reserve_cleanup_slot, _RawPublisherOwner,
    )


def _run_owned_worker(approval, late_fault, publisher, reserve_cleanup_slot, make_holder):
    slot = reserve_cleanup_slot()
    try:
        holder = make_holder(slot)
    except BaseException:
        slot.drain()
        raise
    try:
        try:
            native = publisher._test_maverick_prepare_fixture(approval)
            holder._retain(native)
            inventory = _admit_inventory(holder, native)
        finally:
            holder._end_operation()
        _verify(holder, native, inventory, approval, late_fault)
    except BaseException as error:
        holder._close_preserving(error)
        raise
    holder.close()
    snapshot = native._test_raw_snapshot()
    if not slot.closed or tuple(snapshot) != (5, 0, 0, 0, 0, 0, 0, 1, 0, 0):
        raise ValueError("source owner retirement unproven")
    if late_fault:
        return None
    return {"approval": approval.hex(), "verified_dots": _DOT_COUNT, "source_retired": True}


def _resource_scope():
    if (sys.platform, platform.machine(), sys.implementation.name, sys.version_info[:2],
            getattr(sys, "abiflags", None)) != ("darwin", "arm64", "cpython", (3, 13), ""):
        raise ValueError("unsupported generated tile resource profile")

    from pllm._benchmark_contract import RESOURCE_AVAILABILITY
    from pllm.metrics import BenchmarkResourcePolicy
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    return ExecutionResourceScope(BenchmarkResourcePolicy(
        launch_available_bytes=(_ONGOING_RESERVE_BYTES + _GENERATED_PEAK_BYTES
                                + _LAUNCH_MARGIN_BYTES),
        ongoing_available_bytes=_ONGOING_RESERVE_BYTES,
        aggregate_rss_bytes=8 << 30, allowed_swap_growth_bytes=0,
        interval_seconds=0.1,
        availability_identity=RESOURCE_AVAILABILITY,
    ))


def run(approval, *, late_fault=False):
    """Stage stdout under monitoring; return it only after supervisor settlement."""
    pin = _approval(approval)
    if type(late_fault) is not bool:
        raise ValueError("invalid generated fault flag")
    scope = _resource_scope()
    scope._claim_entry()
    try:
        scope.start()
        worker = scope.launch(
            subprocess.Popen, [sys.executable, "-B", "-m", _MODULE, "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        request = json.dumps([pin.hex(), late_fault]).encode()
        stdout, stderr = scope.communicate(worker, request, timeout=_TIMEOUT)
        expected = {"approval": pin.hex(), "verified_dots": _DOT_COUNT, "source_retired": True}
        expected_status = _RETIRED_AFTER_LATE_CANCEL if late_fault else 0
        expected_stdout = b"" if late_fault else json.dumps(expected).encode() + b"\n"
        if worker.returncode != expected_status or stderr or stdout != expected_stdout:
            raise ValueError("generated tile worker did not prove verification and retirement")
        scope.begin_terminal()
        scope._scopefull.run(scope._scopefull.records["retire"])
        def stage_result():
            if late_fault:
                return None
            diagnostics = scope.freeze_diagnostics()
            report = {"control": "generated-d31-bf16-first-tile", **expected,
                      "resources": diagnostics}
            return json.dumps(report, allow_nan=False).encode("ascii") + b"\n"

        # Settlement requires an acknowledged, captured result even for silence.
        public_stdout = scope._action(scope._scopefull.records["result"], stage_result)
        if public_stdout is not None:
            scope.publication_eligible()
        scope.finish()
        scope._success_handoff()
    except BaseException as error:
        scope._root_primary(error, "generated_tile")
        scope.terminal_error = error
        scope._scopefull.fail(error, delivering_original=True, outward=error)
        raise
    return public_stdout


def main():
    if sys.argv[1:] == ["--worker"]:
        # Scope sends input only after process adoption and launch observation.
        approval, late_fault = json.loads(sys.stdin.buffer.read(128))
        if type(late_fault) is not bool:
            raise ValueError("invalid generated fault flag")
        try:
            report = _run_worker(_approval(approval), late_fault)
        except SystemExit as error:
            raise ValueError("unexpected generated worker exit") from error
        if report is None and late_fault:
            raise SystemExit(_RETIRED_AFTER_LATE_CANCEL)
        print(json.dumps(report))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True)
    parser.add_argument("--late-fault", action="store_true")
    args = parser.parse_args()
    public_stdout = run(args.approval, late_fault=args.late_fault)
    if public_stdout is not None:
        sys.stdout.buffer.write(public_stdout)


if __name__ == "__main__":
    main()
