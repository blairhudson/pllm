"""Private exact-lock supervision. No public selector or SDK entry."""

import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from enum import Enum
from pathlib import Path

from pllm.deployment.resources import (
    reserve_cleanup_slot, reserve_incremental_disk, reserve_incremental_memory,
)
from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import _append_sealed_shard, _verify_shard_metadata
from pllm.runtime._authenticated_source_file import _SelectedFile
from pllm.runtime._fss_qualification_lock import _select_lock, _select_pinned_lock
from pllm.runtime._fss_resource_policy import estimated_continuation_resource_policy
from pllm.runtime.benchmark_resources import ExecutionResourceScope

from metadata_quote import LOCK_PRICE, canonical, check_ack
from qualification_frames import WeightSpool
from qualification_plan import (
    CONTRACT_BYTES, HEADER_BYTES, RECEIPT_LAYOUT, READER_OVERLAP, WORK_LIMIT, verify_lock_selection,
)


SHARD_BYTES = 16 << 10
METADATA_FIXTURE_SHARD_BYTES = 256 << 10  # Exercises more than one 64 KiB leaf.
FRAME_BYTES = 32 << 10
CONFIG_BYTES = 16 << 10
RESULT_BYTES = 4 << 10
MEMORY_BYTES = 256 << 20  # Generated native cap (64 MiB) plus reader/control allowance.
SCRATCH_BYTES = 1 << 20  # Generated backing, transfer packet and metadata.
STREAM_CONTROL_BYTES = 64 << 10  # Control files, 32-byte digest and filesystem slack.
RESERVE_BYTES = 2 << 30
PROFILE = "fusefss.generated-exact-energy-ring50-q12.v1"
LAYOUT = [1, 2, 2, 3]
SCHEMA = "pllm.fss.source-qualification-quote.v2"
REFUSAL_SCHEMA = "pllm.fss.scalar-qualification-refusal.v1"
COMPARISON_REFUSAL_SCHEMA = "pllm.fss.scalar-comparison-refusal.v1"
TIMING_FIELDS = ("native_import_ns", "compile_ns", "scan_ns")
# Decoder caps in Limits::for_capacity, Quote::finish_body and
# admit_with_receive_diagnostic. These are wire invariants, not new budget knobs.
NATIVE_ALLOCATION_CAP = 64 << 20
CUMULATIVE_PACKET_CAP = 32 << 30
COMPILE_CAPS = {
    "kernels": 1 << 22, "work": WORK_LIMIT, "material_bytes": 32 << 30,
    "frame_bytes": 8 << 30, "public_copy_bytes": 32 << 30,
    "native_bytes": NATIVE_ALLOCATION_CAP,
}
PUBLIC_QUOTE_ERRORS = {"domain", "unsupported", "resource", "allocation", "context"}
UNCOUNTED_COMPILE = {
    (None, None): {"resource", "allocation", "context"},  # disk_backing
    ("source_compile", "program_construction"): PUBLIC_QUOTE_ERRORS,
    ("runtime_preflight", "program_construction"): PUBLIC_QUOTE_ERRORS,
    ("runtime_preflight", "kernel_construction"): PUBLIC_QUOTE_ERRORS,
    ("resource_quote", "resource_accounting"): {"resource", "unsupported"},
}
UNCOUNTED_SCAN = {
    "manifest": {"context"},
    "replay_guard": {"resource"},
    "schedule_walk": PUBLIC_QUOTE_ERRORS,
    "plan_transport": {"domain", "unsupported", "resource", "allocation"},
    "wavefront": PUBLIC_QUOTE_ERRORS,
    "kernel_counts": {"resource"},
    "cumulative_packets": {"resource"},  # checked addition failed before recording a bound
    "transport_peak": {"resource"},
    "schedule_consistency": {"context"},
    "aggregate_owners": {"resource"},
    "aggregate_arithmetic": {"resource"},
    "batch_resources": {"resource"},
}
SCAN_CAPS = {
    "cumulative_packets": CUMULATIVE_PACKET_CAP,
    "aggregate_reservation": NATIVE_ALLOCATION_CAP,
}
# receive_draft has already recorded import timing before the fd-3 quote
# path starts. Receipt-side cancellation can also occur after a full scan.
BARE_REFUSALS = {
    "seal": ({"domain", "resource", "allocation", "context"}, (1,)),
    "binding": ({"context"}, (1, 2)),
    "ownership": ({"resource"}, (2,)),
    "counts": ({"context"}, (3,)),
    "timeout": ({"cancelled"}, (1, 2, 3)),
}
DIGESTS = ("source", "plan", "input_digest")
COUNTS = ("work", "material_bytes", "frame_bytes", "public_copy_bytes",
          "source_disk_bytes", "source_reservation_bytes", "ingestion_peak_bytes",
          "compile_prepare_peak_bytes", "records_per_holder", "frames_per_holder",
          "largest_packet_bytes", "cumulative_packet_bytes_per_holder",
          "guard_disk_bytes_per_holder", "scan_peak_bytes", "native_batch_bytes",
          "python_batch_bytes", "native_receive_bytes", "python_receive_bytes")
FRAME = struct.Struct("<III")


def _write_input(path, *parts):
    pending = path.with_suffix(".pending")
    with pending.open("xb") as stream:
        for part in parts:
            stream.write(part)
    pending.rename(path)


def _await_input(path, deadline):
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.01)
    raise TimeoutError("generated input deadline expired")


def _read_shard(path, deadline, output, *, streaming=False, pinned=False, metadata_only=False):
    _await_input(path, deadline)
    control_limit = CONTRACT_BYTES if pinned or metadata_only else SHARD_BYTES
    with path.open("rb") as stream:
        raw = stream.read(control_limit + 1)
    if len(raw) > control_limit:
        raise ValueError("qualification reader input exceeds bound")
    selected, shard, shapes, *funding = json.loads(raw)
    blob, basename, size, identity, digest = selected
    row = _SelectedFile(blob, basename, size, tuple(identity), bytes.fromhex(digest))
    if metadata_only:
        if funding:
            raise ValueError("unexpected metadata reader controls")
        inventory = {name: (tuple(shape), dtype) for name, (shape, dtype) in shapes.items()}
        file_limit = (source_io._DECODER_SOURCE_BYTES if pinned else METADATA_FIXTURE_SHARD_BYTES)
        _verify_shard_metadata(shard, row, inventory, file_limit=file_limit,
                               header_limit=HEADER_BYTES,
                               cancelled=lambda: time.monotonic() >= deadline)
        return
    if streaming:
        spool = WeightSpool.quote(shapes)
        header = HEADER_BYTES if pinned else SHARD_BYTES
        price = spool.reader_quote(file_bytes=row.size, header_limit=header)
        if pinned:
            if funding != [spool.disk_bytes] or price.bridge_payload_peak_bytes > READER_OVERLAP:
                raise ValueError("qualification streaming reader envelope")
        elif funding or row.size > SHARD_BYTES or price.bridge_payload_peak_bytes > 1 << 20:
            raise ValueError("generated streaming reader envelope")
        return spool.ingest(shard, row, output, header_limit=header,
                            funded_disk_bytes=spool.disk_bytes if pinned else FRAME_BYTES,
                            cancelled=lambda: time.monotonic() >= deadline)
    inventory = {name: (tuple(shape), "F32") for name, shape in shapes.items()}
    ordinals = {name: index for index, name in enumerate(sorted(shapes))}

    class Sink:
        remaining = FRAME_BYTES - 4

        def append(self, name, dtype, offset, data):
            if dtype != "F32":
                raise ValueError("generated frame dtype differs")
            self.remaining -= FRAME.size + len(data)
            if self.remaining < 0:
                raise ValueError("generated reader frame capacity exceeded")
            output.write(FRAME.pack(ordinals[name], offset, len(data)))
            output.write(data)

        def cancel(self):
            pass  # Partial frames cannot satisfy the parent's child/terminal checks.

    _append_sealed_shard(
        shard, row, inventory, file_limit=SHARD_BYTES, header_limit=SHARD_BYTES,
        make_builder=Sink, finish=lambda *_: output.write(b"done"),
        cancelled=lambda: time.monotonic() >= deadline,
    )


def _check_frames(raw, inventory):
    offset = 0
    for ordinal, shape in enumerate(inventory.values()):
        size = math.prod(shape) * 4
        if (offset + FRAME.size + size > len(raw)
                or FRAME.unpack_from(raw, offset) != (ordinal, 0, size)):
            raise ValueError("generated frame order, offset or extent differs")
        offset += FRAME.size + size
    if len(raw) != offset + 4 or not raw.endswith(b"done"):
        raise ValueError("generated frame terminal differs")


def _write_reader_output(control, deadline, output, *, streaming, pinned=False):
    _await_input(control, deadline)

    def private_open(path, flags):
        return os.open(path, flags, 0o600)

    with open(output, "xb", opener=private_open if streaming else None) as stream:
        digest = _read_shard(control, deadline, stream, streaming=streaming, pinned=pinned)
    if streaming:
        _write_input(output.with_suffix(".digest"), digest)


def _scalar(value):
    return type(value) is int and 0 <= value < 1 << 53


class _ScalarTerminalError(ValueError):
    """An explicit rejection of the scalar terminal envelope."""


def _timing(row):
    if (type(row) is not dict or set(row) != set(TIMING_FIELDS)
            or any(value is not None and not _scalar(value) for value in row.values())):
        raise _ScalarTerminalError("generated scalar timing differs")
    phases = tuple(row[key] is not None for key in TIMING_FIELDS)
    if phases not in ((False, False, False), (True, False, False),
                      (True, True, False), (True, True, True)):
        raise _ScalarTerminalError("generated scalar timing differs")
    return sum(phases)


class ScalarRefusal(RuntimeError):
    """Closed diagnostics returned only after final custody checks."""

    def __init__(self, row):
        self.diagnostics = row
        fields = ("stage", "detail", "gate", "error", "required", "used", "limit")
        values = {key: row[key] for key in fields} | row["timing"]
        super().__init__("qualification scalar refused: " + " ".join(
            f"{key}={value}" for key, value in values.items() if value is not None))


class ParentScalarGate(Enum):
    NATIVE_NOT_READY = ("supervisor", "native_not_ready")
    READER_NONZERO = ("reader", "child_nonzero")
    READER_HANDOFF = ("reader", "handoff_invalid")
    TERMINAL = ("terminal", "rejected")
    COMPARISON = ("comparison", "rejected")


class ParentScalarRefusal(ValueError):
    def __init__(self, gate):
        if type(gate) is not ParentScalarGate:
            raise ValueError("unknown qualification scalar gate")
        self.gate = gate
        super().__init__("qualification scalar parent refused")


class ScalarComparisonRefusal(ParentScalarRefusal):
    """Bounded comparison diagnostic, publishable only after a healthy drain."""

    def __init__(self, reason, counters, binding):
        super().__init__(ParentScalarGate.COMPARISON)
        self.diagnostic = {
            "schema": COMPARISON_REFUSAL_SCHEMA,
            "stage": "post_scan", "reason": reason,
            "retired": True, "execution_admitted": False, "qualification_eligible": False,
            "commitment_binding": binding, **counters,
        }


def _open_reader_digest(path, flags):
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_nlink != 1):
            raise ValueError("qualification reader digest custody differs")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _scalar_refusal(row):
    if set(row) != {"schema", "stage", "detail", "gate", "error", "required",
                    "used", "limit", "timing"}:
        raise _ScalarTerminalError("generated scalar refusal differs")
    stage, detail, gate, error = (row[key] for key in ("stage", "detail", "gate", "error"))
    if (type(stage) is not str or type(error) is not str
            or any(value is not None and type(value) is not str for value in (detail, gate))):
        raise _ScalarTerminalError("generated scalar refusal differs")
    required, used, limit = (row[key] for key in ("required", "used", "limit"))
    counters = required, used, limit
    if any(value is not None and not _scalar(value) for value in counters):
        raise _ScalarTerminalError("generated scalar refusal differs")
    phases = _timing(row["timing"])
    if stage == "compile":
        if counters == (None, None, None):
            valid = error in UNCOUNTED_COMPILE.get((detail, gate), ())
        else:
            # The native quote checks after each single kernel increment.
            valid = (detail == "resource_quote" and gate in COMPILE_CAPS and error == "resource"
                     and used is None and limit == COMPILE_CAPS[gate]
                     and required is not None and required > limit
                     and (gate != "kernels" or required == limit + 1))
        valid = phases == 2 and valid
    elif stage == "scan":
        if counters == (None, None, None):
            valid = error in UNCOUNTED_SCAN.get(detail, ())
        else:
            valid = (detail in SCAN_CAPS and error == "resource"
                     and limit == SCAN_CAPS[detail] and used is not None and used > limit)
        valid = phases == 3 and gate is required is None and valid
    else:
        kinds, timings = BARE_REFUSALS.get(stage, ((), ()))
        valid = (detail is gate is None and counters == (None, None, None)
                 and error in kinds and phases in timings)
    if not valid:
        raise _ScalarTerminalError("generated scalar refusal differs")
    return ScalarRefusal(row)


def _unique_object(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise _ScalarTerminalError("generated scalar terminal repeats a field")
    return row


def _scalar_terminal(raw, layout=LAYOUT):
    row = json.loads(raw, object_pairs_hook=_unique_object)
    if type(row) is dict and row.get("schema") == REFUSAL_SCHEMA:
        return _scalar_refusal(row)
    if (type(row) is not dict or any(type(row.get(k)) is not list or len(row[k]) != 32
            or any(type(n) is not int or not 0 <= n < 256 for n in row[k]) for k in DIGESTS)):
        raise _ScalarTerminalError("generated scalar receipt differs")
    _scalar_receipt({key: value for key, value in row.items() if key not in DIGESTS}, layout)
    return row


def _scalar_receipt(row, layout):
    if (set(row) != {"schema", "profile", "execution_admitted", "layout", "timing", *COUNTS}
            or row["schema"] != SCHEMA or type(row["profile"]) is not str
            or row["execution_admitted"] is not False
            or type(row["layout"]) is not list or any(type(n) is not int for n in row["layout"])
            or any(not _scalar(row[k]) for k in COUNTS)):
        raise _ScalarTerminalError("generated scalar receipt differs")
    if _timing(row["timing"]) != 3:
        raise _ScalarTerminalError("generated scalar receipt lacks complete timing")
    if row["profile"] != PROFILE or row["layout"] != list(layout):
        raise ValueError("generated scalar receipt binding differs")


def supervise_generated(root, model, pins, inventory, *, reader, quote, directory,
                        timeout, snapshot=None, cancelled=lambda: False, stream_backing=None):
    """Run fixed trusted fixture commands. Return public scalars after handoff.

    Reader arguments end with paths, monotonic deadline and optional spool mode.
    Neither child receives its input until both are adopted. The quote child
    receives admitted memory bytes, scratch charge plus reserve, device,
    config pin, input path, and remaining seconds at launch. Its input is
    u32 config length, exact config, then legacy F32 frames or the streaming
    spool's private digest. A native-derived backing charge selects streaming.
    """
    if model.source != "fixture/generated" or model.local_files_only is not True:
        raise ValueError("generated fixture source required")
    return _supervise(
        lambda check: _select_lock(root, model, pins, source_limit=SHARD_BYTES, cancelled=check),
        pins, inventory, reader=reader, quote=quote, directory=directory, timeout=timeout,
        snapshot=snapshot, cancelled=cancelled, stream_backing=stream_backing,
    )


def _supervise_pinned(model, plan, *, reader, quote, directory, timeout,
                      scope=None, deadline=None, stage_scalar=None, cancelled=lambda: False):
    """Private call: commands and independently bound plan are trusted local inputs."""
    from pllm.runtime.fss_benchmark_audit import SNAPSHOT_PINS

    if dict(plan.pins) != SNAPSHOT_PINS:
        raise ValueError("qualification plan differs from exact benchmark pins")
    return _supervise(
        lambda check: _select_pinned_lock(model, cancelled=check),
        dict(plan.pins), plan.reader_inventory(), reader=reader, quote=quote, directory=directory,
        timeout=timeout, snapshot=None, cancelled=cancelled, stream_backing=plan.backing_bytes,
        plan=plan, pinned_totals=plan.native_totals, scope=scope, deadline=deadline,
        stage_scalar=stage_scalar,
    )


def supervise_generated_metadata(root, model, contract, *, lock_grant, metadata_grant,
                                 reader, quote, directory, timeout, snapshot=None,
                                 cancelled=lambda: False):
    """Generated-only caller; both commands are fixed trusted fixture inputs."""
    if (model.source != "fixture/generated" or model.local_files_only is not True
            or contract.shard_bytes > METADATA_FIXTURE_SHARD_BYTES):
        raise ValueError("generated metadata fixture source required")
    pins = dict(contract.pins)
    return _supervise_metadata(
        lambda check: _select_lock(root, model, pins, source_limit=METADATA_FIXTURE_SHARD_BYTES,
                                   cancelled=check),
        contract, lock_grant=lock_grant, metadata_grant=metadata_grant, reader=reader,
        quote=quote, directory=directory, timeout=timeout, snapshot=snapshot, cancelled=cancelled,
    )


def supervise_pinned_metadata(contract, *, lock_grant, metadata_grant, reader, quote,
                              directory, timeout, cancelled=lambda: False):
    """Private metadata-only verification of a separately reviewed physical manifest."""
    from pllm.configuration import Model
    from pllm.runtime.fss_benchmark_audit import MODEL, REVISION, SNAPSHOT_PINS

    from attest_publisher_header import PINNED_HEADER

    if (dict(contract.pins) != SNAPSHOT_PINS or contract.shard_bytes != PINNED_HEADER.shard_bytes
            or len(contract.inventory) != PINNED_HEADER.tensor_count or contract.rotary_count != 48):
        raise ValueError("qualification metadata differs from pinned source envelope")
    model = Model.hf(MODEL, revision=REVISION, local_files_only=True)
    return _supervise_metadata(
        lambda check: _select_pinned_lock(model, cancelled=check),
        contract, lock_grant=lock_grant, metadata_grant=metadata_grant, reader=reader,
        quote=quote, directory=directory, timeout=timeout, cancelled=cancelled, pinned=True,
    )


def _supervise_metadata(select, contract, *, lock_grant, metadata_grant, reader, quote,
                        directory, timeout, cancelled, snapshot=None, pinned=False):
    LOCK_PRICE.require(lock_grant)
    contract.price.require(metadata_grant)
    inventory = {name: (shape, dtype) for name, shape, dtype, *_ in contract.inventory}
    return _supervise(
        select, dict(contract.pins), inventory, reader=reader, quote=quote, directory=directory,
        timeout=timeout, snapshot=snapshot, cancelled=cancelled, stream_backing=None,
        metadata_contract=contract, pinned_metadata=pinned,
    )


def _supervise(select, pins, inventory, *, reader, quote, directory, timeout, snapshot, cancelled,
               stream_backing, plan=None, metadata_contract=None, pinned_metadata=False,
               pinned_totals=None, scope=None, deadline=None, stage_scalar=None):
    if type(timeout) not in (float, int) or not 0 < timeout <= 600:
        raise ValueError("generated quote requires finite deadline at most 600s")
    policy = estimated_continuation_resource_policy()
    memory_bytes = MEMORY_BYTES if plan is None else plan.memory_bytes
    disk_bytes = SCRATCH_BYTES if plan is None else plan.disk_bytes
    if metadata_contract is not None:
        memory_bytes = metadata_contract.price.memory_bytes
        disk_bytes = metadata_contract.price.disk_bytes
    if memory_bytes > policy.aggregate_rss_bytes:
        raise ValueError("qualification memory exceeds scope cap")
    started = scope is not None
    if not started:
        scope = ExecutionResourceScope(policy, snapshot=snapshot)
        deadline = scope.clock() + timeout
    entry = scope._scopefull
    slot = scratch = memory = disk_manager = disk = None
    drain_started = False

    def check():
        scope.remaining(deadline)
        scope.check()
        return cancelled()

    def running():
        if check():
            raise RuntimeError("generated qualification cancelled")

    def retire():
        nonlocal scratch
        # Run the journalled aggregate without health vetoing physical cleanup.
        # A failed ACK retains the same slot, lease contexts and directory.
        entry.run(entry.records["retire"])
        if scratch is not None:
            shutil.rmtree(scratch)
            if scratch.exists():
                raise RuntimeError("generated scratch retirement unconfirmed")
            scratch = None
        if disk is not None and not disk.closed:
            disk_manager.__exit__(None, None, None)
            if not disk.closed:
                raise RuntimeError("generated disk lease retirement unconfirmed")
        if memory is not None:
            memory.close()

    def drain():
        nonlocal drain_started
        drain_started = True
        slot.drain()
        if not slot.closed:
            raise RuntimeError("generated cleanup slot retirement unconfirmed")

    def check_retired():
        info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) != 0o700
                or (info.st_dev, info.st_ino) != directory_identity
                or any(directory.iterdir())):
            raise RuntimeError("qualification scratch retirement unconfirmed")

    def refuse(selection, refusal):
        # Hold the refusal privately until physical and resource checks pass.
        # Never run the success decision or result record.
        try:
            selection.recheck()
            if not drain_started:
                drain()
            if stage_scalar is not None or isinstance(refusal, ParentScalarRefusal):
                check_retired()
                selection.recheck()
            scope.publication_eligible()
            scope._stop_monitor()
            if stage_scalar is not None:
                check_retired()
            running()
        except BaseException as veto:
            raise veto from refusal
        raise refusal

    def finish(selection, *, report=False, scalar=None):
        running()
        selection.recheck()
        drain()
        if stage_scalar is not None:
            check_retired()
        diagnostics = scope.freeze_diagnostics() if report else {}
        observed = {key: diagnostics[key] for key in (
            "sampled_peak_aggregate_rss_bytes", "minimum_available_bytes",
            "maximum_swap_used_growth_bytes", "maximum_swapout_growth_bytes",
        )} if report else {}
        if stage_scalar is not None:
            try:
                staged = stage_scalar(scalar | observed)
            except ParentScalarRefusal as refusal:
                refuse(selection, refusal)
            check_retired()
            selection.recheck()
        else:
            staged = observed
        running()
        entry.run(entry.records["result"].bind(lambda: None))
        running()
        scope.finish()
        if stage_scalar is not None:
            check_retired()
        running()
        scope._success_handoff()
        return staged

    try:
        if not started:
            scope.start()
        slot = reserve_cleanup_slot()
        slot.retain(scope, retire)
        memory = reserve_incremental_memory(memory_bytes)
        memory.__enter__()
        disk_manager = reserve_incremental_disk(
            disk_bytes, directory=directory, minimum_free_bytes=RESERVE_BYTES)
        disk = disk_manager.__enter__()
        running()
        info = directory.stat()
        directory_identity = info.st_dev, info.st_ino
        scratch = Path(tempfile.mkdtemp(prefix="generated-fss-", dir=directory))
        if scratch.stat().st_dev != disk.observation.device or info.st_dev != disk.observation.device:
            raise ValueError("generated scratch device differs from admitted lease")
        if stage_scalar is not None:
            # The exact trusted shell execs the native leaf in the same PID.
            # The no-site reader is also a leaf. No inherited startup hooks,
            # dynamic-loader settings, libtest or fixture overrides.
            env = {"HF_HUB_OFFLINE": "1", "RUST_MIN_STACK": "8388608"}
        else:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        env["TMPDIR"] = str(scratch)
        packet = scratch / "quote.packet"
        reader_input = scratch / "reader.json"
        reader_output = scratch / "reader.frames"
        streaming = stream_backing is not None
        reader_mode = (["--pinned-metadata"] if pinned_metadata
                       else ["--metadata-only"] if metadata_contract is not None
                       else ["--pinned-stream"] if plan else ["--streaming"] if streaming else [])
        env["PLLM_FSS_QUOTE_STREAM"] = "1" if streaming else "0"
        env["PLLM_FSS_QUOTE_PHYSICAL_MANIFEST"] = "" if plan is None else plan.manifest_digest
        if pinned_totals is not None:
            env["PLLM_FSS_QUOTE_METADATA_TOTALS"] = canonical(dict(pinned_totals)).decode("ascii")
        if metadata_contract is not None:
            env["PLLM_FSS_QUOTE_METADATA_ONLY"] = "pinned" if pinned_metadata else "1"
            env["PLLM_FSS_QUOTE_PHYSICAL_MANIFEST"] = metadata_contract.manifest_pin
            env["PLLM_FSS_QUOTE_METADATA_TOTALS"] = canonical(
                dict(metadata_contract.native_totals)).decode("ascii")
        quote_child = scope.launch(
            subprocess.Popen,
            [*quote, str(memory_bytes), str(disk_bytes + RESERVE_BYTES),
             str(disk.observation.device), pins["config"], str(packet),
             str(scope.remaining(deadline))],
            result_limit=RESULT_BYTES, cwd=scratch, env=env,
        )
        reader_child = scope.launch(
            subprocess.Popen, [*reader, str(reader_input), str(reader_output), str(deadline),
                                 *reader_mode],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            cwd=scratch, env=env,
        )
        running()
        selection = select(check)
        if metadata_contract is not None:
            verify_lock_selection(selection, pins, metadata_contract.shard_bytes)
            if not 0 < len(selection.config) <= CONFIG_BYTES:
                raise ValueError("generated config exceeds transfer envelope")
            _write_input(packet, struct.pack("<I", len(selection.config)), selection.config,
                         metadata_contract.manifest)
            ack = scratch / "quote.ack"
            while not os.path.lexists(ack):
                running()
                if quote_child.poll() is not None:
                    if os.path.lexists(ack):  # An atomic acknowledgement can race exit.
                        break
                    raise RuntimeError("native metadata acknowledgement missing")
                time.sleep(0.01)
            running()
            check_ack(ack, metadata_contract.acknowledgement)
            while quote_child.poll() is None:
                running()
                time.sleep(0.01)
            if quote_child.returncode != 0:
                raise RuntimeError("native metadata preflight refused")
            selection.recheck()
            blob = selection.blob
            metadata = json.dumps(((blob.path, blob.basename, blob.size, blob.identity,
                                     blob.sha256.hex()), selection.shard_name, inventory)).encode()
            if len(metadata) > CONTRACT_BYTES:
                raise ValueError("generated reader input exceeds bound")
            running()
            _write_input(reader_input, metadata)
            scope.communicate(reader_child, timeout=scope.remaining(deadline))
            if reader_child.returncode != 0:
                raise RuntimeError("generated metadata reader failed")
            raw = scope.collect_bounded_result(quote_child, timeout=scope.remaining(deadline))
            if raw != metadata_contract.acknowledgement:
                raise ValueError("qualification metadata terminal differs")
            observed = finish(selection, report=pinned_metadata)
            return {
                "execution_admitted": False, "tensors": len(inventory),
                "rotary_tables": metadata_contract.rotary_count,
                **dict(metadata_contract.native_totals),
                **asdict(metadata_contract.price),
                **{f"lock_{key}": value for key, value in asdict(LOCK_PRICE).items()},
                **observed,
            }
        if plan is not None:
            plan.verify_selection(selection)
        if not 0 < len(selection.config) <= CONFIG_BYTES:
            raise ValueError("generated config exceeds transfer envelope")
        inventory = dict(sorted(inventory.items()))
        if plan is not None:
            controls = [plan.spool.disk_bytes]
        elif streaming:
            spool = WeightSpool.quote(inventory)
            # One spool, its small digest and two private control files.
            if (spool.disk_bytes > FRAME_BYTES or stream_backing < 0
                    or spool.disk_bytes + stream_backing + STREAM_CONTROL_BYTES > SCRATCH_BYTES):
                raise ValueError("generated streaming disk envelope")
        elif (not inventory or len(inventory) > 64
                or any(not 1 <= len(shape) <= 2
                       or any(type(dim) is not int or not 0 < dim <= SHARD_BYTES for dim in shape)
                       for shape in inventory.values())
                or sum(FRAME.size + 4 * math.prod(shape) for shape in inventory.values()) + 4
                > FRAME_BYTES):
            raise ValueError("generated inventory exceeds frame envelope")
        if plan is None:
            controls = []
        blob = selection.blob
        metadata = json.dumps(((blob.path, blob.basename, blob.size, blob.identity,
                                 blob.sha256.hex()), selection.shard_name, inventory, *controls)).encode()
        if len(metadata) > (SHARD_BYTES if plan is None else CONTRACT_BYTES):
            raise ValueError("generated reader input exceeds bound")
        running()
        if plan is not None:
            _write_input(packet, struct.pack("<I", len(selection.config)), selection.config,
                         plan.manifest)
            ready = scratch / "quote.ready"
            exited = False
            while True:
                running()
                try:
                    readiness = ready.lstat()
                except FileNotFoundError:
                    pass
                else:
                    if exited or quote_child.poll() is not None:
                        raise ValueError("qualification readiness observed for exited child")
                    if (not stat.S_ISREG(readiness.st_mode) or readiness.st_uid != os.geteuid()
                            or readiness.st_nlink != 1):
                        raise ValueError("qualification readiness custody differs")
                    break
                if exited:
                    refuse(selection, ParentScalarRefusal(ParentScalarGate.NATIVE_NOT_READY))
                exited = quote_child.poll() is not None
                if not exited:
                    time.sleep(0.01)
            selection.recheck()
            running()
        _write_input(reader_input, metadata)
        scope.communicate(reader_child, timeout=scope.remaining(deadline))
        if reader_child.returncode != 0:
            if plan is not None:
                refuse(selection, ParentScalarRefusal(ParentScalarGate.READER_NONZERO))
            raise RuntimeError("generated reader child failed")
        if streaming:
            try:
                with open(reader_output.with_suffix(".digest"), "rb",
                          opener=_open_reader_digest if plan is not None else None) as stream:
                    frames = stream.read(33)
            except FileNotFoundError:
                if plan is None:
                    raise
                frames = None
            if frames is None or len(frames) != 32:
                if plan is not None:
                    refuse(selection, ParentScalarRefusal(ParentScalarGate.READER_HANDOFF))
                raise ValueError("generated spool digest envelope")
        else:
            with reader_output.open("rb") as stream:
                frames = stream.read(FRAME_BYTES + 1)
            if len(frames) > FRAME_BYTES:
                raise ValueError("generated reader frames exceed bound")
            _check_frames(frames, inventory)
        running()
        selection.recheck()
        if plan is None:
            _write_input(packet, struct.pack("<I", len(selection.config)), selection.config, frames)
        else:
            _write_input(scratch / "quote.digest", frames)
        running()
        raw = scope.collect_bounded_result(quote_child, timeout=scope.remaining(deadline))
        try:
            result = _scalar_terminal(raw, LAYOUT if plan is None else RECEIPT_LAYOUT)
        except (_ScalarTerminalError, json.JSONDecodeError, UnicodeDecodeError):
            if plan is not None:
                refuse(selection, ParentScalarRefusal(ParentScalarGate.TERMINAL))
            raise
        if isinstance(result, ScalarRefusal):
            refuse(selection, result)
        if plan is not None:
            if (result["work"] > WORK_LIMIT or result["source_disk_bytes"] != plan.backing_bytes
                    or result["scan_peak_bytes"] > plan.memory_bytes):
                raise ValueError("qualification scalar exceeds funded plan")
        staged = finish(selection, report=plan is not None, scalar=result)
        return staged if stage_scalar is not None else result | staged
    except BaseException as error:
        try:
            scope.begin_terminal(error)
        except BaseException:
            pass
        drain_error = None
        if slot is not None and not drain_started:
            try:
                drain()
            except BaseException as cleanup_error:
                drain_error = cleanup_error
        try:
            scope._failure_handoff(error, error)
        finally:
            if drain_error is not None:
                # Process-scope release does not prove lease retirement.
                # Leave cleanup with its slot and retain the child refusal.
                raise drain_error from error
        if isinstance(error, (ScalarRefusal, ParentScalarRefusal)):
            if entry.state != "RELEASED":
                raise scope.terminal_failure from error
        raise


if __name__ == "__main__":
    path, output, end, *mode = sys.argv[1:]
    if mode not in ([], ["--streaming"], ["--pinned-stream"], ["--metadata-only"],
                    ["--pinned-metadata"]):
        raise ValueError("invalid generated reader mode")
    if mode in (["--metadata-only"], ["--pinned-metadata"]):
        _read_shard(Path(path), float(end), None, metadata_only=True,
                    pinned=mode == ["--pinned-metadata"])
    else:
        _write_reader_output(Path(path), float(end), Path(output), streaming=bool(mode),
                             pinned=mode == ["--pinned-stream"])
