"""Private, offline CPU-only publisher-header attestation."""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from pllm._cli.benchmark_output import staged_output
from pllm.configuration import Model
from pllm.deployment.resources import (
    reserve_cleanup_slot, reserve_incremental_disk, reserve_incremental_memory,
)
from pllm.model_loader import _source_lock_name
from pllm.runtime import checkpoint_shards
from pllm.runtime._authenticated_safetensors import _attest_shard_header, _header_attestation_bound
from pllm.runtime._authenticated_source_file import _SelectedFile
from pllm.runtime._fss_qualification_lock import _select_pinned_lock
from pllm.runtime._fss_resource_policy import estimated_continuation_resource_policy
from pllm.runtime.benchmark_resources import ExecutionResourceScope

from metadata_quote import LOCK_PRICE, canonical
from supervised_quote import RESERVE_BYTES, _await_input, _write_input


MEMBERS = (
    "config.json", "generation_config.json", "merges.txt", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
SHARD = "model.safetensors"
RESULT_BYTES = 64 << 10
CONTROL_BYTES = 16 << 10
SCRATCH_BYTES = 64 << 10
# Separate allowances for two Python runtimes (including parse/lock objects)
# and all bounded control/result copies. Live aggregate monitoring still applies.
RUNTIME_BYTES = 2 * (128 << 20)
BUFFER_BYTES = 8 * (RESULT_BYTES + CONTROL_BYTES)


class PublishedOutputCleanupError(RuntimeError):
    """Final output committed; private staging sibling retirement failed."""


@dataclass(frozen=True, slots=True)
class HeaderPins:
    shard_bytes: int
    publisher_sha256: str
    header_bytes: int
    header_sha256: str
    tensor_count: int

    def quote(self):
        for digest in (self.publisher_sha256, self.header_sha256):
            if (type(digest) is not str or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("invalid publisher or header pin")
        if type(self.header_bytes) is not int or self.header_bytes > RESULT_BYTES:
            raise ValueError("attestation header exceeds supervisor bound")
        return _header_attestation_bound(self.shard_bytes, self.tensor_count, self.header_bytes)


def _read_child(control, deadline, *, expected_pins=None):
    _await_input(control, deadline)
    fd = os.open(control, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("attestation control is not a regular file")
        raw = stream.read(CONTROL_BYTES + 1)
    if len(raw) > CONTROL_BYTES:
        raise ValueError("attestation control exceeds bound")
    blob, basename, identity, pins = json.loads(raw)
    pins = HeaderPins(**pins)
    pins.quote()
    if expected_pins is not None and pins != expected_pins:
        raise ValueError("publisher header reader pins differ")
    row = _SelectedFile(blob, basename, pins.shard_bytes, tuple(identity),
                        bytes.fromhex(pins.publisher_sha256))
    result = canonical(_attest_shard_header(
        SHARD, row, header_size=pins.header_bytes, header_sha256=bytes.fromhex(pins.header_sha256),
        tensor_count=pins.tensor_count, file_limit=pins.shard_bytes,
        cancelled=lambda: time.monotonic() >= deadline,
    ))
    if not 0 < len(result) <= RESULT_BYTES:
        raise ValueError("attestation result exceeds bound")
    sys.stdout.buffer.write(result)


def _decode(raw, count):
    rows = json.loads(raw)
    if type(rows) is not list or len(rows) != count:
        raise ValueError("attestation result count differs")
    result = []
    for entry in rows:
        if type(entry) is not list or len(entry) != 3:
            raise ValueError("invalid attestation row")
        name, shape, dtype = entry
        if (type(name) is not str or not name or (result and name <= result[-1][0])
                or type(shape) is not list or not 1 <= len(shape) <= 2
                or any(type(n) is not int or n < 1 for n in shape)
                or type(dtype) is not str or dtype not in checkpoint_shards.FLOAT_DTYPES):
            raise ValueError("invalid attestation storage metadata")
        result.append((name, tuple(shape), dtype))
    return tuple(result)


def _memory_bytes(quote):
    return RUNTIME_BYTES + BUFFER_BYTES + quote.bridge_payload_peak_bytes


def _supervise(select, lock_pins, pins, *, lock_grant, read_grant, memory_grant, disk_grant,
               directory, timeout, destination, reader, snapshot=None,
               cancelled=lambda: False):
    if type(timeout) not in (float, int) or not 0 < timeout <= 600:
        raise ValueError("attestation requires finite deadline at most 600s")
    LOCK_PRICE.require(lock_grant)
    price = pins.quote()
    for key, needed in asdict(price).items():
        grant = getattr(read_grant, key)
        if type(grant) is not int or grant < needed:
            raise ValueError(f"attestation {key} unfunded")
    memory_bytes = _memory_bytes(price)
    disk_bytes = SCRATCH_BYTES + RESULT_BYTES
    policy = estimated_continuation_resource_policy()
    if (type(memory_grant) is not int or not memory_bytes <= memory_grant <= policy.aggregate_rss_bytes
            or type(disk_grant) is not int or disk_grant < disk_bytes):
        raise ValueError("attestation memory or scratch unfunded")
    scope = ExecutionResourceScope(policy, snapshot=snapshot)
    entry = scope._scopefull
    deadline = scope.clock() + timeout
    slot = scratch = memory = disk = disk_manager = None
    draining = handed_off = published = False

    def check():
        scope.remaining(deadline)
        scope.check()
        return cancelled()

    def running():
        if check() is not False:
            raise RuntimeError("publisher header attestation cancelled")

    def retire():
        nonlocal scratch
        entry.run(entry.records["retire"])
        if scratch is not None:
            shutil.rmtree(scratch)
            if scratch.exists():
                raise RuntimeError("attestation scratch retirement unconfirmed")
            scratch = None
        if disk is not None and not disk.closed:
            disk_manager.__exit__(None, None, None)
            if not disk.closed:
                raise RuntimeError("attestation disk lease retirement unconfirmed")
        if memory is not None:
            memory.close()

    def drain():
        nonlocal draining
        draining = True
        slot.drain()
        if not slot.closed:
            raise RuntimeError("attestation cleanup slot retirement unconfirmed")

    try:
        scope.start()
        slot = reserve_cleanup_slot()
        slot.retain(scope, retire)
        memory = reserve_incremental_memory(memory_bytes)
        memory.__enter__()
        disk_manager = reserve_incremental_disk(
            disk_bytes, directory=directory, minimum_free_bytes=RESERVE_BYTES)
        disk = disk_manager.__enter__()
        running()
        scratch = Path(tempfile.mkdtemp(prefix="fss-header-", dir=directory))
        if scratch.stat().st_dev != disk.observation.device:
            raise ValueError("attestation scratch device differs from admitted lease")
        parent = destination.parent.lstat()
        if (not stat.S_ISDIR(parent.st_mode) or stat.S_IMODE(parent.st_mode) != 0o700
                or parent.st_uid != os.geteuid() or parent.st_dev != disk.observation.device):
            raise ValueError("attestation output needs a private directory on the admitted device")
        control = scratch / "header.json"
        child = scope.launch(
            subprocess.Popen, (*reader, str(control), str(deadline)),
            env={**os.environ, "TMPDIR": str(scratch)}, result_limit=RESULT_BYTES,
        )
        running()
        selection = select(check)
        row = selection.blob
        if (selection.snapshot_pins != lock_pins
                or tuple(name for name, _ in selection.inventory if _source_lock_name(name)) != MEMBERS
                or selection.shard_name != SHARD or row.size != pins.shard_bytes
                or row.sha256.hex() != pins.publisher_sha256):
            raise ValueError("attestation logical lock or publisher shard differs")
        packet = canonical((row.path, row.basename, row.identity, asdict(pins)))
        if len(packet) > CONTROL_BYTES:
            raise ValueError("attestation control exceeds bound")
        running()
        _write_input(control, packet)
        raw = scope.collect_bounded_result(child, timeout=scope.remaining(deadline))
        result = _decode(raw, pins.tensor_count)
        payload = canonical(result)
        if len(payload) > RESULT_BYTES:
            raise ValueError("attestation output exceeds bound")
        running()
        selection.recheck()
        with staged_output(destination, payload) as staged:
            drain()
            entry.run(entry.records["result"].bind(lambda: None))
            running()
            scope.finish()
            running()
            scope._success_handoff()
            handed_off = True
            os.link(staged, destination)
            published = True
        return result
    except BaseException as error:
        if published and isinstance(error, (Exception, KeyboardInterrupt)):
            raise PublishedOutputCleanupError(
                "publisher header output committed; staging cleanup failed") from error
        if handed_off:
            raise
        try:
            scope.begin_terminal(error)
        except BaseException:
            pass
        drain_error = None
        if slot is not None and not draining:
            try:
                drain()
            except BaseException as cleanup_error:
                drain_error = cleanup_error
        try:
            scope._failure_handoff(error, error)
        finally:
            if drain_error is not None:
                raise drain_error from error
        raise


PINNED_HEADER = HeaderPins(
    988097824, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    32280, "bd808652be103f0e4e29786b9aa8829e0f38607880486926c7246ee2de577a76", 290,
)


def _run_pinned(directory, destination, *, reader):
    from pllm.runtime.fss_benchmark_audit import MODEL, REVISION, SNAPSHOT_PINS

    model = Model.hf(MODEL, revision=REVISION, local_files_only=True)
    quote = PINNED_HEADER.quote()
    receipt = canonical({
        **asdict(PINNED_HEADER), "revision": REVISION, "pins": SNAPSHOT_PINS,
        "lock_ceiling": asdict(LOCK_PRICE), "header_ceiling": asdict(quote),
        "reserved_memory_bytes": _memory_bytes(quote),
        "reserved_disk_bytes": SCRATCH_BYTES + RESULT_BYTES,
        "retired": True,
    }).decode()
    _supervise(
        lambda check: _select_pinned_lock(model, cancelled=check), SNAPSHOT_PINS, PINNED_HEADER,
        lock_grant=LOCK_PRICE, read_grant=quote, memory_grant=_memory_bytes(quote),
        disk_grant=SCRATCH_BYTES + RESULT_BYTES, directory=directory, timeout=120,
        destination=destination, reader=reader,
    )
    return receipt
