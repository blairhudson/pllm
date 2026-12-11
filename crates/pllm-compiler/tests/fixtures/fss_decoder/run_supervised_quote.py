"""Drive the private Rust test child with live telemetry and generated files."""

import hashlib
import json
import struct
import sys
from pathlib import Path
from unittest.mock import patch

from pllm import model_loader
from pllm.configuration import Model

import supervised_quote as join


# One PID, one scope-owned stdout pipe. Only child fd 3 retains the pipe;
# libtest banners, assertions and all diagnostics have no receipt access.
CHILD = """
set -eu
exe=$1
selector=$2
shift 2
export PLLM_FSS_QUOTE_MEMORY="$1" PLLM_FSS_QUOTE_DISK="$2" PLLM_FSS_QUOTE_DEVICE="$3"
export PLLM_FSS_QUOTE_CONFIG_DIGEST="$4" PLLM_FSS_QUOTE_PACKET="$5" PLLM_FSS_QUOTE_SECONDS="$6"
export PLLM_FSS_QUOTE_STREAM="${PLLM_FSS_QUOTE_STREAM:-0}"
exec 3>&1 1>/dev/null
exec "$exe" "$selector" --exact --ignored --nocapture
"""

EXIT_STATUS = {"success": 0, "config_digest": 41, "rotary": 42,
               "frames": 43, "terminal": 43, "append": 44}
STREAM_STATUS = {"success": 0, "config_digest": 41, "rotary": 42,
                 "append": 44, "corruption": 45, "truncation": 46, "dtype": 47}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _reader_command():
    return sys.executable, "-EsB", str(Path(join.__file__).resolve())


def check_refusal_retirement(scope, error, fault):
    entry = scope._scopefull
    # The original error only proves a refusal after successful lease drain
    # and independent process-scope shutdown acknowledgements.
    assert entry.state == "RELEASED", f"{fault}: resource scope did not release"
    assert entry.failed and entry.primaryraw is error
    for phase in ("terminal_budget", "retire", "monitor_stop", "monitor_join",
                  "monitor_run", "monitor_exit"):
        record = entry.records[phase]
        assert record.action_ack and record.raw_error is None, (
            f"{fault}: resource terminal phase failed: {phase}")
    assert scope.local_error is None and not scope.cleanup_errors
    assert all(record.raw_error is None for record in entry.records_iter()
               if record.phase in {"monitor_wait", "observation"}), (
        f"{fault}: resource monitor failed")
    scope.remaining(entry.deadline)


def run(fixture, executable, selector, fault, *, stream_backing=None):
    store = fixture / fault
    model = Model("fixture/generated", revision="a" * 40, local_files_only=True)
    cache = store / "models--fixture--generated"
    root = cache / "snapshots" / model.revision
    root.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    scratch = store / "scratch"
    scratch.mkdir()
    config = (fixture / "config.json").read_bytes()
    if fault == "rotary":
        config = json.dumps(json.loads(config) | {"rope_theta": 10001}).encode()
    shard = (fixture / ("nan.safetensors" if fault == "append" else "valid.safetensors"))
    data = shard.read_bytes()
    blob = blobs / _digest(data)
    blob.write_bytes(data)
    (root / "model.safetensors").symlink_to(blob)
    (root / "config.json").write_bytes(config)
    (root / "tokenizer.json").write_bytes(b"{}")
    checkpoint, lock, _ = model_loader._source_lock(root, model)
    pins = dict(checkpoint=checkpoint, source_lock=lock, config=_digest(config),
                tokenizer=_digest(b"{}"))
    inventory = dict(json.loads((fixture / "inventory.json").read_bytes()))
    stage = join._write_input
    collect = join.ExecutionResourceScope.collect_bounded_result
    native = []
    scopes = []

    def collect_receipt(scope, process, *, timeout):
        native.append(process)
        scopes.append(scope)
        return collect(scope, process, timeout=timeout)

    def stage_fault(path, *parts):
        if path.name == "quote.packet":
            length, locked, frames = parts
            if fault == "config_digest":
                locked += b" "
                length = struct.pack("<I", len(locked))
            if fault == "frames":
                frames = bytes([frames[0] ^ 1]) + frames[1:]
            if fault == "terminal":
                frames += b"x"
            if fault in {"corruption", "truncation", "dtype"}:
                spool = path.with_name("reader.frames")
                expected = join.WeightSpool.quote(inventory).disk_bytes
                assert spool.stat().st_size == expected
                with spool.open("r+b", buffering=0) as stream:
                    if fault == "truncation":
                        stream.truncate(expected - 1)
                    else:
                        # Corrupt the last tensor's last byte. Its sign bit
                        # flips without making the generated value nonfinite.
                        stream.seek(expected - 5 if fault == "corruption" else 4)
                        original = stream.read(1)
                        stream.seek(-1, 1)
                        stream.write(bytes([original[0] ^ (0x80 if fault == "corruption" else 1)]))
            parts = (length, locked, frames)
        stage(path, *parts)

    try:
        with (patch.object(join, "_write_input", stage_fault),
              patch.object(join.ExecutionResourceScope, "collect_bounded_result", collect_receipt)):
            result = join.supervise_generated(
                root, model, pins, inventory,
                reader=_reader_command(),
                quote=("/bin/sh", "-c", CHILD, "generated-quote", executable, selector),
                directory=scratch, timeout=30, stream_backing=stream_backing,
            )
    except RuntimeError as error:
        if fault == "success" or str(error) != "bounded result child failed":
            raise
        scope, = scopes
        check_refusal_retirement(scope, error, fault)
    else:
        assert fault == "success", f"{fault} produced a receipt"
        assert result["records_per_holder"] == 4037
        assert result["frames_per_holder"] == 951
        assert result["scan_peak_bytes"] == 25_635_226
        assert any(result["input_digest"])
        if stream_backing is not None:
            spool = join.WeightSpool.quote(inventory)
            price = spool.reader_quote(file_bytes=len(data), header_limit=join.SHARD_BYTES)
            assert result["source_disk_bytes"] == stream_backing
            assert bytes(result["source"]) == (fixture / "canonical-source.sha256").read_bytes()
            print(f"generated stream: wire={spool.disk_bytes} frames={spool.frames} "
                  f"reader_hash={price.hash_input_bytes} reader_peak={price.bridge_payload_peak_bytes} "
                  f"native_backing={stream_backing} work={result['work']} "
                  f"scan_peak={result['scan_peak_bytes']} records={result['records_per_holder']} "
                  f"scan_frames={result['frames_per_holder']}", flush=True)
    statuses = EXIT_STATUS if stream_backing is None else STREAM_STATUS
    assert [child.returncode for child in native] == [statuses[fault]]
    assert not list(scratch.iterdir())


if __name__ == "__main__":
    fixture, executable, selector, *backing = sys.argv[1:]
    assert len(backing) <= 1
    stream_backing = int(backing[0]) if backing else None
    for fault in EXIT_STATUS if stream_backing is None else STREAM_STATUS:
        run(Path(fixture), executable, selector, fault, stream_backing=stream_backing)
