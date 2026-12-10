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
exec 3>&1 1>/dev/null
exec "$exe" "$selector" --exact --ignored --nocapture
"""

EXIT_STATUS = {"success": 0, "config_digest": 41, "rotary": 42,
               "frames": 43, "terminal": 43, "append": 44}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _reader_command():
    return sys.executable, "-EsB", str(Path(join.__file__).resolve())


def run(fixture, executable, selector, fault):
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

    def collect_receipt(scope, process, *, timeout):
        native.append(process)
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
            parts = (length, locked, frames)
        stage(path, *parts)

    try:
        with (patch.object(join, "_write_input", stage_fault),
              patch.object(join.ExecutionResourceScope, "collect_bounded_result", collect_receipt)):
            result = join.supervise_generated(
                root, model, pins, inventory,
                reader=_reader_command(),
                quote=("/bin/sh", "-c", CHILD, "generated-quote", executable, selector),
                directory=scratch, timeout=30,
            )
    except RuntimeError as error:
        if fault == "success" or str(error) != "bounded result child failed":
            raise
    else:
        assert fault == "success", f"{fault} produced a receipt"
        assert result["records_per_holder"] == 4037
        assert result["frames_per_holder"] == 951
        assert result["scan_peak_bytes"] == 25_635_226
        assert any(result["input_digest"])
    assert [child.returncode for child in native] == [EXIT_STATUS[fault]]
    assert not list(scratch.iterdir())


if __name__ == "__main__":
    fixture, executable, selector = sys.argv[1:]
    for fault in EXIT_STATUS:
        run(Path(fixture), executable, selector, fault)
