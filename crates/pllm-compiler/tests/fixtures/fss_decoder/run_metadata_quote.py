"""Drive the native metadata child under the real generated exact-lock caller."""

import json
import os
import struct
import sys
from pathlib import Path
from unittest.mock import patch

from pllm import model_loader
from pllm.configuration import Model
from pllm.deployment import resources
from pllm.runtime.fss_source import _rotary_frames

import supervised_quote as join
from metadata_quote import LOCK_PRICE, MetadataContract, canonical
from run_supervised_quote import CHILD, _digest, _reader_command, check_refusal_retirement


GATE_STATUS = {
    "success": 0, "config": 41, "rotary": 42, "envelope": 46, "manifest": 48, "totals": 50,
    "fifo": 52, "symlink": 53, "noncanonical": 54, "orientation": 55, "dtype": 56,
}


def require_gate(fault, status):
    expected = GATE_STATUS[fault]
    if status != expected:
        raise AssertionError(f"{fault}: expected native exit {expected}, got {status}")


def rotary_digest(shape):
    frames = list(_rotary_frames(shape, 10_000))
    assert len(frames) == 1
    offset, cosine, sine = frames[0]
    assert offset == 0
    return _digest(cosine + sine)


def run(fixture, executable, selector, fault, *, wrong_earlier_gate=False):
    store = fixture / ("wrong-earlier-gate" if wrong_earlier_gate else fault)
    model = Model("fixture/generated", revision="a" * 40, local_files_only=True)
    cache = store / "models--fixture--generated"
    root = cache / "snapshots" / model.revision
    root.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    scratch = store / "scratch"
    scratch.mkdir()
    config = (fixture / "config.json").read_bytes()
    data = (fixture / "valid.safetensors").read_bytes()
    blob = blobs / _digest(data)
    blob.write_bytes(data)
    (root / "model.safetensors").symlink_to(blob)
    (root / "config.json").write_bytes(config)
    (root / "tokenizer.json").write_bytes(b"{}")
    checkpoint, lock, _ = model_loader._source_lock(root, model)
    pins = dict(checkpoint=checkpoint, source_lock=lock, config=_digest(config),
                tokenizer=_digest(b"{}"))
    tensors = json.loads((fixture / "tensors.json").read_bytes())
    shapes = json.loads((fixture / "rotary.json").read_bytes())
    rotary = {name: rotary_digest(shape) for name, shape in shapes.items()}
    ingestion, preparation = json.loads((fixture / "phase-bounds.json").read_bytes())
    totals = dict(source_disk_bytes=1088, scan_allocation_cap=64 << 20, work_limit=1 << 38,
                  ingestion_peak_bound=ingestion, compile_prepare_peak_bound=preparation)
    # Re-pin invalid semantics so those arms exercise native validation rather
    # than only the packet digest check.
    if fault == "rotary":
        rotary[next(iter(rotary))] = "0" * 64
    elif fault == "orientation":
        square = tensors["model.layers.0.self_attn.q_proj.weight"]
        assert square[0] == [2, 2] and square[1] == "output_input"
        square[1] = "input_output"
    elif fault == "dtype":
        vector = next(entry for entry in tensors.values() if entry[2] == "BF16")
        vector[2] = "F16"  # Same extent; shape/layout/size checks cannot catch it.
    elif fault == "totals":
        totals["compile_prepare_peak_bound"] += 1
    manifest = canonical(dict(pins=pins, tensors=tensors, shard_bytes=len(data), rotary_sha256=rotary))
    contract = MetadataContract.bind(manifest, manifest_pin=_digest(manifest), pins=pins,
                                     expected_native_totals=totals, native_metadata_peak=64 << 20)
    stage, launch, remove = join._write_input, join.ExecutionResourceScope.launch, join.shutil.rmtree
    children, scopes, staged = [], [], []
    owners = dict(resources._capacity._owners), dict(resources._disk_capacity._owners)

    def track_launch(scope, *args, **kwargs):
        if not children and (fault == "noncanonical" or wrong_earlier_gate):
            kwargs["env"] = {**kwargs["env"], "PLLM_FSS_QUOTE_PHYSICAL_MANIFEST": _digest(
                manifest + b" ")}
        child = launch(scope, *args, **kwargs)
        children.append(child)
        scopes.append(scope)
        return child

    def stage_fault(path, *parts):
        staged.append(path.name)
        if path.name == "quote.packet":
            length, locked, physical = parts
            if fault == "fifo":
                os.mkfifo(path)
                return
            if fault == "symlink":
                path.symlink_to(fixture / "config.json")
                return
            if fault == "envelope":
                length = b"\xff" * 4
            elif fault == "config":
                locked += b" "
                length = struct.pack("<I", len(locked))
            elif fault in {"manifest", "noncanonical"}:
                physical += b" "
            parts = (length, locked, physical)
        stage(path, *parts)

    def inspect_retirement(path, *args, **kwargs):
        expected = {"quote.packet"}
        if fault == "success":
            expected |= {"quote.ack", "reader.json"}
            ack = (path / "quote.ack").read_bytes()
            assert ack == contract.acknowledgement and 0 < len(ack) < join.RESULT_BYTES
        assert {entry.name for entry in path.iterdir()} == expected
        return remove(path, *args, **kwargs)

    try:
        with (patch.object(join, "_write_input", stage_fault),
              patch.object(join.ExecutionResourceScope, "launch", track_launch),
              patch.object(join.shutil, "rmtree", inspect_retirement)):
            result = join.supervise_generated_metadata(
                root, model, contract, lock_grant=LOCK_PRICE, metadata_grant=contract.price,
                reader=_reader_command(),
                quote=("/bin/sh", "-c", CHILD, "generated-metadata", executable, selector),
                directory=scratch, timeout=30,
            )
    except RuntimeError as error:
        if fault == "success" or str(error) != "native metadata acknowledgement missing":
            raise
        check_refusal_retirement(scopes[0], error, fault)
        assert staged == ["quote.packet"] and children[1].returncode != 0
    else:
        assert fault == "success", f"{fault}: published a metadata result"
        assert result == {
            "execution_admitted": False, "tensors": len(tensors), "rotary_tables": len(rotary),
            **totals, **join.asdict(contract.price),
            **{f"lock_{key}": value for key, value in join.asdict(LOCK_PRICE).items()},
        }
        assert scopes[0]._scopefull.state == "RELEASED"
        assert staged == ["quote.packet", "reader.json"] and children[1].returncode == 0
        print(f"Generated metadata totals: {result}", flush=True)
    assert len(children) == 2
    assert not list(scratch.iterdir())
    assert (dict(resources._capacity._owners), dict(resources._disk_capacity._owners)) == owners
    return children[0].returncode


if __name__ == "__main__":
    fixture, executable, selector = sys.argv[1:]
    for fault in GATE_STATUS:
        require_gate(fault, run(Path(fixture), executable, selector, fault))
    status = run(Path(fixture), executable, selector, "orientation", wrong_earlier_gate=True)
    require_gate("manifest", status)
    try:
        require_gate("orientation", status)
    except AssertionError as error:
        print(f"Wrong-earlier-gate control rejected after clean retirement: {error}", flush=True)
    else:
        raise AssertionError("manifest-pin refusal incorrectly qualified as orientation refusal")
