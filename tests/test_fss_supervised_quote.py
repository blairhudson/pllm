import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from pllm import model_loader
from pllm.configuration import Model
from pllm.deployment import resources as ledger
from pllm.runtime import benchmark_memory
from test_benchmark_resource_policy import _install_registry_domain, observation


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/pllm-compiler/tests/fixtures/fss_decoder"


@pytest.mark.parametrize("fault", [
    None, "memory", "disk", "lock", "reader", "frame", "quote", "cancel", "receipt",
    "oversize", "late_veto", "scratch_unknown",
])
def test_generated_supervised_quote(tmp_path, monkeypatch, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(ROOT / "python"), str(FIXTURE))))
    import supervised_quote as join

    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        available=(1 << 30) + (join.MEMORY_BYTES // 2) if fault == "memory" else 8 << 30,
        total=16 << 30, reserve=1 << 30, pressure="normal"))
    monkeypatch.setattr(ledger, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        total=16 << 30, free=join.RESERVE_BYTES if fault == "disk" else 8 << 30))
    original_memory = dict(ledger._capacity._owners)
    original_disk = dict(ledger._disk_capacity._owners)
    original_cleanup = dict(ledger._capacity._cleanup)
    model = Model("fixture/generated", revision="a" * 40, local_files_only=True)
    cache = tmp_path / "models--fixture--generated"
    root = cache / "snapshots" / model.revision
    root.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    data = struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.5)
    blob = blobs / hashlib.sha256(data).hexdigest()
    blob.write_bytes(data)
    (root / "model.safetensors").symlink_to(blob)
    config = b'{"model_type":"qwen2","rope_theta":10000}'
    (root / "config.json").write_bytes(config)
    (root / "tokenizer.json").write_bytes(b"{}")
    checkpoint, lock, _ = model_loader._source_lock(root, model)
    pins = dict(checkpoint=checkpoint, source_lock=lock,
                config=hashlib.sha256(config).hexdigest(),
                tokenizer=hashlib.sha256(b"{}").hexdigest())
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    rmtree = shutil.rmtree
    removals = []

    def remove(path, *args, **kwargs):
        if Path(path).parent == scratch:
            removals.append(path)
            if fault == "scratch_unknown":
                raise OSError("generated scratch retirement unconfirmed")
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", remove)
    result = {
        "schema": join.SCHEMA, "profile": join.PROFILE,
        "execution_admitted": False, "layout": join.LAYOUT,
    } | {k: [1] * 32 for k in join.DIGESTS} | {k: 0 for k in join.COUNTS}
    result["records_per_holder"] = 4037
    reader_code = """
import io, os, sys
from pathlib import Path
from supervised_quote import _read_shard
path, end = sys.argv[1:]
buf = io.BytesIO()
_read_shard(Path(path), float(end), buf)
raw = buf.getvalue()
"""
    if fault == "lock":
        reader_code += f'Path({str(root / "extra.txt")!r}).write_text("late")\n'
    if fault == "reader":
        reader_code += "os.write(1, raw[:-4]); sys.exit(2)\n"
    if fault == "frame":
        reader_code += 'raw = b"!" + raw[1:]\n'
    reader_code += "os.write(1, raw)\n"
    receipt = json.dumps(result if fault != "receipt" else result | {"extra": 1}).encode()
    if fault == "oversize":
        receipt = receipt.ljust(join.RESULT_BYTES + 1)
    quote_code = f"""
import os, struct, sys
from pathlib import Path
from supervised_quote import _await_input
memory, disk, device, path, end = sys.argv[1:]
path = Path(path)
assert (int(memory), int(disk), int(device)) == (
    {join.MEMORY_BYTES}, {join.SCRATCH_BYTES + join.RESERVE_BYTES}, path.parent.stat().st_dev)
_await_input(path, float(end))
with path.open("rb") as stream:
    packet = stream.read(32769)
assert packet == {struct.pack("<I", len(config)) + config + struct.pack("<IIIf", 0, 0, 4, 1.5) + b"done"!r}
os.write(1, {receipt!r})
sys.exit({2 if fault == "quote" else 0})
"""
    launched = []
    scope = []
    launch = join.ExecutionResourceScope.launch
    select = join._select_lock

    def funded():
        assert ledger._disk_capacity._owners != original_disk
        assert join.MEMORY_BYTES in ledger._capacity._owners.values()

    def select_lock(*args, **kwargs):
        funded()
        assert domain["_CONTROLLED_ENTRY"].scope.thread.is_alive()
        return select(*args, **kwargs)

    def track_launch(owner, factory, args, **kwargs):
        funded()
        assert not Path(args[-2]).exists()  # Child input withheld until adoption.
        if launched:
            assert launched[0].returncode == 0 and launched[0].stdout.closed
            assert not psutil.pid_exists(launched[0].pid)
        child = launch(owner, factory, args, **kwargs)
        launched.append(child)
        scope.append(owner)
        return child

    def snapshot():
        # Veto only the actual final observation, after all custody and refunds.
        if fault == "late_veto" and scope and scope[0].final_request:
            assert all(c.stdout.closed and not psutil.pid_exists(c.pid) for c in launched)
            assert not list(scratch.iterdir())
            return observation(pressure="critical")
        return observation()

    monkeypatch.setattr(join, "_select_lock", select_lock)
    monkeypatch.setattr(join.ExecutionResourceScope, "launch", track_launch)
    reader = (sys.executable, str(FIXTURE / "supervised_quote.py"))
    if fault in {"reader", "lock", "frame"}:
        reader = (sys.executable, "-c", reader_code)

    def run():
        return join.supervise_generated(
            root, model, pins, {"x": (1,)}, reader=reader,
            quote=(sys.executable, "-c", quote_code), directory=scratch,
            timeout=10, snapshot=snapshot,
            cancelled=lambda: fault == "cancel" and len(launched) == 2
            and launched[1].stdout.closed,
        )

    if fault is None:
        assert run() == result
    else:
        expected = {
            "memory": "MEMORY_CAPACITY_CHANGED", "disk": "DISK_CAPACITY",
            "lock": "unsupported source file|changed",
            "reader": "child failed", "frame": "frame order", "quote": "child failed",
            "cancel": "cancelled", "receipt": "scalar receipt differs",
            "oversize": "exceeds byte limit", "late_veto": "observation|pressure",
            "scratch_unknown": "scratch retirement unconfirmed",
        }
        with pytest.raises((ValueError, RuntimeError, OSError), match=expected[fault]):
            run()
    assert len(launched) == (0 if fault in {"memory", "disk"} else 1 if fault in {
        "reader", "frame", "lock"} else 2)
    assert all(child.stdout.closed and not psutil.pid_exists(child.pid) for child in launched)
    if fault == "scratch_unknown":
        assert len(removals) == 1 and list(scratch.iterdir()) == removals
        retained, = (slot for token, slot in ledger._capacity._cleanup.items()
                     if token not in original_cleanup)
        funded()
        assert retained.owns(scope[0])
        # Test-only recovery: injected error was before any filesystem action.
        monkeypatch.setattr(shutil, "rmtree", rmtree)
        retained.drain()
    assert not list(scratch.iterdir())
    assert dict(ledger._capacity._cleanup) == original_cleanup
    assert dict(ledger._capacity._owners) == original_memory
    assert dict(ledger._disk_capacity._owners) == original_disk
    assert domain["_CONTROLLED_ENTRY"] is None
