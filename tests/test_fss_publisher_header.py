import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from pllm import model_loader
from pllm.configuration import Model
from pllm.deployment import resources
from pllm.runtime import benchmark_memory
from pllm.runtime._fss_qualification_lock import _select_lock
from test_benchmark_resource_policy import _install_registry_domain, observation


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates/pllm-compiler/tests/fixtures/fss_decoder"


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("fault", [
    None, "lock_grant", "hash_grant", "memory_grant", "scratch_grant", "parent",
    "member", "extent", "publisher", "header", "substitution", "late_member", "late_veto", "oversize",
])
def test_supervised_publisher_header(tmp_path, monkeypatch, capsys, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "python"))
    import attest_publisher_header as attestation

    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        total=64 << 30, available=32 << 30, swap_used=0, reserve=0, pressure="normal"))
    monkeypatch.setattr(resources, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=32 << 30, total=64 << 30, used=32 << 30))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    model = Model.hf("fixture/generated", revision="a" * 40, local_files_only=True)
    cache = tmp_path.resolve() / "models--fixture--generated"
    root = cache / "snapshots" / model.revision
    root.mkdir(parents=True)
    (cache / "blobs").mkdir()
    header = json.dumps({
        "z": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]},
        "a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
    }).encode()
    raw = len(header).to_bytes(8, "little") + header + bytes(8)
    blob = cache / "blobs" / _digest(raw)
    blob.write_bytes(raw)
    for name in attestation.MEMBERS:
        if name == attestation.SHARD:
            (root / name).symlink_to(blob)
        elif fault != "member" or name != "vocab.json":
            (root / name).write_bytes(b"{}")
    checkpoint, lock, _ = model_loader._source_lock(root, model)
    lock_pins = dict(config=_digest(b"{}"), tokenizer=_digest(b"{}"),
                     checkpoint=checkpoint, source_lock=lock)
    pins = attestation.HeaderPins(len(raw), _digest(raw), len(header), _digest(header), 2)
    if fault == "parent":
        lock_pins["source_lock"] = "0" * 64
    elif fault == "publisher":
        pins = replace(pins, publisher_sha256="0" * 64)
    elif fault == "extent":
        pins = replace(pins, shard_bytes=len(raw) + 1)
    elif fault == "header":
        pins = replace(pins, header_sha256="0" * 64)
    price = pins.quote()
    memory = attestation._memory_bytes(price)
    originals = (dict(resources._capacity._owners), dict(resources._disk_capacity._owners),
                 dict(resources._capacity._cleanup))
    launches, lookups, staged = [], [], []
    launch = attestation.ExecutionResourceScope.launch
    collect = attestation.ExecutionResourceScope.collect_bounded_result
    stage = attestation._write_input

    def track_launch(scope, factory, args, **kwargs):
        assert not Path(args[-2]).exists()
        # Only generated tests use checkout Python. The frozen command uses the installed runtime.
        args = tuple(arg for arg in args if arg != "-E")
        if fault == "oversize":
            args = (args[0], "-c", f"print('x' * {attestation.RESULT_BYTES + 1})")
        child = launch(scope, factory, args, **kwargs)
        launches.append((scope, child))
        return child

    def select(check):
        lookups.append(True)
        assert memory in resources._capacity._owners.values()
        assert resources._disk_capacity._owners != originals[1]
        scope, child = launches[0]
        assert scope.thread.is_alive()
        if fault != "oversize":
            assert child.poll() is None
        return _select_lock(root, model, lock_pins, source_limit=1 << 20, cancelled=check)

    def stage_input(path, packet):
        staged.append(path)
        if fault == "substitution":
            blob.rename(blob.with_suffix(".original"))
            blob.write_bytes(raw)
        stage(path, packet)

    def collect_result(scope, child, **kwargs):
        raw = collect(scope, child, **kwargs)
        if fault == "late_member":
            (root / "extra.txt").write_bytes(b"late")
        return raw

    def snapshot():
        if fault == "late_veto" and launches and launches[0][0].final_request:
            _, child = launches[0]
            assert child.stdout.closed and not psutil.pid_exists(child.pid)
            assert not list(scratch.iterdir()) and resources._capacity._owners == originals[0]
            assert resources._disk_capacity._owners == originals[1]
            return observation(pressure="critical")
        return observation()

    monkeypatch.setattr(attestation.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(attestation.ExecutionResourceScope, "collect_bounded_result", collect_result)
    monkeypatch.setattr(attestation, "_write_input", stage_input)
    lock_grant = attestation.LOCK_PRICE
    if fault == "lock_grant":
        lock_grant = replace(lock_grant, read_bytes=lock_grant.read_bytes - 1)
    read_grant = replace(price, hash_input_bytes=price.hash_input_bytes - 1) if fault == "hash_grant" else price

    def run():
        return attestation._supervise(
            select, lock_pins, pins, lock_grant=lock_grant, read_grant=read_grant,
            memory_grant=memory - int(fault == "memory_grant"),
            disk_grant=attestation.SCRATCH_BYTES - int(fault == "scratch_grant"),
            directory=scratch, timeout=10, snapshot=snapshot,
        )

    if fault is None:
        assert run() == (("a", (1,), "F32"), ("z", (1, 2), "BF16"))
    else:
        match = {
            "lock_grant": "read_bytes unfunded", "hash_grant": "hash_input_bytes unfunded",
            "memory_grant": "memory or scratch unfunded", "scratch_grant": "memory or scratch unfunded",
            "parent": "lock or tokenizer pin differs", "member": "logical lock or publisher shard differs",
            "extent": "logical lock or publisher shard differs", "publisher": "logical lock or publisher shard differs",
            "header": "child failed", "substitution": "child failed",
            "late_member": "changed", "late_veto": "observation|pressure",
            "oversize": "exceeds byte limit",
        }[fault]
        with pytest.raises((RuntimeError, ValueError), match=match):
            run()

    unfunded = fault in {"lock_grant", "hash_grant", "memory_grant", "scratch_grant"}
    assert len(launches) == len(lookups) == int(not unfunded)
    assert bool(staged) == (not unfunded and fault not in {"parent", "member", "extent", "publisher"})
    assert all(child.stdout.closed and not psutil.pid_exists(child.pid) and scope._scopefull.state == "RELEASED"
               for scope, child in launches)
    assert not list(scratch.iterdir())
    assert capsys.readouterr() == ("", "")
    assert domain["_CONTROLLED_ENTRY"] is None
    assert (resources._capacity._owners, resources._disk_capacity._owners,
            resources._capacity._cleanup) == originals
