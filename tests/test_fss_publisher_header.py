import base64
import hashlib
import json
import os
import shutil
import sys
import zipfile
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
    "output_write", "output_flush", "output_fsync", "occupied", "post_link_unlink",
    "pinned_success", "success_log_write", "success_log_flush",
])
def test_supervised_publisher_header(tmp_path, monkeypatch, capsys, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "python"))
    import attest_publisher_header as attestation
    from pllm._cli import benchmark_output

    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        total=64 << 30, available=32 << 30, swap_used=0, reserve=0, pressure="normal"))
    monkeypatch.setattr(resources, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=32 << 30, total=64 << 30, used=32 << 30))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    review = tmp_path / "review"
    review.mkdir(mode=0o700)
    destination = review / "storage.json"
    if fault == "occupied":
        destination.write_bytes(b"previous reviewer result")
    make_temp = benchmark_output.tempfile.NamedTemporaryFile

    class FaultyStage:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.stream, name)

        def write(self, payload):
            if fault == "output_write":
                self.stream.write(payload[:1])
                raise OSError("injected output write failure")
            return self.stream.write(payload)

        def flush(self):
            raise OSError("injected output flush failure")

    def fsync_fault(_):
        raise OSError("injected output fsync failure")

    unlink = Path.unlink

    def unlink_fault(path, *args, **kwargs):
        if path.parent == review and path.name.startswith(".storage.json."):
            assert destination.samefile(path)
            raise OSError("injected post-link staging cleanup failure")
        return unlink(path, *args, **kwargs)

    if fault in {"output_write", "output_flush"}:
        monkeypatch.setattr(benchmark_output.tempfile, "NamedTemporaryFile",
                            lambda *args, **kwargs: FaultyStage(make_temp(*args, **kwargs)))
    if fault == "output_fsync":
        monkeypatch.setattr(benchmark_output.os, "fsync", fsync_fault)
    if fault == "post_link_unlink":
        monkeypatch.setattr(Path, "unlink", unlink_fault)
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
    link = attestation.os.link

    def publish(staged_path, final_path):
        scope, child = launches[0]
        assert child.stdout.closed and not psutil.pid_exists(child.pid)
        assert scope.final_request and not list(scratch.iterdir())
        assert resources._capacity._owners == originals[0]
        assert resources._disk_capacity._owners == originals[1]
        assert staged_path.read_bytes() == b'[["a",[1],"F32"],["z",[1,2],"BF16"]]'
        assert final_path == destination
        return link(staged_path, final_path)

    def track_launch(scope, factory, args, **kwargs):
        assert not Path(args[-2]).exists()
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
            assert not destination.exists() and len(list(review.iterdir())) == 1
            return observation(pressure="critical")
        return observation()

    monkeypatch.setattr(attestation.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(attestation.ExecutionResourceScope, "collect_bounded_result", collect_result)
    monkeypatch.setattr(attestation, "_write_input", stage_input)
    monkeypatch.setattr(attestation.os, "link", publish)
    lock_grant = attestation.LOCK_PRICE
    if fault == "lock_grant":
        lock_grant = replace(lock_grant, read_bytes=lock_grant.read_bytes - 1)
    read_grant = replace(price, hash_input_bytes=price.hash_input_bytes - 1) if fault == "hash_grant" else price

    # Generated controls inject their fixture reader; real invocations use the frozen launcher.
    reader = (sys.executable, "-B", "-c",
              f"import sys; sys.path.insert(0, {str(FIXTURE)!r}); "
              "from pathlib import Path; from attest_publisher_header import _read_child; "
              "_read_child(Path(sys.argv[1]), float(sys.argv[2]))")

    def run():
        return attestation._supervise(
            select, lock_pins, pins, lock_grant=lock_grant, read_grant=read_grant,
            memory_grant=memory - int(fault == "memory_grant"),
            disk_grant=attestation.SCRATCH_BYTES + attestation.RESULT_BYTES
            - int(fault == "scratch_grant"),
            directory=scratch, timeout=10, snapshot=snapshot, destination=destination, reader=reader,
        )

    pinned = fault in {"post_link_unlink", "pinned_success", "success_log_write", "success_log_flush"}
    if fault is None:
        assert run() == (("a", (1,), "F32"), ("z", (1, 2), "BF16"))
    elif pinned:
        import run_publisher_header as launcher

        def select_generated(selected_model, *, cancelled):
            assert selected_model == model
            return select(cancelled)

        def process_exit(code):
            raise SystemExit(code)

        calls = []

        class BrokenSuccessLog:
            def write(self, line):
                assert destination.is_file() and list(review.iterdir()) == [destination]
                calls.append(line)
                if fault == "success_log_write":
                    raise OSError("injected success-log write failure")
                return len(line)

            def flush(self):
                calls.append("flush")
                raise OSError("injected buffered success-log flush failure")

        scope_init = attestation.ExecutionResourceScope.__init__

        def init_generated_scope(scope, policy, **kwargs):
            scope_init(scope, policy, **{**kwargs, "snapshot": snapshot})

        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "pllm.runtime.fss_benchmark_audit", SimpleNamespace(
                MODEL=model.source, REVISION=model.revision, SNAPSHOT_PINS=lock_pins,
            ))
            patch.setattr(attestation, "PINNED_HEADER", pins)
            patch.setattr(attestation, "_select_pinned_lock", select_generated)
            patch.setattr(attestation.ExecutionResourceScope, "__init__", init_generated_scope)
            patch.setattr(launcher.os, "_exit", process_exit)
            if fault.startswith("success_log_"):
                patch.setattr(sys, "stderr", BrokenSuccessLog())
            with pytest.raises(SystemExit) as exit_status:
                launcher._publish_pinned(attestation, scratch, destination, reader)
        assert exit_status.value.code == {"post_link_unlink": 74, "pinned_success": 0}.get(fault, 75)
        if fault.startswith("success_log_"):
            assert json.loads(calls[0])["retired"] is True
            assert calls[1:] == (
                ["flush", "publisher header output committed; success log failed\n", "flush"]
                if fault == "success_log_flush" else
                ["publisher header output committed; success log failed\n"]
            )
    else:
        match = {
            "lock_grant": "read_bytes unfunded", "hash_grant": "hash_input_bytes unfunded",
            "memory_grant": "memory or scratch unfunded", "scratch_grant": "memory or scratch unfunded",
            "parent": "lock or tokenizer pin differs", "member": "logical lock or publisher shard differs",
            "extent": "logical lock or publisher shard differs", "publisher": "logical lock or publisher shard differs",
            "header": "child failed", "substitution": "child failed",
            "late_member": "changed", "late_veto": "observation|pressure",
            "oversize": "exceeds byte limit",
            "output_write": "injected output write", "output_flush": "injected output flush",
            "output_fsync": "injected output fsync", "occupied": "File exists",
        }[fault]
        with pytest.raises((RuntimeError, ValueError, OSError), match=match):
            run()

    unfunded = fault in {"lock_grant", "hash_grant", "memory_grant", "scratch_grant"}
    assert len(launches) == len(lookups) == int(not unfunded)
    assert bool(staged) == (not unfunded and fault not in {"parent", "member", "extent", "publisher"})
    assert all(child.stdout.closed and not psutil.pid_exists(child.pid) and scope._scopefull.state == "RELEASED"
               for scope, child in launches)
    assert not list(scratch.iterdir())
    if fault is None or pinned:
        assert destination.read_bytes() == b'[["a",[1],"F32"],["z",[1,2],"BF16"]]'
        assert destination.stat().st_mode & 0o777 == 0o600
        if fault != "post_link_unlink":
            assert list(review.iterdir()) == [destination]
        else:
            sibling, = review.glob(".storage.json.*.tmp")
            assert sibling.samefile(destination)
            unlink(sibling)
    elif fault == "occupied":
        assert destination.read_bytes() == b"previous reviewer result"
        assert list(review.iterdir()) == [destination]
    else:
        assert not list(review.iterdir())
    captured = capsys.readouterr()
    assert captured.out == ""
    if fault == "pinned_success":
        assert json.loads(captured.err)["retired"] is True
    elif fault == "post_link_unlink":
        assert captured.err == "publisher header output committed; staging cleanup failed\n"
    else:
        assert captured.err == ""
    assert domain["_CONTROLLED_ENTRY"] is None
    assert (resources._capacity._owners, resources._disk_capacity._owners,
            resources._capacity._cleanup) == originals


@pytest.mark.parametrize("fault", [None, "wheel", "module", "origin", "install"])
def test_publisher_header_wheel_binding(tmp_path, monkeypatch, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_publisher_header as launcher

    root = tmp_path.resolve()
    site = root / "site"
    module = site / "pllm/__init__.py"
    module.parent.mkdir(parents=True)
    data = b"frozen = 1\n"
    module.write_bytes(data if fault != "module" else b"frozen = 2\n")
    archive = root / "frozen.whl"
    checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    with zipfile.ZipFile(archive, "w") as wheel:
        wheel.writestr("pllm/__init__.py", data)
        wheel.writestr("pllm_run.dist-info/RECORD", f"pllm/__init__.py,sha256={checksum},{len(data)}\n")
    monkeypatch.setattr(launcher, "sys", SimpleNamespace(
        flags=SimpleNamespace(isolated=True), dont_write_bytecode=True, prefix=str(root),
        executable=str(root / "bin/python"), modules={},
    ))
    monkeypatch.setattr(launcher.sysconfig, "get_path", lambda _: str(site))
    monkeypatch.setattr(launcher, "distribution", lambda _: SimpleNamespace(
        read_text=lambda _: json.dumps({"url": archive.as_uri() if fault != "install" else "wrong"}),
        locate_file=lambda entry: site / entry,
        files=["pllm/__init__.py"] if fault != "origin" else [],
    ))
    digest = _digest(archive.read_bytes())
    if fault in {"wheel", "install"}:
        with pytest.raises(ValueError, match="SHA-256 differs|install origin differs"):
            launcher.ExactWheelImports(root, archive, digest if fault == "install" else "0" * 64)
        return
    verifier = launcher.ExactWheelImports(root, archive, digest)
    if fault in {"module", "origin"}:
        with pytest.raises(ImportError, match="digest|origin"):
            verifier.find_spec("pllm")
    else:
        assert verifier.find_spec("pllm").origin == str(module)
