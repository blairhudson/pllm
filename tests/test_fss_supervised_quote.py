import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import time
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


def test_generated_supervised_quote_preflight_without_native(tmp_path):
    subprocess.run(
        [sys.executable, "-IB", "-c", """
import sys
from pathlib import Path

source, fixture = map(Path, sys.argv[1:])
sys.path[:0] = [str(fixture), str(source)]

class NoNative:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pllm._native":
            raise ModuleNotFoundError("native extension absent", name=fullname)

sys.meta_path.insert(0, NoNative())
import numpy
import psutil
import pllm
from pllm.runtime import _authenticated_safetensors, benchmark_resources
import run_supervised_quote
import supervised_quote

assert "pllm._native" not in sys.modules
assert numpy.__version__ and psutil.__version__
for module in (pllm, _authenticated_safetensors, benchmark_resources):
    assert Path(module.__file__).resolve().is_relative_to(source)
for module in (run_supervised_quote, supervised_quote):
    assert Path(module.__file__).resolve().is_relative_to(fixture)
policy = supervised_quote.estimated_continuation_resource_policy()
assert (policy.launch_available_bytes, policy.ongoing_available_bytes,
        policy.aggregate_rss_bytes, policy.allowed_swap_growth_bytes,
        policy.interval_seconds, policy.availability_identity) == (
    5 << 30, 1 << 30, 8 << 30, 0, 0.1,
    "pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1",
)
""", str(ROOT / "python"), str(FIXTURE)],
        cwd=tmp_path, check=True, timeout=15,
    )


def test_generated_quote_reader_ignores_checkout_pythonpath(tmp_path, monkeypatch):
    shadow = tmp_path / "shadow"
    package = shadow / "pllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('shadowed PLLM')\n")
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    subprocess.run(
        [sys.executable, "-EsB", "-c", """
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import pllm
# Only test argv and interpreter isolation; local dev wheels may predate the fixture.
sys.modules["supervised_quote"] = SimpleNamespace(
    __file__=str(Path(sys.argv[1]) / "supervised_quote.py"))
from run_supervised_quote import _reader_command

python, flags, reader = _reader_command()
assert python == sys.executable
assert Path(reader) == Path(sys.argv[1]) / "supervised_quote.py"
probe = "import pllm, sys; print(sys.prefix); print(pllm.__file__)"
origins = subprocess.check_output([python, flags, "-c", probe], text=True)
assert origins.splitlines() == [sys.prefix, pllm.__file__]
""", str(FIXTURE)],
        cwd=tmp_path, check=True, timeout=15,
    )


@pytest.mark.parametrize("valid_digest", [True, False])
def test_pinned_stream_reader_writes_spool_before_digest(tmp_path, monkeypatch, capsys, valid_digest):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    import run_pinned_quote as launcher
    import run_publisher_header as publisher
    from pllm.runtime.source_io import _checkpoint_identity
    from qualification_frames import WeightSpool

    # Exercise pinned reader dispatch and real authenticated streaming with a
    # generated shard; installed-wheel verification has separate tests.
    verified = []

    def verify_runtime(path, digest):
        verified.append((path, digest))

    def verify_wheel(root, archive, digest, *, no_site):
        assert no_site
        verified.append((root, archive, digest))
        return SimpleNamespace(find_spec=lambda *_: None)

    monkeypatch.setattr(launcher, "_verified_artifact", verify_runtime)
    monkeypatch.setattr(publisher, "ExactWheelImports", verify_wheel)
    header = b'{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
    payload = struct.pack("<H", 0x3FC0)
    shard = struct.pack("<Q", len(header)) + header + payload
    digest = hashlib.sha256(shard).hexdigest()
    blob = tmp_path.resolve() / digest
    blob.write_bytes(shard)
    output = tmp_path / "reader.frames"
    control = tmp_path / "reader.json"
    inventory = {"x": ([1], "BF16")}
    spool = WeightSpool.quote(inventory)
    control.write_text(json.dumps([
        [str(blob), blob.name, len(shard), _checkpoint_identity(blob)[6:],
         digest if valid_digest else "0" * 64],
        "model.safetensors", inventory, spool.disk_bytes,
    ]))
    args = ["--scalar-reader", str(tmp_path), str(blob), launcher.SCALAR_WHEEL, str(control),
            str(output), str(time.monotonic() + 10), "--pinned-stream"]
    assert launcher._cli(args) == (0 if valid_digest else 1)
    assert verified == [
        (tmp_path.resolve() / "bin/python", launcher.SCALAR_PYTHON),
        (tmp_path.resolve(), blob, launcher.SCALAR_WHEEL),
    ]
    captured = capsys.readouterr()
    assert captured.out == ""
    if not valid_digest:
        assert captured.err == "pinned FuseFSS qualification refused\n"
        assert output.read_bytes() == b""
        assert not output.with_suffix(".digest").exists()
        return

    assert captured.err == ""
    expected = struct.pack("<IBQI", 0, 2, 0, len(payload)) + payload + b"done"
    assert output.read_bytes() == expected
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert output.with_suffix(".digest").read_bytes() == hashlib.sha256(expected).digest()


@pytest.mark.parametrize("fault", [None, "missing_ack", "after_ack", "memory_close"])
def test_native_refusal_requires_terminal_custody(tmp_path, monkeypatch, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(ROOT / "python"), str(FIXTURE))))
    import run_supervised_quote as launcher
    import supervised_quote as join

    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        available=8 << 30, total=16 << 30, reserve=1 << 30, pressure="normal"))
    monkeypatch.setattr(ledger, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        total=16 << 30, free=8 << 30))
    monkeypatch.setattr(launcher, "_reader_command",
                        lambda: (sys.executable, str(FIXTURE / "supervised_quote.py")))
    supervise = join.supervise_generated
    monkeypatch.setattr(join, "supervise_generated",
                        lambda *args, **kwargs: supervise(*args, **kwargs, snapshot=observation))

    (tmp_path / "config.json").write_text('{"model_type":"qwen2","rope_theta":10000}')
    (tmp_path / "inventory.json").write_text('[["x",[[1],"F32"]]]')
    header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    (tmp_path / "nan.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + struct.pack("<f", float("nan")))
    quote = tmp_path / "quote"
    quote.write_text(f"""#!{sys.executable}
import os, time
from pathlib import Path
from supervised_quote import _await_input
_await_input(Path(os.environ["PLLM_FSS_QUOTE_PACKET"]), time.monotonic() + 10)
raise SystemExit(44)
""")
    quote.chmod(0o700)

    joined = []
    scratch = tmp_path / "append" / "scratch"
    monitor_join = join.ExecutionResourceScope._join_monitor
    original_memory = dict(ledger._capacity._owners)
    original_disk = dict(ledger._disk_capacity._owners)
    original_cleanup = dict(ledger._capacity._cleanup)
    close_memory = ledger._MemoryReservation.close
    lease_error = RuntimeError("generated memory lease close failed")

    def fail_close(memory):
        # Fail before touching the lease, after child and scratch retirement.
        assert not list(scratch.iterdir())
        assert dict(ledger._disk_capacity._owners) == original_disk
        raise lease_error

    def join_monitor(scope):
        # This seam runs after the real child wait and scratch retirement.
        assert not list(scratch.iterdir())
        joined.append(scope)
        if fault == "missing_ack":
            # Stop the real thread in this test without delivering the scope's
            # physical acknowledgement. No live thread survives the test.
            scope.thread.join(timeout=5)
            assert not scope.thread.is_alive()
            raise RuntimeError("generated monitor join acknowledgement lost")
        monitor_join(scope)
        if fault == "after_ack":
            raise RuntimeError("generated monitor join failed after acknowledgement")

    monkeypatch.setattr(join.ExecutionResourceScope, "_join_monitor", join_monitor)
    if fault is None:
        launcher.run(tmp_path, str(quote), "generated", "append", stream_backing=0)
    elif fault == "memory_close":
        with monkeypatch.context() as cleanup_fault:
            cleanup_fault.setattr(ledger._MemoryReservation, "close", fail_close)
            try:
                with pytest.raises(RuntimeError, match="generated memory lease close failed") as refused:
                    launcher.run(tmp_path, str(quote), "generated", "append", stream_backing=0)
                assert refused.value is lease_error
                assert str(refused.value.__cause__) == "bounded result child failed"
                assert join.MEMORY_BYTES in ledger._capacity._owners.values()
                retained, = (slot for token, slot in ledger._capacity._cleanup.items()
                             if token not in original_cleanup)
                assert retained.owns(joined[0])
            finally:
                # Test-only recovery: the injected failure preceded lease mutation.
                cleanup_fault.setattr(ledger._MemoryReservation, "close", close_memory)
                for token, slot in tuple(ledger._capacity._cleanup.items()):
                    if token not in original_cleanup:
                        slot.drain()
        assert dict(ledger._capacity._owners) == original_memory
        assert dict(ledger._capacity._cleanup) == original_cleanup
    else:
        expected = ("resource scope did not release" if fault == "missing_ack"
                    else "resource terminal phase failed: monitor_join")
        with pytest.raises(AssertionError, match=expected) as refused:
            launcher.run(tmp_path, str(quote), "generated", "append", stream_backing=0)
        assert str(refused.value.__context__) == "bounded result child failed"
    scope, = joined
    entry = scope._scopefull
    assert not scope.thread.is_alive()
    if fault == "missing_ack":
        assert domain["_CONTROLLED_ENTRY"] is entry and entry.state == "QUARANTINED"
    else:
        assert domain["_CONTROLLED_ENTRY"] is None and entry.state == "RELEASED"


def _scalar_refusal_frame(join, *, phases=3, **fields):
    return {
        "schema": join.REFUSAL_SCHEMA, "stage": "scan",
        "detail": None, "gate": None, "error": "resource",
        "required": None, "used": None, "limit": None,
        "timing": dict(zip(join.TIMING_FIELDS, (17, 19, 23)[:phases] + (None,) * (3 - phases))),
    } | fields


def test_scalar_refusal_native_matrix(monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import supervised_quote as join

    valid = [
        _scalar_refusal_frame(join, stage="seal", phases=1, error="context"),
        _scalar_refusal_frame(join, stage="binding", phases=1, error="context"),
        _scalar_refusal_frame(join, stage="binding", phases=2, error="context"),
        _scalar_refusal_frame(join, stage="ownership", phases=2),
        _scalar_refusal_frame(join, stage="counts", error="context"),
        _scalar_refusal_frame(join, stage="compile", phases=2, error="allocation"),
        _scalar_refusal_frame(join, stage="compile", phases=2, error="domain",
                              detail="source_compile", gate="program_construction"),
        _scalar_refusal_frame(join, stage="compile", phases=2,
                              detail="resource_quote", gate="resource_accounting"),
        _scalar_refusal_frame(join, detail="schedule_consistency", error="context"),
        _scalar_refusal_frame(join, detail="cumulative_packets"),  # checked-add overflow
    ]
    invalid = [
        valid[0] | {"error": "randomness"},
        valid[3] | {"error": "domain"},
        valid[5] | {"error": "unsupported"},
        valid[6] | {"gate": "kernel_construction"},
        valid[6] | {"detail": "source_seal", "gate": "source_assembly"},
        valid[6] | {"detail": "compile_ownership", "gate": "ownership"},
        valid[7] | {"error": "context"},
        valid[8] | {"error": "resource"},
        valid[9] | {"used": (32 << 30) + 1},
        _scalar_refusal_frame(join, stage="timeout", phases=0, error="cancelled"),
        _scalar_refusal_frame(join, stage="timeout", phases=1, error="resource"),
        _scalar_refusal_frame(join, stage="timeout", error="cancelled",
                              timing=valid[4]["timing"] | {"compile_ns": None}),
        _scalar_refusal_frame(join, detail="aggregate_reservation", error="domain", used=4, limit=7),
        _scalar_refusal_frame(join, detail="aggregate_reservation"),
        _scalar_refusal_frame(join, detail="transport_peak", used=(64 << 20) + 1, limit=64 << 20),
    ]
    valid.extend([
        valid[7] | {"error": "unsupported"},  # wavefront backing rejected before costing
        _scalar_refusal_frame(join, detail="plan_transport", error="allocation"),
        _scalar_refusal_frame(join, detail="wavefront", error="context"),
    ])
    for phases in (1, 2, 3):
        valid.append(_scalar_refusal_frame(join, stage="timeout", phases=phases, error="cancelled"))

    for gate, cap in (
        ("kernels", 1 << 22), ("work", 1 << 38), ("material_bytes", 32 << 30),
        ("frame_bytes", 8 << 30), ("public_copy_bytes", 32 << 30), ("native_bytes", 64 << 20),
    ):
        frame = _scalar_refusal_frame(join, stage="compile", phases=2, detail="resource_quote",
                                      gate=gate, required=cap + 1, limit=cap)
        valid.append(frame)
        invalid.extend(frame | change for change in (
            {"required": cap}, {"required": None}, {"limit": cap - 1}, {"used": 0},
            {"error": "domain"}, {"timing": valid[4]["timing"]},
        ))
        # Kernel count advances one step; the other counters may jump.
        (invalid if gate == "kernels" else valid).append(frame | {"required": cap + 2})

    for detail, cap in (("aggregate_reservation", 64 << 20), ("cumulative_packets", 32 << 30)):
        frame = _scalar_refusal_frame(join, detail=detail, used=cap + 1, limit=cap)
        valid.append(frame)
        invalid.extend(frame | change for change in (
            {"used": cap - 1}, {"used": cap}, {"used": None}, {"limit": 0}, {"required": 1},
            {"gate": "work"}, {"used": 1 << 53}, {"used": True}, {"error": "domain"},
            {"timing": valid[0]["timing"]},
        ))

    for frame in valid:
        parsed = join._scalar_terminal(json.dumps(frame))
        assert isinstance(parsed, join.ScalarRefusal)
        assert parsed.diagnostics == frame
    for frame in invalid:
        with pytest.raises(ValueError, match="generated scalar (refusal|timing) differs"):
            join._scalar_terminal(json.dumps(frame))


@pytest.mark.parametrize(("streaming", "fault"), [
    (False, fault) for fault in (
        None, "memory", "disk", "lock", "reader", "frame", "quote", "cancel", "receipt",
        "oversize", "late_veto", "scratch_unknown",
        "compile_refusal", "scan_refusal", "timeout_refusal", "wrong_stage", "terminal_timeout",
        "impossible_scan", "impossible_timeout", "refusal_cleanup", "refusal_resource",
    )
] + [(True, fault) for fault in (None, "stream_disk", "late_veto")])
def test_generated_supervised_quote(tmp_path, monkeypatch, streaming, fault):
    monkeypatch.syspath_prepend(str(FIXTURE))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(ROOT / "python"), str(FIXTURE))))
    import supervised_quote as join
    from run_supervised_quote import CHILD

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
    terminal_reached = []

    def remove(path, *args, **kwargs):
        if Path(path).parent == scratch:
            removals.append(path)
            terminal_reached.append((Path(path) / "terminal-ready").is_file())
            if fault in {"scratch_unknown", "refusal_cleanup"}:
                raise OSError("generated scratch retirement unconfirmed")
        return rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", remove)
    result = {
        "schema": join.SCHEMA, "profile": join.PROFILE,
        "execution_admitted": False, "layout": join.LAYOUT,
    } | {k: [1] * 32 for k in join.DIGESTS} | {k: 0 for k in join.COUNTS}
    result["records_per_holder"] = 4037
    result["timing"] = dict(zip(join.TIMING_FIELDS, (17, 19, 23)))
    refusal = _scalar_refusal_frame(join, detail="aggregate_reservation",
                                    used=(64 << 20) + 1, limit=64 << 20)
    if fault == "compile_refusal":
        refusal = _scalar_refusal_frame(join, stage="compile", phases=2, detail="resource_quote",
                                        gate="work", required=(1 << 38) + 1, limit=1 << 38)
    elif fault in {"timeout_refusal", "impossible_timeout"}:
        refusal = _scalar_refusal_frame(join, stage="timeout",
                                        phases=1 if fault == "timeout_refusal" else 0,
                                        error="cancelled")
    elif fault == "impossible_scan":
        refusal.update(error="domain", used=4, limit=7)
    elif fault == "wrong_stage":
        # Valid detail for compilation, paired with an incompatible scan stage.
        refusal.update(detail="source_compile")
    refusal_fault = fault in {
        "compile_refusal", "scan_refusal", "timeout_refusal", "wrong_stage",
        "impossible_scan", "impossible_timeout", "refusal_cleanup", "refusal_resource",
    }
    reader_code = """
import io, os, sys
from pathlib import Path
from supervised_quote import _read_shard
path, output, end = sys.argv[1:]
buf = io.BytesIO()
_read_shard(Path(path), float(end), buf)
raw = buf.getvalue()
"""
    if fault == "lock":
        reader_code += f'Path({str(root / "extra.txt")!r}).write_text("late")\n'
    if fault == "reader":
        reader_code += "Path(output).write_bytes(raw[:-4]); sys.exit(2)\n"
    if fault == "frame":
        reader_code += 'raw = b"!" + raw[1:]\n'
    reader_code += "Path(output).write_bytes(raw)\n"
    terminal = refusal if refusal_fault else result
    receipt = json.dumps(terminal if fault != "receipt" else terminal | {"extra": 1}).encode()
    if fault == "oversize":
        receipt = receipt.ljust(join.RESULT_BYTES + 1)
    legacy = struct.pack("<IIIf", 0, 0, 4, 1.5) + b"done"
    spool = struct.pack("<IBQIf", 0, 0, 0, 4, 1.5) + b"done"
    control = hashlib.sha256(spool).digest() if streaming else legacy
    quote_code = f"""
import os, struct, sys, time
from pathlib import Path
from supervised_quote import _await_input
memory, disk, device, digest, path, budget = (
    os.environ[f"PLLM_FSS_QUOTE_{{key}}"]
    for key in ("MEMORY", "DISK", "DEVICE", "CONFIG_DIGEST", "PACKET", "SECONDS"))
assert sys.argv[1:] == ["--exact", "--ignored", "--nocapture"]
assert digest == {hashlib.sha256(config).hexdigest()!r}
path = Path(path)
assert (int(memory), int(disk), int(device)) == (
    {join.MEMORY_BYTES}, {join.SCRATCH_BYTES + join.RESERVE_BYTES}, path.parent.stat().st_dev)
_await_input(path, time.monotonic() + float(budget))
with path.open("rb") as stream:
    packet = stream.read(32769)
assert packet == {struct.pack("<I", len(config)) + config + control!r}
if {streaming!r}:
    assert path.with_name("reader.frames").read_bytes() == {spool!r}
    assert path.with_name("reader.frames").stat().st_mode & 0o077 == 0
path.with_name("terminal-ready").touch()
if {fault == 'terminal_timeout'!r}:
    time.sleep(20)
os.write(1, b"test harness banner must not reach result\\n")
os.write(3, {receipt!r})
sys.exit({2 if fault == "quote" else 0})
"""
    quote_script = scratch.parent / "quote_test_child.py"
    quote_script.write_text(quote_code)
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
        assert len(launched) == 2 and all(psutil.pid_exists(child.pid) for child in launched)
        return select(*args, **kwargs)

    def track_launch(owner, factory, args, **kwargs):
        funded()
        input_path = Path(args[-(4 if streaming else 3)] if launched else args[-2])
        assert not input_path.exists()
        if launched:
            assert psutil.pid_exists(launched[0].pid)
        child = launch(owner, factory, args, **kwargs)
        launched.append(child)
        scope.append(owner)
        return child

    def snapshot():
        # Veto only the actual final observation, after all custody and refunds.
        if ((fault == "late_veto" and scope and scope[0].final_request)
                or (fault == "refusal_resource" and scope and scope[0].final_request)):
            assert launched[0].stdout.closed
            assert all(not psutil.pid_exists(c.pid) for c in launched)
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
            root, model, pins, {"x": ((1,), "F32") if streaming else (1,)}, reader=reader,
            quote=("/bin/sh", "-c", CHILD, "generated-quote", sys.executable, str(quote_script)),
            directory=scratch,
            timeout=2 if fault == "terminal_timeout" else 10, snapshot=snapshot,
            stream_backing=(join.SCRATCH_BYTES if fault == "stream_disk" else 0) if streaming else None,
            cancelled=lambda: fault == "cancel" and len(launched) == 2
            and launched[0].stdout.closed,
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
            "stream_disk": "generated streaming disk envelope",
            "compile_refusal": "stage=compile detail=resource_quote gate=work error=resource",
            "scan_refusal": "stage=scan detail=aggregate_reservation error=resource",
            "timeout_refusal": "stage=timeout error=cancelled native_import_ns=17",
            "wrong_stage": "generated scalar refusal differs",
            "impossible_scan": "generated scalar refusal differs",
            "impossible_timeout": "generated scalar refusal differs",
            "terminal_timeout": "deadline expired",
            "refusal_cleanup": "scratch retirement unconfirmed",
            "refusal_resource": "observation|pressure",
        }
        with pytest.raises((ValueError, RuntimeError, OSError), match=expected[fault]) as caught:
            run()
        if refusal_fault or fault == "terminal_timeout":
            assert terminal_reached == [True]
            assert not scope[0]._scopefull.records["result"].started
            if fault in {"compile_refusal", "scan_refusal", "timeout_refusal"}:
                assert type(caught.value) is join.ScalarRefusal
                assert caught.value.diagnostics == refusal
            else:
                assert not isinstance(caught.value, join.ScalarRefusal)
                if fault in {"refusal_cleanup", "refusal_resource"}:
                    assert caught.value.__cause__.diagnostics == refusal
    assert len(launched) == (0 if fault in {"memory", "disk"} else 2)
    assert all(not psutil.pid_exists(child.pid) for child in launched)
    if launched:
        assert launched[0].stdout.closed
    if fault in {"scratch_unknown", "refusal_cleanup"}:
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
