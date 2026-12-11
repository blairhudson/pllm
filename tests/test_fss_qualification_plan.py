import hashlib
import json
import os
import select
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pllm.deployment import resources as ledger
from pllm.runtime import benchmark_memory, fss_benchmark_audit
from test_benchmark_resource_policy import _install_registry_domain, observation, policy


FIXTURE = Path(__file__).resolve().parents[1] / "crates/pllm-compiler/tests/fixtures/fss_decoder"
ROTARY = "0d057add69453c97e0cd97aa293ecdfbdc80db10dca05913190d4ec656254bf3"
INVENTORY = "6ec9ca5cd4b39874fbff4717355eb3542f033391a0a301957295bca70ac46db7"


@pytest.fixture
def contract(monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    config = b"generated metadata only"
    pins = dict(config=hashlib.sha256(config).hexdigest(),
                checkpoint="a" * 64, source_lock="b" * 64, tokenizer="c" * 64)
    physical = {
        "model.embed_tokens.weight": ([151936, 896], "rows_features"),
        "model.norm.weight": ([896], "features"),
    }
    ops = []
    for layer in range(24):
        prefix = f"model.layers.{layer}"
        for key in ("input_layernorm", "post_attention_layernorm"):
            physical[f"{prefix}.{key}.weight"] = ([896], "features")
        for key, width in (("q", 896), ("k", 128), ("v", 128)):
            physical[f"{prefix}.self_attn.{key}_proj.weight"] = ([width, 896], "output_input")
            physical[f"{prefix}.self_attn.{key}_proj.bias"] = ([width], "features")
        physical[f"{prefix}.self_attn.o_proj.weight"] = ([896, 896], "output_input")
        for key in ("gate", "up", "down"):
            shape = [896, 4864] if key == "down" else [4864, 896]
            physical[f"{prefix}.mlp.{key}_proj.weight"] = (shape, "output_input")
        for key in ("q", "k"):
            ops.append(dict(id=f"layer.{layer}.rope_{key}", operator="rotary_embedding",
                            output_shape=[1, 14 if key == "q" else 2, 1, 64],
                            attributes=dict(theta=1_000_000, rotary_dimensions=64,
                                            pairing="split_half", position_policy="sequential_absolute",
                                            coefficient_profile="pllm.numeric.rope.q30.libm.v1",
                                            tail_policy="unchanged")))
    payload = 2 * 494032768
    manifest = dict(pins=pins.copy(), shard_bytes=payload + (64 << 10),
                    tensors={name: [shape.copy(), layout, "BF16"]
                             for name, (shape, layout) in physical.items()},
                    rotary_sha256={op["id"]: ROTARY for op in ops})
    native = dict(
        source_config_sha256=pins["config"], input_rows=1, output_tokens=2, width=896,
        vocabulary=151936, numeric_profile="fusefss.dense-rope-checked-ranges-ring50-q12.v1",
        capacity="decoder", maximum_sequence=2, plan={"prefill": {"operations": ops}},
        source_shapes={name: shape for name, (shape, _) in physical.items()},
        source_layouts={name: layout for name, (_, layout) in physical.items()},
        rotary_shapes={op["id"]: [2, 64] for op in ops}, source_disk_bytes=4 << 30,
        ingestion_peak_bound=32 << 20, compile_prepare_peak_bound=64 << 20,
        scan_allocation_cap=64 << 20, work_limit=1 << 38,
    )
    return manifest, native, pins, config


def _bind(manifest, native, pins, *, digest=None, rss=8 << 30):
    from qualification_plan import QualificationPlan

    raw = json.dumps(manifest, sort_keys=True).encode()
    return QualificationPlan.bind(raw, digest or hashlib.sha256(raw).hexdigest(), native, pins,
                                  aggregate_rss_bytes=rss)


def test_pinned_geometry_source_quote_and_lock_handoff(contract):
    manifest, native, pins, config = contract
    plan = _bind(manifest, native, pins)
    ordered = b"".join(json.dumps([name, *entry], separators=(",", ":")).encode() + b"\n"
                       for name, entry in sorted(manifest["tensors"].items()))
    assert hashlib.sha256(ordered).hexdigest() == INVENTORY
    assert len(plan.spool.inventory) == 290
    assert plan.shard_bytes == manifest["shard_bytes"]
    assert sum(tensor[-1] for tensor in plan.spool.inventory) == 988065536
    assert plan.disk_bytes == plan.spool.disk_bytes + native["source_disk_bytes"] + (1 << 20)
    assert plan.reader_hash_bytes > 2 * plan.shard_bytes
    assert plan.reader_pread_bytes > plan.shard_bytes
    assert plan.memory_bytes == (321 << 20)
    selection = SimpleNamespace(snapshot_pins=pins.copy(), config=config,
                                blob=SimpleNamespace(size=plan.shard_bytes), recheck=Mock())
    plan.verify_selection(selection)
    selection.recheck.assert_called_once_with()
    selection.blob.size -= 1
    with pytest.raises(ValueError, match="lock differs"):
        plan.verify_selection(selection)
    selection.recheck.assert_called_once_with()


def test_metadata_phase_binds_native_totals_and_funds_before_descriptor(contract, monkeypatch):
    import qualification_plan

    manifest, native, pins, config = contract
    raw = json.dumps(manifest, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    totals = {key: native[key] for key in (
        "source_disk_bytes", "ingestion_peak_bound", "compile_prepare_peak_bound",
        "scan_allocation_cap", "work_limit")}
    bind = qualification_plan.QualificationPlan.bind_metadata
    with pytest.raises(ValueError, match="preflight totals"):
        bind(raw, digest, dict(native, ingestion_peak_bound=1), pins,
             expected_native_totals=totals, aggregate_rss_bytes=8 << 30)
    plan = bind(raw, digest, native, pins, expected_native_totals=totals,
                aggregate_rss_bytes=8 << 30)
    peak = 32 << 20
    price = plan.metadata_price(native_metadata_peak=peak)
    assert price.hash_bytes < plan.reader_hash_bytes
    assert price.pread_bytes < plan.reader_pread_bytes
    assert price.memory_bytes == (305 << 20)
    assert price.disk_bytes == 1 << 20 < plan.disk_bytes
    verify = Mock()
    monkeypatch.setattr(qualification_plan, "_verify_shard_metadata", verify)
    selection = SimpleNamespace(snapshot_pins=dict(pins, source_lock="0" * 64), config=config,
                                blob=SimpleNamespace(size=plan.shard_bytes),
                                shard_name="mock.safetensors", recheck=Mock())
    args = dict(native_metadata_peak=peak, cancelled=lambda: False)
    for field in ("memory_bytes", "disk_bytes", "pread_bytes", "pread_calls", "hash_bytes"):
        grant = replace(price, **{field: getattr(price, field) - 1})
        with pytest.raises(ValueError, match=f"{field} unfunded"):
            plan.verify_metadata(selection, grant=grant, **args)
    with pytest.raises(ValueError, match="lock differs"):
        plan.verify_metadata(selection, grant=price, **args)
    verify.assert_not_called()
    selection.recheck.assert_not_called()
    selection.snapshot_pins = pins
    assert plan.verify_metadata(selection, grant=price, **args) == price
    assert selection.recheck.call_count == 2
    verify.assert_called_once()


@pytest.mark.parametrize(("substitution", "reason"), [
    ("dtype", "manifest pin"),
    ("orientation", "physical layout"),
    ("shape", "physical layout"),
    ("missing", "physical inventory"),
    ("rotary", "host rotary"),
    ("theta", "rotary geometry"),
    ("config", "profile or lock"),
    ("work", "work limit"),
    ("memory", "owner overlap"),
])
def test_pinned_geometry_refuses_substitution(contract, substitution, reason):
    manifest, native, pins, _ = contract
    digest = None
    rss = 8 << 30
    square = "model.layers.0.self_attn.q_proj.weight"
    if substitution == "dtype":
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        manifest["tensors"][square][2] = "F16"  # same byte extent, different meaning
    elif substitution == "orientation":
        native["source_layouts"][square] = "input_output"  # square shape is unchanged
    elif substitution == "shape":
        manifest["tensors"][square][0].reverse()
        manifest["tensors"][square][0][0] += 1
    elif substitution == "missing":
        native["source_shapes"].pop(square)
    elif substitution == "rotary":
        manifest["rotary_sha256"]["layer.0.rope_q"] = "0" * 64
    elif substitution == "theta":
        native["plan"]["prefill"]["operations"][0]["attributes"]["theta"] = 10_000
    elif substitution == "config":
        native["source_config_sha256"] = "0" * 64
    elif substitution == "work":
        native["work_limit"] += 1
    elif substitution == "memory":
        rss = 320 << 20
    with pytest.raises(ValueError, match=reason):
        _bind(manifest, native, pins, digest=digest, rss=rss)


def test_reviewed_full_width_manifest_rejects_storage_dtype_substitution(contract):
    from run_pinned_quote import MANIFEST, _bind as bind_pinned

    generated, *_ = contract
    rows = tuple((name, tuple(shape), dtype)
                 for name, (shape, _, dtype) in sorted(generated["tensors"].items()))
    metadata, plan = bind_pinned(rows)
    assert (metadata.manifest_pin, metadata.rotary_count, len(metadata.inventory)) == (
        MANIFEST, 48, 290)
    assert (metadata.price.hash_bytes, metadata.price.pread_bytes, metadata.price.pread_calls) == (
        1_984_715_328, 996_617_505, 15_209)
    assert (metadata.price.memory_bytes, metadata.price.disk_bytes) == (386_924_544, 1 << 20)
    assert (plan.memory_bytes, plan.disk_bytes) == (336_592_896, 4_962_954_064)
    assert (plan.backing_bytes, plan.spool.disk_bytes) == (3_973_580_800, 988_324_688)
    assert metadata.native_totals == plan.native_totals
    totals = json.loads(metadata.acknowledgement)["totals"]
    assert totals == dict(plan.native_totals) == {
        "source_disk_bytes": 3_973_580_800,
        "ingestion_peak_bound": 16_708_449,
        "compile_prepare_peak_bound": 46_134_985,
        "scan_allocation_cap": 64 << 20,
        "work_limit": 1 << 38,
    }
    name, shape, _ = rows[0]
    with pytest.raises(ValueError, match="attested shape/dtype"):
        bind_pinned(((name, shape, "F16"), *rows[1:]))


@pytest.fixture
def scalar_receipt(contract):
    import supervised_quote as join
    from run_pinned_quote import TOTALS

    return dict.fromkeys(join.COUNTS, 0) | {
        "schema": join.SCHEMA, "profile": join.PROFILE,
        "execution_admitted": False, "layout": list(join.RECEIPT_LAYOUT),
        **{key: [n] * 32 for n, key in enumerate(join.DIGESTS, 1)},
        "timing": dict.fromkeys(join.TIMING_FIELDS, 15),
        "records_per_holder": 17, "largest_packet_bytes": 100,
        "cumulative_packet_bytes_per_holder": 1_200, "guard_disk_bytes_per_holder": 33 * 64,
        "work": 200, "frames_per_holder": 6, "frame_bytes": 1_200, "material_bytes": 1_200,
        "scan_peak_bytes": 1024, "source_disk_bytes": TOTALS["source_disk_bytes"],
        "ingestion_peak_bytes": TOTALS["ingestion_peak_bound"],
        "compile_prepare_peak_bytes": TOTALS["compile_prepare_peak_bound"],
        "sampled_peak_aggregate_rss_bytes": 200 << 20, "minimum_available_bytes": 8 << 30,
        "maximum_swap_used_growth_bytes": 0, "maximum_swapout_growth_bytes": 0,
    }


def test_full_width_scalar_prices_whole_request_tape_and_guard(scalar_receipt, tmp_path, monkeypatch):
    from run_pinned_quote import _compare

    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=15 << 30))
    report = _compare(scalar_receipt, tmp_path)
    assert report["tape_per_holder_bytes"] == 1_200 + 17 * 40
    assert report["request_disk_with_reserve_bytes"] == 14_068_226_048 + 2 * (1_880 + 2_112)
    assert report["request_disk_fits_observed_free"]
    assert report["qualification_eligible"] is False
    assert report["commitment_binding"] == "authenticated_input_lineage_only"
    with pytest.raises(ValueError, match="qualification scalar parent refused"):
        _compare(scalar_receipt | {"guard_disk_bytes_per_holder": 33 * 32}, tmp_path)


def test_scalar_disk_gate_samples_private_scratch_through_final_check(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_pinned_quote as pinned
    from pllm.runtime import host_swap

    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    host = Mock(return_value={"swap_used_bytes": 100, "swapout_bytes": 200})
    disk = Mock(side_effect=[
        SimpleNamespace(free=pinned.SCALAR_DISK - 1),
        SimpleNamespace(free=pinned.SCALAR_DISK),
        SimpleNamespace(free=2 << 30),
        SimpleNamespace(free=(2 << 30) - 1),
    ])
    monkeypatch.setattr(host_swap, "host_snapshot", host)
    monkeypatch.setattr(pinned.shutil, "disk_usage", disk)
    sample = pinned._scalar_snapshot(scratch, 2 << 30)
    with pytest.raises(ValueError, match="scratch resource observation refused"):
        sample()
    assert sample() is host.return_value
    assert sample() is host.return_value
    with pytest.raises(ValueError, match="scratch resource observation refused"):
        sample()
    assert host.call_count == 2
    assert all(call.args == (scratch,) for call in disk.call_args_list)
    scratch.rename(tmp_path / "retired")
    scratch.mkdir(mode=0o700)
    disk.side_effect = None
    disk.return_value = SimpleNamespace(free=pinned.SCALAR_DISK)
    with pytest.raises(ValueError, match="scratch resource observation refused"):
        sample()
    assert host.call_count == 2


@pytest.mark.parametrize("updates", [{"swap_used_bytes": 99}, {"swapout_bytes": 201}])
def test_scalar_requires_flat_swap_usage_and_swapouts(tmp_path, monkeypatch, updates):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_pinned_quote as pinned
    from pllm.runtime import host_swap

    baseline = {"swap_used_bytes": 100, "swapout_bytes": 200}
    monkeypatch.setattr(host_swap, "host_snapshot", Mock(side_effect=[baseline, baseline | updates]))
    monkeypatch.setattr(pinned.shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=pinned.SCALAR_DISK))
    sample = pinned._scalar_snapshot(tmp_path, 2 << 30)
    assert sample() == baseline
    with pytest.raises(ValueError, match="qualification swap changed"):
        sample()


def test_scalar_commands_bind_only_frozen_no_site_and_same_pid_leaves(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_pinned_quote as pinned
    from run_supervised_quote import CHILD

    environment = tmp_path / "runtime"
    wheel = tmp_path / "retained.whl"
    executable = tmp_path / "retained-libtest"
    verify = Mock(side_effect=lambda path, _: path)
    monkeypatch.setattr(pinned, "_verified_artifact", verify)
    with pytest.raises(ValueError, match="artifact pins differ"):
        pinned._scalar_commands(environment, wheel, pinned.SCALAR_WHEEL, executable, "changed")
    verify.assert_not_called()

    reader, quote = pinned._scalar_commands(
        environment, wheel, pinned.SCALAR_WHEEL, executable, pinned.SCALAR_LIBTEST)
    assert reader[:4] == (str(environment / "bin/python"), "-IBS", "-X", "pycache_prefix=/dev/null")
    assert reader[5:] == ("--scalar-reader", str(environment), str(wheel), pinned.SCALAR_WHEEL)
    assert quote == ("/bin/bash", "--noprofile", "--norc", "-c", CHILD, "pinned-qualification",
                     str(executable), pinned.SELECTOR + "::generated_quote_child")
    assert 'exec "$exe" "$selector" --exact --ignored --nocapture' in CHILD
    assert [call.args for call in verify.call_args_list] == [
        (Path("/bin/bash"), pinned.SCALAR_SHELL), (executable, pinned.SCALAR_LIBTEST)]


def test_scalar_fixture_imports_ignore_unlisted_files_and_package_shadows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    from run_pinned_quote import _ScalarFixtureImports

    source = tmp_path / "supervised_quote.py"
    source.write_text("trusted = True\n")
    shadow = tmp_path / "supervised_quote"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("trusted = False\n")
    finder = _ScalarFixtureImports(tmp_path)
    assert finder.find_spec("supervised_quote").origin == str(source)
    assert finder.find_spec("json") is None
    source.unlink()
    source.symlink_to(shadow / "__init__.py")
    with pytest.raises(ImportError, match="fixture source differs"):
        finder.find_spec("supervised_quote")


def test_scalar_import_tree_binds_paths_and_bytes_but_not_unreachable_cache(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(FIXTURE))
    from run_pinned_quote import _import_tree_digest

    module = tmp_path / "example.py"
    module.write_text("v = 1\n")
    baseline = _import_tree_digest(tmp_path)
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "example.cpython-313.pyc").write_bytes(b"ignored")
    assert _import_tree_digest(tmp_path) == baseline
    module.write_text("v = 2\n")
    assert _import_tree_digest(tmp_path) != baseline
    (tmp_path / "alias.py").symlink_to(module)
    with pytest.raises(ValueError, match="import entry differs"):
        _import_tree_digest(tmp_path)


@pytest.fixture
def scalar_public_success(scalar_receipt, tmp_path, monkeypatch):
    import run_pinned_quote as pinned

    with monkeypatch.context() as patch:
        patch.setattr(pinned, "SCALAR_COMMITMENTS", {
            key: bytes(scalar_receipt[key]) for key in ("source", "input_digest")
        })
        patch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=32 << 30))
        assert not list(tmp_path.iterdir())
        return pinned._stage_scalar(scalar_receipt, tmp_path)


@pytest.mark.parametrize("fault", [None, "collector", "framing", "finish"])
def test_scalar_bootstrap_hands_off_only_after_owned_controller_exit(
        tmp_path, monkeypatch, fault, scalar_public_success):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_pinned_quote as pinned

    events = []
    child = object()
    scope = Mock()
    scope.clock.return_value = 20
    scope.remaining.return_value = pinned.SCALAR_SECONDS
    scope.launch.return_value = child
    scope._scopefull.records = {"result": SimpleNamespace(bind=lambda action: action)}
    scope._scopefull.run.side_effect = lambda action: action()

    def collect(process, *, timeout):
        assert process is child and timeout == pinned.SCALAR_SECONDS
        if fault == "collector":
            raise ValueError("collector")
        events.append("controller exited")
        return b'[true, "bad"]' if fault == "framing" else json.dumps(scalar_public_success).encode()

    def finish():
        assert events == ["controller exited"]
        if fault == "finish":
            raise ValueError("finish")
        events.append("scope finished")

    scope.collect_bounded_result.side_effect = collect
    scope.finish.side_effect = finish
    scope._success_handoff.side_effect = lambda: events.append("scope released")
    join = SimpleNamespace(ExecutionResourceScope=Mock(return_value=scope), RESERVE_BYTES=2 << 30)
    wheel = tmp_path / "retained.whl"
    monkeypatch.setattr(pinned, "_load_runtime", lambda *_, **__: (join, tmp_path, wheel))
    monkeypatch.setattr(pinned, "_scalar_policy", lambda _: object())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("PYTHONPATH", "ignore")
    monkeypatch.setenv("DYLD_INSERT_LIBRARIES", "ignore")
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    args = ("--scalar", str(tmp_path), str(wheel), pinned.SCALAR_WHEEL,
            "review", str(scratch), "libtest", pinned.SCALAR_LIBTEST)
    if fault:
        with pytest.raises(ValueError):
            pinned._run_bootstrap(args)
        scope._success_handoff.assert_not_called()
        scope._failure_handoff.assert_called_once()
    else:
        assert pinned._run_bootstrap(args) == scalar_public_success
        assert events == ["controller exited", "scope finished", "scope released"]
        scope._failure_handoff.assert_not_called()
    launch = scope.launch.call_args
    assert launch.args[1][1:4] == pinned.SCALAR_PYTHON_FLAGS
    assert launch.args[1][5] == "--scalar-controller"
    assert launch.kwargs["result_limit"] == pinned.SCALAR_RESULT_BYTES
    assert set(launch.kwargs["env"]) <= {"HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE"}


@pytest.mark.parametrize("raw", [
    b"invalid JSON", b"{}", b"[0]", b"[true,\"{}\"]",
    b"[1,\"private text\"]", b"[0,\"arbitrary\"]", b'[1,"null"]',
    b'[1,"{\\"schema\\": \\"unrecognized\\", \\"retired\\": true}"]',
    json.dumps((1, '{"schema":"unrecognized","schema":"pllm.fss.scalar-parent-refusal.v1",'
                   '"retired":true,"execution_admitted":false,"qualification_eligible":false,'
                   '"stage":"reader","reason":"child_nonzero"}')).encode(),
])
def test_scalar_controller_rejects_unknown_envelopes(contract, raw):
    from run_pinned_quote import _decode_controller_result

    with pytest.raises(ValueError):
        _decode_controller_result(raw)


@pytest.mark.parametrize("status,changes", [
    (1, {}), (0, {"phase": "metadata"}), (0, {"scope": "full"}),
    (0, {"execution_admitted": True}), (0, {"qualification_eligible": 0}),
    (0, {"retired": False}), (0, {"commitment_binding": "authenticated_input_lineage_only"}),
    (0, {"plan": [3] * 32}), (0, {"source": [1] * 32}), (0, {"scan_peak_bytes": True}),
    (0, {"timing": {}}), (0, {"unexpected": "private"}),
])
def test_scalar_controller_rejects_wrong_success_fields(scalar_public_success, status, changes):
    from run_pinned_quote import _decode_controller_result

    row = json.loads(scalar_public_success[1]) | changes
    with pytest.raises(ValueError):
        _decode_controller_result(json.dumps((status, json.dumps(row))))


def test_scalar_controller_reuses_bounded_refusal_schemas(scalar_receipt):
    import run_pinned_quote as pinned
    import supervised_quote as join

    native = {
        "schema": join.REFUSAL_SCHEMA, "stage": "seal", "error": "domain",
        **dict.fromkeys(("detail", "gate", "required", "used", "limit")),
        "timing": dict.fromkeys(join.TIMING_FIELDS) | {"native_import_ns": 1},
    }
    parent = {"schema": pinned.PARENT_REFUSAL_SCHEMA, "stage": "reader",
              "reason": "child_nonzero", "retired": True,
              "execution_admitted": False, "qualification_eligible": False}
    counters = {key: scalar_receipt[key] for key in join.COUNTS}
    comparison = join.ScalarComparisonRefusal(
        "material_tape_budget", counters, pinned.SCALAR_SOURCE_BINDING).diagnostic
    for row in (native, parent, comparison):
        line = json.dumps(row, sort_keys=True)
        expected = str(join._scalar_terminal(line)) if row is native else line
        assert pinned._decode_controller_result(json.dumps((1, line))) == (1, expected)
        with pytest.raises(ValueError):
            pinned._decode_controller_result(json.dumps((0, line)))
        with pytest.raises(ValueError):
            pinned._decode_controller_result(json.dumps((1, json.dumps(row | {"secret": "x"}))))
    with pytest.raises(ValueError):
        pinned._decode_controller_result(json.dumps((1, json.dumps(native | {"error": "secret"}))))


@pytest.mark.parametrize("status", [0, 1])
def test_scalar_script_keeps_incidental_output_private(monkeypatch, capfd, status):
    monkeypatch.syspath_prepend(str(FIXTURE))
    import run_pinned_quote as pinned

    def run(_):
        os.write(1, b"private stdout\n")
        os.write(2, b"private stderr\n")
        return status, "final record"

    monkeypatch.setattr(pinned, "_run_bootstrap", run)
    stdout, stderr = os.dup(1), os.dup(2)
    try:
        assert pinned._script(["--scalar"]) == status
    finally:
        os.dup2(stdout, 1)
        os.dup2(stderr, 2)
        os.close(stdout)
        os.close(stderr)
    assert capfd.readouterr() == (("", "final record\n") if status else ("final record\n", ""))


@pytest.mark.parametrize("case", ["held_success", "refusal", "nonzero", "overflow", "invalid", "final_veto"])
def test_scalar_outer_public_fd_controls(case, scalar_public_success, tmp_path, monkeypatch):
    import psutil
    import run_pinned_quote as pinned
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    domain = _install_registry_domain(monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    ready, release = tmp_path / "ready", tmp_path / "release"
    success = json.dumps(scalar_public_success).encode()
    refusal = json.dumps({
        "schema": pinned.PARENT_REFUSAL_SCHEMA, "stage": "reader", "reason": "child_nonzero",
        "retired": True, "execution_admitted": False, "qualification_eligible": False,
    }, sort_keys=True)
    payload = {
        "refusal": json.dumps((1, refusal)).encode(),
        "overflow": b"x" * (pinned.SCALAR_RESULT_BYTES + 1),
        "invalid": b'[0, "{\\"phase\\":\\"wrong\\"}"]',
    }.get(case, success)
    after_collect = threading.Event()
    veto_sampled = threading.Event()
    scopes = []

    class GeneratedControllerScope(ExecutionResourceScope):
        def launch(self, factory, command, **kwargs):
            assert command[5] == "--scalar-controller"
            return super().launch(factory, [
                sys.executable, *pinned.SCALAR_PYTHON_FLAGS, "-c", """
import os, sys, time
from pathlib import Path
case, raw, ready, release = sys.argv[1:]
with os.fdopen(1, "wb") as result:
    result.write(bytes.fromhex(raw))
if case == "held_success":
    Path(ready).touch()
    until = time.monotonic() + 5
    while not Path(release).is_file():
        if time.monotonic() >= until:
            raise SystemExit(90)
        time.sleep(0.01)
raise SystemExit(3 if case == "nonzero" else 0)
""", case, payload.hex(), str(ready), str(release),
            ], **kwargs)

        def collect_bounded_result(self, child, *, timeout):
            result = super().collect_bounded_result(child, timeout=timeout)
            after_collect.set()
            return result

    def snapshot():
        if case == "final_veto" and after_collect.is_set():
            veto_sampled.set()
            return observation(pressure="critical")
        return observation()

    def create_scope(resource_policy, *, snapshot):
        scope = GeneratedControllerScope(resource_policy, snapshot=snapshot)
        scopes.append(scope)
        return scope

    wheel = tmp_path / "generated.whl"
    join = SimpleNamespace(ExecutionResourceScope=create_scope, RESERVE_BYTES=2 << 30)
    monkeypatch.setattr(pinned, "_load_runtime", lambda *_, **__: (join, tmp_path, wheel))
    monkeypatch.setattr(pinned, "_scalar_snapshot", lambda *_: snapshot)
    monkeypatch.setattr(pinned, "_scalar_policy", lambda _: policy())
    monkeypatch.setattr(pinned, "SCALAR_SECONDS", 8)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    args = ["--scalar", str(tmp_path), str(wheel), pinned.SCALAR_WHEEL,
            "unused-review", str(scratch), "unused-executable", pinned.SCALAR_LIBTEST]

    with (os.fdopen(os.dup(1), "wb") as saved_out, os.fdopen(os.dup(2), "wb") as saved_err):
        public_out, public_err = os.pipe(), os.pipe()
        observation_errors = []

        def check_held_child():
            try:
                deadline = time.monotonic() + 4
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                assert ready.exists()
                assert not after_collect.is_set()
                poll = select.poll()
                for read_fd, _ in (public_out, public_err):
                    poll.register(read_fd, select.POLLIN)
                assert poll.poll(100) == []
            except BaseException as error:
                observation_errors.append(error)
            finally:
                release.touch()

        observer = threading.Thread(target=check_held_child) if case == "held_success" else None
        os.dup2(public_out[1], 1)
        os.dup2(public_err[1], 2)
        os.close(public_out[1])
        os.close(public_err[1])
        try:
            if observer is not None:
                observer.start()
            status = pinned._script(args)
        finally:
            os.dup2(saved_out.fileno(), 1)
            os.dup2(saved_err.fileno(), 2)
            if observer is not None:
                observer.join(5)
            with os.fdopen(public_out[0], "rb") as out, os.fdopen(public_err[0], "rb") as err:
                actual_out, actual_err = out.read(), err.read()

    assert not observation_errors
    if case == "held_success":
        assert (status, actual_out, actual_err) == (0, (scalar_public_success[1] + "\n").encode(), b"")
    elif case == "refusal":
        assert (status, actual_out, actual_err) == (1, b"", (refusal + "\n").encode())
    else:
        assert (status, actual_out, actual_err) == (1, b"", b"pinned FuseFSS qualification refused\n")
    assert after_collect.is_set() == (case not in {"nonzero", "overflow"})
    assert veto_sampled.is_set() == (case == "final_veto")
    scope, = scopes
    owner = scope._scopefull.launches
    assert owner.records["adopt"].action_ack and owner.records["wait"].action_ack
    assert owner.process.stdout.closed and owner.physical_complete() and not psutil.pid_exists(owner.process.pid)
    assert scope.monitor_joined and domain["_CONTROLLED_ENTRY"] is None and not list(scratch.iterdir())


@pytest.mark.parametrize("case", [
    "tape_budget", "disk_budget", "malformed", "incomplete", "wrong_binding",
    "stale_entry", "stale_retirement", "cleanup_veto", "resource_veto",
    "resource_evidence", "unexpected_price", "unrelated_tape_error",
    "source_substitution", "plan_substitution", "input_digest_substitution", "pinned_disk_budget",
    "comparison_gate", "source_only_success",
])
def test_scalar_comparison_failure_cli(case, scalar_receipt, tmp_path, monkeypatch, capsys):
    import run_pinned_quote as pinned
    import run_publisher_header
    import supervised_quote as join
    from pllm.runtime.fss_tape import MaterialTape, MaterialTapeError

    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    executable = tmp_path / "identity-only"
    executable.write_bytes(b"generated executable identity")
    stale = scratch / "old-receipt"
    if case == "stale_entry":
        stale.write_text("stale private output")

    def supervise(_join, _environment, _wheel, _digest, operands):
        assert pinned._scratch(operands[1]) == scratch
        if case == "stale_retirement":
            stale.write_text("stale private output")
        if case in {"cleanup_veto", "resource_veto"}:
            raise RuntimeError("private cleanup or resource failure")
        return pinned._stage_scalar(scalar_receipt, scratch)

    if case in {"tape_budget", "malformed", "incomplete", "wrong_binding", "stale_entry",
                "stale_retirement", "cleanup_veto", "resource_veto", "resource_evidence"}:
        # Reach the real tape file-bound refusal after all native checks pass:
        # 4096 records at 8 MiB each already exhaust the 32 GiB payload budget.
        scalar_receipt.update(records_per_holder=4096, largest_packet_bytes=8 << 20,
                              cumulative_packet_bytes_per_holder=32 << 30,
                              guard_disk_bytes_per_holder=33 * 8192)
    if case == "malformed":
        scalar_receipt["frame_bytes"] = 1 << 53
    if case == "incomplete":
        scalar_receipt["timing"]["scan_ns"] = None
    if case == "wrong_binding":
        scalar_receipt["ingestion_peak_bytes"] += 1
    if case == "comparison_gate":
        scalar_receipt["records_per_holder"] = 0
    if case == "resource_evidence":
        scalar_receipt["maximum_swapout_growth_bytes"] = 1
    if case == "unexpected_price":
        monkeypatch.setattr(MaterialTape, "price", Mock(side_effect=RuntimeError("private error")))
    if case == "unrelated_tape_error":
        monkeypatch.setattr(MaterialTape, "price",
                            Mock(side_effect=MaterialTapeError("material tape file bound exceeds limit")))
    scalar_receipt["source"] = list(bytes.fromhex(
        "229f5b1f2951a1717f60b7693f0911344f40b6f5f6f590f0b78da6210d0c6671"))
    scalar_receipt["input_digest"] = list(bytes.fromhex(
        "0b8e9708f8bc3c44ccaa8b1aa46d4731efdc190ba5d3f50e4b67cca63435e3d8"))
    if case.endswith("_substitution"):
        scalar_receipt[case.removesuffix("_substitution")] = [17] * 32

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    wheel_imports = Mock(find_spec=Mock(return_value=None))
    monkeypatch.setattr(run_publisher_header, "ExactWheelImports", lambda *_, **__: wheel_imports)
    monkeypatch.setattr(pinned, "_verified_artifact", lambda *_: None)
    supervisor = Mock(side_effect=supervise)
    monkeypatch.setattr(pinned, "_run_scalar", supervisor)
    success = case in {"plan_substitution", "source_only_success"}
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        free=(16 << 30) if success else 14_068_226_048))

    status = pinned._cli(["--scalar", str(tmp_path), str(executable), pinned.SCALAR_WHEEL,
                          "unused-attestation", str(scratch), str(executable), "unused-executable-digest"])
    out, err = capsys.readouterr()
    supervisor.assert_called_once()
    assert list(scratch.iterdir()) == ([stale] if case.startswith("stale_") else [])
    if success:
        assert status == 0 and not err
        report = json.loads(out)
        assert report["scope"] == "source-only"
        assert report["execution_admitted"] is report["qualification_eligible"] is False
        assert not (report.keys() & set(join.DIGESTS))
        return
    assert status == 1 and not out
    if case == "comparison_gate":
        assert err == _parent_terminal("comparison", "rejected") + "\n"
        return
    if case in {"unexpected_price", "unrelated_tape_error"}:
        MaterialTape.price.assert_called_once()
    if case not in {"tape_budget", "disk_budget", "pinned_disk_budget"}:
        assert err == "pinned FuseFSS qualification refused\n"
        return

    diagnostic = json.loads(err)
    expected = dict(schema="pllm.fss.scalar-comparison-refusal.v1", stage="post_scan",
                    reason="material_tape_budget" if case == "tape_budget" else "request_disk_budget",
                    retired=True, execution_admitted=False, qualification_eligible=False,
                    commitment_binding="independently_pinned_source_only")
    expected.update({key: scalar_receipt[key] for key in join.COUNTS})
    if case in {"disk_budget", "pinned_disk_budget"}:
        expected.update(source_three_owners_bytes=11_920_742_400, tape_per_holder_bytes=1880,
                        request_disk_with_reserve_bytes=14_068_234_032, observed_free_disk_bytes=14_068_226_048)
    assert diagnostic == expected


def test_pinned_metadata_retires_quote_before_releasing_reader(contract, tmp_path, monkeypatch):
    import supervised_quote as join
    from metadata_quote import MetadataContract, canonical
    from run_pinned_quote import METADATA_PEAK_ESTIMATE, TOTALS
    from test_benchmark_resource_policy import observation

    generated, _, pins, config = contract
    manifest = canonical(generated)
    metadata = MetadataContract.bind(
        manifest, manifest_pin=hashlib.sha256(manifest).hexdigest(), pins=pins,
        expected_native_totals=TOTALS, native_metadata_peak=METADATA_PEAK_ESTIMATE,
    )
    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        available=8 << 30, total=16 << 30, reserve=1 << 30, pressure="normal"))
    monkeypatch.setattr(ledger, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        total=32 << 30, free=16 << 30))
    owners = dict(ledger._capacity._owners), dict(ledger._disk_capacity._owners)
    selection = SimpleNamespace(
        snapshot_pins=dict(metadata.pins), config=config, shard_name="stub.safetensors",
        blob=SimpleNamespace(path="/unopened", basename="unopened",
                             size=metadata.shard_bytes, identity=(), sha256=bytes(32)),
        recheck=Mock(),
    )
    children = []
    launch = join.ExecutionResourceScope.launch
    write = join._write_input

    def track_launch(scope, *args, **kwargs):
        child = launch(scope, *args, **kwargs)
        children.append(child)
        return child

    def publish(path, *parts):
        if path.name == "reader.json":
            assert children[0].returncode == 0
            assert selection.recheck.call_count == 2
            assert metadata.price.memory_bytes in ledger._capacity._owners.values()
        return write(path, *parts)

    monkeypatch.setattr(join.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(join, "_write_input", publish)
    quote = """
import os, sys, time
from pathlib import Path
ack, memory, disk, _, _, packet, _ = sys.argv[1:]
assert int(memory) == 386_924_544 and int(disk) == (2 << 30) + (1 << 20)
assert os.environ["PLLM_FSS_QUOTE_METADATA_ONLY"] == "pinned"
packet = Path(packet)
while not packet.exists():
    time.sleep(.01)
assert not packet.with_name("reader.json").exists()
pending = packet.with_name("ack.pending")
pending.write_text(ack)
pending.rename(packet.with_name("quote.ack"))
sys.stdout.write(ack)
"""
    reader = """
import json, sys, time
from pathlib import Path
control, output, deadline, mode = sys.argv[1:]
assert mode == "--pinned-metadata"
control = Path(control)
while not control.exists() and time.monotonic() < float(deadline):
    time.sleep(.01)
selected, _, inventory = json.loads(control.read_bytes())
assert selected[0] == "/unopened" and len(inventory) == 290
assert not Path(output).exists()
"""
    report = join._supervise_metadata(
        lambda _: selection, metadata, lock_grant=join.LOCK_PRICE, metadata_grant=metadata.price,
        reader=(sys.executable, "-c", reader),
        quote=(sys.executable, "-c", quote, metadata.acknowledgement.decode()),
        directory=tmp_path, timeout=10, pinned=True, snapshot=observation, cancelled=lambda: False,
    )
    assert report["execution_admitted"] is False
    assert report["sampled_peak_aggregate_rss_bytes"] > 0
    assert report["maximum_swap_used_growth_bytes"] == report["maximum_swapout_growth_bytes"] == 0
    assert report["memory_bytes"] == 386_924_544
    assert set(report).isdisjoint({"profile", "source", "plan", "records_per_holder"})
    assert selection.recheck.call_count == 3
    assert [child.returncode for child in children] == [0, 0]
    assert not list(tmp_path.iterdir())
    assert dict(ledger._capacity._owners) == owners[0]
    assert dict(ledger._disk_capacity._owners) == owners[1]
    assert domain["_CONTROLLED_ENTRY"] is None


def _parent_terminal(stage, reason):
    return json.dumps(dict(schema="pllm.fss.scalar-parent-refusal.v1", stage=stage, reason=reason,
                           retired=True, execution_admitted=False, qualification_eligible=False),
                      sort_keys=True)


@pytest.mark.parametrize(("fault", "gate"), [
    ("native_not_ready", ("supervisor", "native_not_ready")),
    ("reader_nonzero", ("reader", "child_nonzero")),
    ("missing_digest", ("reader", "handoff_invalid")),
    ("short_digest", ("reader", "handoff_invalid")),
    ("terminal", ("terminal", "rejected")),
    ("cleanup", None), ("resource", None), ("binding", None), ("digest_custody", None),
    ("unknown_parser", None), ("wrong_profile", None), ("wrong_layout", None),
    ("exited_with_ready", None),
])
def test_scalar_parent_refusal_cli(contract, scalar_receipt, tmp_path, monkeypatch, capsys, fault, gate):
    import supervised_quote as join
    import run_pinned_quote as pinned
    import run_publisher_header
    from pllm.runtime import host_swap
    from test_benchmark_resource_policy import observation

    manifest, native, pins, config = contract
    plan = _bind(manifest, native, pins)
    monkeypatch.setattr(fss_benchmark_audit, "SNAPSHOT_PINS", pins)
    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        available=8 << 30, total=16 << 30, reserve=1 << 30, pressure="normal"))
    monkeypatch.setattr(ledger, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        total=32 << 30, free=16 << 30))
    owners = dict(ledger._capacity._owners), dict(ledger._disk_capacity._owners)
    selection = SimpleNamespace(snapshot_pins=pins.copy(), config=config, shard_name="test.safetensors",
                                blob=SimpleNamespace(path="/unopened", basename="unopened",
                                                     size=plan.shard_bytes, identity=(),
                                                     sha256=bytes(32)), recheck=Mock())

    def select(_model, *, cancelled):
        scope = domain["_CONTROLLED_ENTRY"].scope
        assert scope.thread.is_alive() and len(scope.members) >= 2
        assert plan.memory_bytes in ledger._capacity._owners.values()
        assert dict(ledger._disk_capacity._owners) != owners[1]
        assert not cancelled()
        return selection

    monkeypatch.setattr(join, "_select_pinned_lock", select)
    children = []
    scopes = []
    published = []
    late_ready = []
    launch = join.ExecutionResourceScope.launch
    write_input = join._write_input

    def track_launch(scope, *args, **kwargs):
        child = launch(scope, *args, **kwargs)
        if not children and fault == "exited_with_ready":
            poll = child.poll
            ready = kwargs["cwd"] / "quote.ready"

            def observe_exit():
                status = poll()
                if status is not None and not late_ready:
                    # Force the marker to appear between the exit observation
                    # and the parent's next readiness check.
                    assert not ready.exists()
                    ready.touch()
                    late_ready.append(status)
                return status

            monkeypatch.setattr(child, "poll", observe_exit)
        children.append(child)
        scopes.append(scope)
        return child

    def track_input(path, *parts):
        published.append(path.name)
        return write_input(path, *parts)

    monkeypatch.setattr(join.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(join, "_write_input", track_input)
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    watching = tmp_path / "watching"
    copied = tmp_path / "copied"
    private = f"{tmp_path}/private-{hashlib.sha256(config).hexdigest()}"
    retired_rechecks = []

    def recheck():
        if not list(scratch.iterdir()):
            retired_rechecks.append(True)
            if fault == "binding":
                raise ValueError(private)

    selection.recheck.side_effect = recheck
    if fault == "unknown_parser":
        monkeypatch.setattr(join, "_scalar_terminal", Mock(side_effect=ValueError(private)))
    if fault == "cleanup":
        drain = ledger._CleanupSlot.drain

        def refuse_drain(slot):
            drain(slot)
            raise RuntimeError(private)

        monkeypatch.setattr(ledger._CleanupSlot, "drain", refuse_drain)

    def snapshot():
        scope = domain["_CONTROLLED_ENTRY"].scope
        if scope.final_request:
            assert not list(scratch.iterdir())
            assert all(child.returncode is not None for child in children)
            assert dict(ledger._capacity._owners) == owners[0]
            assert dict(ledger._disk_capacity._owners) == owners[1]
            if fault == "resource":
                return observation(pressure="critical")
        return observation()

    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    receipt = {key: value for key, value in scalar_receipt.items() if key not in pinned.RESOURCE_FIELDS}
    if fault == "wrong_profile":
        receipt["profile"] = private
    if fault == "wrong_layout":
        receipt["layout"] = [*receipt["layout"][:-1], receipt["layout"][-1] + 1]
    quote_output = json.dumps(receipt) if fault in {"wrong_profile", "wrong_layout"} else private
    reader = """
import sys, time
from pathlib import Path
fault, private, watching, copied, reader_input, output, deadline, mode = sys.argv[1:]
assert Path(reader_input).name == "reader.json" and mode == "--pinned-stream"
Path(watching).touch()
while not Path(reader_input).exists():
    time.sleep(.01)
Path(copied).touch()
print(private, file=sys.stderr)
print(private)
if fault in {"reader_nonzero", "cleanup", "resource", "binding"}:
    sys.exit(47)
digest = Path(output).with_suffix(".digest")
if fault == "digest_custody":
    digest.symlink_to(private)
elif fault != "missing_digest":
    digest.write_bytes(b"x" * (20 if fault == "short_digest" else 32))
"""
    quote = """
import os, sys, time
from pathlib import Path
fault, output, pin, watching, memory, disk, device, config, packet, deadline = sys.argv[1:]
packet = Path(packet)
while not packet.exists() or not Path(watching).exists():
    time.sleep(.01)
assert not packet.with_name("reader.json").exists()
assert os.environ["PLLM_FSS_QUOTE_PHYSICAL_MANIFEST"] == pin
assert os.environ["PLLM_FSS_QUOTE_METADATA_TOTALS"]
if fault in {"native_not_ready", "exited_with_ready"}:
    print(output)
    sys.exit(48)
packet.with_name("quote.ready").touch()
while not packet.with_name("quote.digest").exists():
    time.sleep(.01)
print(output)
"""
    def commands(*_):
        return (
            (sys.executable, "-IBS", "-c", reader, fault, private, str(watching), str(copied)),
            (sys.executable, "-IBS", "-c", quote, fault, quote_output, plan.manifest_digest, str(watching)),
        )

    monkeypatch.setattr(pinned, "_scalar_commands", commands)
    monkeypatch.setattr(pinned, "_verified_artifact", lambda *_: None)
    monkeypatch.setattr(pinned, "SCALAR_SECONDS", 10)
    monkeypatch.setattr(pinned, "SCALAR_DISK", plan.disk_bytes + join.RESERVE_BYTES)
    monkeypatch.setattr(pinned, "_read_attestation", lambda *_: None)
    monkeypatch.setattr(pinned, "_bind", lambda *_: (None, plan))
    monkeypatch.setattr(run_publisher_header, "ExactWheelImports",
                        lambda *_, **__: SimpleNamespace(find_spec=lambda *_: None))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    executable = tmp_path / "identity"
    executable.write_bytes(b"generated executable identity")
    status = pinned._cli(["--scalar", str(tmp_path), str(executable), pinned.SCALAR_WHEEL,
                          "unused-attestation", str(scratch), str(executable), "unused-executable-digest"])
    expected = _parent_terminal(*gate) if gate else "pinned FuseFSS qualification refused"
    assert status == 1
    assert capsys.readouterr() == ("", expected + "\n")
    quote_child, reader_child = children
    assert all(child.returncode is not None for child in (quote_child, reader_child))
    assert quote_child.stdout.closed
    assert not scopes[0].thread.is_alive()
    assert not scopes[0]._scopefull.records["result"].started
    if gate:
        assert scopes[0].final_ack >= scopes[0].final_request > 0
    if gate or fault in {"resource", "binding"}:
        assert retired_rechecks == [True]
    assert watching.is_file()
    pre_reader = fault in {"native_not_ready", "exited_with_ready"}
    assert copied.exists() != pre_reader
    if pre_reader:
        assert quote_child.returncode == 48
    assert late_ready == ([48] if fault == "exited_with_ready" else [])
    expected_inputs = ["quote.packet"]
    if not pre_reader:
        expected_inputs.append("reader.json")
    if fault in {"terminal", "unknown_parser", "wrong_profile", "wrong_layout"}:
        expected_inputs.append("quote.digest")
    assert published == expected_inputs
    assert not list(scratch.iterdir())
    assert dict(ledger._capacity._owners) == owners[0]
    assert dict(ledger._disk_capacity._owners) == owners[1]
    assert domain["_CONTROLLED_ENTRY"] is None
