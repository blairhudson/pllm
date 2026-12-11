import hashlib
import json
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pllm.deployment import resources as ledger
from pllm.runtime import benchmark_memory, fss_benchmark_audit
from test_benchmark_resource_policy import _install_registry_domain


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
    with pytest.raises(ValueError, match="original budget"):
        _compare(scalar_receipt | {"guard_disk_bytes_per_holder": 33 * 32}, tmp_path)


@pytest.mark.parametrize("case", [
    "tape_budget", "disk_budget", "malformed", "incomplete", "wrong_binding",
    "stale_entry", "stale_retirement", "cleanup_veto", "resource_veto",
    "resource_evidence", "unexpected_price", "unrelated_tape_error",
    "source_substitution", "plan_substitution", "input_digest_substitution", "pinned_disk_budget",
])
def test_scalar_comparison_failure_cli(case, scalar_receipt, tmp_path, monkeypatch, capsys):
    import run_pinned_quote as pinned
    import run_publisher_header
    import supervised_quote as join
    from pllm.configuration import Model
    from pllm.runtime.fss_tape import MaterialTape, MaterialTapeError

    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    executable = tmp_path / "identity-only"
    executable.write_bytes(b"generated executable identity")
    stale = scratch / "old-receipt"
    if case == "stale_entry":
        stale.write_text("stale private output")

    def supervise(*args, **kwargs):
        if case == "stale_retirement":
            stale.write_text("stale private output")
        if case in {"cleanup_veto", "resource_veto"}:
            raise RuntimeError("private cleanup or resource failure")
        return scalar_receipt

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
    if case == "resource_evidence":
        scalar_receipt["maximum_swapout_growth_bytes"] = 1
    if case == "unexpected_price":
        monkeypatch.setattr(MaterialTape, "price", Mock(side_effect=RuntimeError("private error")))
    if case == "unrelated_tape_error":
        monkeypatch.setattr(MaterialTape, "price",
                            Mock(side_effect=MaterialTapeError("material tape file bound exceeds limit")))
    if case.endswith("_substitution") or case == "pinned_disk_budget":
        # Independent generated expectations, not copied from the result under test.
        monkeypatch.setattr(pinned, "SCALAR_COMMITMENTS",
                            {"source": b"\x01" * 32, "plan": b"\x02" * 32, "input_digest": b"\x03" * 32})
        if case.endswith("_substitution"):
            scalar_receipt[case.removesuffix("_substitution")] = [17] * 32

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    wheel_imports = Mock(find_spec=Mock(return_value=None))
    monkeypatch.setattr(run_publisher_header, "ExactWheelImports", lambda *_: wheel_imports)
    monkeypatch.setattr(pinned, "_read_attestation", lambda *_: None)
    monkeypatch.setattr(pinned, "_bind", lambda *_: (None, object()))
    monkeypatch.setattr(Model, "hf", lambda *a, **kw: object())
    supervisor = Mock(side_effect=supervise)
    monkeypatch.setattr(join, "_supervise_pinned", supervisor)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=14_068_226_048))

    with pytest.raises(SystemExit) as stopped:
        pinned._cli(["--scalar", str(tmp_path), str(executable), "unused-wheel-digest",
                     "unused-attestation", str(scratch), str(executable),
                     hashlib.sha256(executable.read_bytes()).hexdigest()])
    assert capsys.readouterr() == ("", "")
    assert supervisor.call_count == (0 if case == "stale_entry" else 1)
    assert list(scratch.iterdir()) == ([stale] if case.startswith("stale_") else [])
    if case in {"unexpected_price", "unrelated_tape_error"}:
        MaterialTape.price.assert_called_once()
    if case not in {"tape_budget", "disk_budget", "pinned_disk_budget"}:
        assert stopped.value.code == "pinned FuseFSS qualification refused"
        return

    diagnostic = json.loads(stopped.value.code)
    expected = dict(schema="pllm.fss.scalar-comparison-refusal.v1", stage="post_scan",
                    reason="material_tape_budget" if case == "tape_budget" else "request_disk_budget",
                    retired=True, execution_admitted=False, qualification_eligible=False,
                    commitment_binding=("independently_pinned" if case == "pinned_disk_budget"
                                        else "authenticated_input_lineage_only"))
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


def test_funded_exact_lock_withholds_reader_input_on_native_refusal(contract, tmp_path, monkeypatch):
    import supervised_quote as join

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
    published = []
    launch = join.ExecutionResourceScope.launch
    write_input = join._write_input

    def track_launch(scope, *args, **kwargs):
        child = launch(scope, *args, **kwargs)
        children.append(child)
        return child

    def track_input(path, *parts):
        published.append(path.name)
        return write_input(path, *parts)

    monkeypatch.setattr(join.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(join, "_write_input", track_input)
    watching = tmp_path / "watching"
    sentinel = tmp_path / "copied"
    reader = """
import sys, time
from pathlib import Path
watching, copied, reader_input, output, deadline, mode = sys.argv[1:]
assert Path(reader_input).name == "reader.json" and mode == "--pinned-stream"
Path(watching).touch()
while not Path(reader_input).exists():
    time.sleep(.01)
Path(copied).touch()
"""
    quote = """
import os, sys, time
from pathlib import Path
pin, watching, memory, disk, device, config, packet, deadline = sys.argv[1:]
packet = Path(packet)
while not packet.exists() or not Path(watching).exists():
    time.sleep(.01)
assert not packet.with_name("reader.json").exists()
assert os.environ["PLLM_FSS_QUOTE_PHYSICAL_MANIFEST"] == pin
assert os.environ["PLLM_FSS_QUOTE_METADATA_TOTALS"]
sys.exit(48)
"""
    with pytest.raises(RuntimeError, match="native qualification preflight refused"):
        join._supervise_pinned(
            object(), plan, directory=tmp_path, timeout=10,
            reader=(sys.executable, "-c", reader, os.fspath(watching), os.fspath(sentinel)),
            quote=(sys.executable, "-c", quote, plan.manifest_digest, os.fspath(watching)),
        )
    quote_child, reader_child = children
    assert quote_child.returncode == 48
    assert reader_child.returncode is not None
    assert watching.is_file()
    assert not sentinel.exists()
    assert published == ["quote.packet"]
    selection.recheck.assert_called_once_with()
    assert list(tmp_path.iterdir()) == [watching]
    assert dict(ledger._capacity._owners) == owners[0]
    assert dict(ledger._disk_capacity._owners) == owners[1]
    assert domain["_CONTROLLED_ENTRY"] is None
