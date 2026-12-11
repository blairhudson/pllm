"""Independent pre-import inventory pin controls; no trained source execution."""

import hashlib
import json
import struct
from pathlib import Path

import pytest

from pllm import ConfigurationError, Experiment, Model, Pipeline
from pllm.kernels import Cpu
from pllm.protocols import PumaThreePartyDecoder
from pllm.roles import ThreePartyReplicatedRoles
from pllm.state import ReplicatedPrivatePrefix


PIN = "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd"
LOCK_PIN = "383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29"
REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def _digest(files):
    # Independent expression of the established canonical checkpoint contract.
    encoded = json.dumps({"files": files}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(b"pllm.checkpoint.v1\0" + encoded).hexdigest()


def _pipeline(model):
    return Pipeline(model=model, components={
        "linear": PumaThreePartyDecoder(), "kernels": Cpu(),
        "topology": ThreePartyReplicatedRoles(), "state": ReplicatedPrivatePrefix(),
    })


def test_recorded_seven_file_pin_is_independently_recomputed():
    files = json.loads((Path(__file__).parent / "fixtures/qwen25_checkpoint_files.json").read_text())
    assert len(files) == 7
    assert _digest(files) == PIN


def test_recorded_exact_revision_lock_matches_loader_contract(monkeypatch):
    from pllm import model_loader

    files = json.loads((Path(__file__).parent / "fixtures/qwen25_checkpoint_files.json").read_text())
    rows = {row["path"]: row for row in files}
    assert len(rows) == len(files) == 7 and list(rows) == sorted(rows)
    assert rows["config.json"]["sha256"] == "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
    assert rows["tokenizer.json"]["sha256"] == "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    assert rows["model.safetensors"] == {
        "path": "model.safetensors", "size": 988097824,
        "sha256": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    }
    lock = {
        "schema": "pllm.model_source_lock.v1", "kind": "huggingface", "repo_id": REPO,
        "revision": REVISION, "commit": REVISION, "files": files, "checkpoint_digest": _digest(files),
    }
    encoded = json.dumps(lock, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert hashlib.sha256(b"pllm.model_source_lock.v1\0" + encoded).hexdigest() == LOCK_PIN
    model = Model.hf(REPO, revision=REVISION, local_files_only=True)
    with monkeypatch.context() as guarded:
        _forbid_source_io(guarded)
        actual = model_loader._lock_rows(
            None, model, {}, rows, REVISION, sorted(rows), str,
            lambda _, name: (rows[name]["size"], rows[name]["sha256"]), None, None,
        )
    assert actual == (PIN, LOCK_PIN, lock)


@pytest.mark.parametrize("pin", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, 123, True, b"a" * 64])
def test_model_rejects_noncanonical_checkpoint_pin(pin):
    with pytest.raises(ConfigurationError, match="expected_checkpoint_digest"):
        Model.hf("fixture", expected_checkpoint_digest=pin)


def test_model_checkpoint_pin_roundtrip_and_legacy_omission():
    legacy = Model.hf("fixture", local_files_only=True)
    legacy_document = json.loads(_pipeline(legacy).canonical_bytes())["model"]
    legacy_bytes = json.dumps(legacy_document, sort_keys=True, separators=(",", ":")).encode()
    assert legacy_bytes == b'{"local_files_only":true,"source":"fixture"}'
    assert "expected_checkpoint_digest" not in Model.from_spec(legacy.to_spec()).to_spec()
    pinned = legacy.with_params(expected_checkpoint_digest=PIN)
    restored = Model.from_spec(json.loads(_pipeline(pinned).canonical_bytes())["model"])
    assert restored == pinned
    assert restored.expected_checkpoint_digest == PIN
    assert restored.local_files_only is True
    assert restored.get_params()["expected_checkpoint_digest"] == PIN
    assert Model(**restored.get_params(deep=False)) == restored
    assert restored.with_params(source="other").expected_checkpoint_digest == PIN
    assert restored.with_params(expected_checkpoint_digest=None) == legacy
    with pytest.raises(ConfigurationError, match="omitted rather than null"):
        Model.from_spec({"source": "fixture", "expected_checkpoint_digest": None})
    with pytest.raises(ConfigurationError, match="replicated PUMA source admission"):
        Pipeline(model=pinned, components={"kernels": Cpu()})
    assert _pipeline(pinned).model is pinned


@pytest.mark.parametrize("kind", ["tiny", "vllm", "ollama", "gguf", "mlx"])
def test_model_rejects_pin_for_unenforced_source_kinds(kind):
    with pytest.raises(ConfigurationError, match="expected_checkpoint_digest"):
        Model("fixture", kind=kind, expected_checkpoint_digest=PIN)


@pytest.mark.parametrize("locator_key", ["source", "repo_id", "path"])
def test_runtime_model_parser_preserves_flat_and_nested_checkpoint_pin(locator_key):
    from pllm import model_loader

    fields = {locator_key: "fixture", "expected_checkpoint_digest": PIN, "local_files_only": True}
    flat = model_loader.model_from_runtime_spec(fields)
    nested = model_loader.model_from_runtime_spec({"model": flat.to_spec()})
    assert flat == nested
    assert flat.expected_checkpoint_digest == PIN
    legacy = model_loader.model_from_runtime_spec({locator_key: "fixture", "local_files_only": True})
    assert model_loader._canonical(legacy.to_spec()) == b'{"local_files_only":true,"source":"fixture"}'


@pytest.mark.parametrize("pin", [PIN, None])
def test_runtime_model_parser_rejects_nested_flat_checkpoint_pin_conflict(pin):
    from pllm import model_loader

    with pytest.raises(ConfigurationError, match="mixes nested and flat fields.*expected_checkpoint_digest"):
        model_loader.model_from_runtime_spec({
            "model": {"source": "fixture", "expected_checkpoint_digest": PIN},
            "expected_checkpoint_digest": pin,
        })


@pytest.mark.parametrize("pin", [None, "A" * 64, 42])
def test_runtime_model_parser_validates_flat_checkpoint_pin(pin):
    from pllm import model_loader

    with pytest.raises(ConfigurationError, match="expected_checkpoint_digest"):
        model_loader.model_from_runtime_spec({"source": "fixture", "expected_checkpoint_digest": pin})


def _forbid_source_io(monkeypatch):
    from pllm import model_loader

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported checkpoint pin must reject before path, Hub, or config I/O")

    for name in ("expanduser", "exists", "is_dir", "is_file", "resolve", "open", "stat"):
        monkeypatch.setattr(Path, name, forbidden)
    for name in ("resolve_huggingface_source", "load_hf_directory", "load_mlx_directory", "load_gguf", "load_ollama_model"):
        monkeypatch.setattr(model_loader, name, forbidden)
    return forbidden


@pytest.mark.parametrize("entry,config_only", [
    ("_resolve_model", False), ("_resolve_model", True),
    ("resolve_model", False), ("resolve_model", True), ("load_model", False),
])
@pytest.mark.parametrize("source", ["fixture/repository", "/nonexistent/pinned-snapshot"])
@pytest.mark.parametrize("as_spec", [False, True])
def test_generic_model_loader_rejects_checkpoint_pin_before_io(monkeypatch, entry, config_only, source, as_spec):
    from pllm import model_loader

    model = Model.hf(source, expected_checkpoint_digest=PIN)
    value = model.to_spec() if as_spec else model
    kwargs = {"allow_config_only": config_only} if entry != "load_model" else {}
    with monkeypatch.context() as guarded:
        _forbid_source_io(guarded)
        with pytest.raises(ConfigurationError, match="expected_checkpoint_digest requires replicated PUMA source admission"):
            getattr(model_loader, entry)(value, **kwargs)


def test_owned_source_projection_rejects_checkpoint_pin_before_io(monkeypatch):
    from types import SimpleNamespace
    from pllm import model_loader

    model = Model.hf("/nonexistent/pinned-snapshot", expected_checkpoint_digest=PIN)
    policy = SimpleNamespace(metadata_bytes=1 << 20)
    with monkeypatch.context() as guarded:
        _forbid_source_io(guarded)
        with pytest.raises(ConfigurationError, match="expected_checkpoint_digest requires replicated PUMA source admission"):
            model_loader._source_declared_fields(model, policy)
        legacy = model.with_params(expected_checkpoint_digest=None)
        declared = model_loader._source_declared_fields(legacy, policy)
    assert model_loader._canonical(declared) == (
        b'{"endpoint":null,"kind":"huggingface","local_files_only":false,'
        b'"model_id":null,"revision":null,"source":"/nonexistent/pinned-snapshot"}'
    )


@pytest.mark.rust
@pytest.mark.parametrize("as_spec", [False, True])
def test_bare_gkm_probe_rejects_checkpoint_pin_before_io(monkeypatch, as_spec):
    from pllm.runtime import delegated_source

    model = Model.hf("fixture/repository", expected_checkpoint_digest=PIN)
    value = model.to_spec() if as_spec else model
    with monkeypatch.context() as guarded:
        forbidden = _forbid_source_io(guarded)
        guarded.setattr(delegated_source, "decoder_contract", forbidden)
        guarded.setattr(delegated_source, "_read_bounded", forbidden)
        with pytest.raises(ConfigurationError, match="expected_checkpoint_digest requires replicated PUMA source admission"):
            delegated_source.admit_source(value, input_rows=2, decode_steps=1)


@pytest.mark.rust
@pytest.mark.parametrize("weights,storage", [
    ("private", "expanded"), ("public", "expanded"), ("public", "compact"),
])
def test_live_checkpoint_pin_precedes_native_acquisition_and_survives_peer_declaration(tmp_path, monkeypatch, weights, storage):
    from pllm import _native
    from pllm.runtime.replicated_source import admit_source
    from test_replicated_sdk import experiment_fixture

    experiment = experiment_fixture(tmp_path, active=True, weights=weights).with_params(
        pipeline__components__linear__range_policy="checked" if weights == "public" else "static",
        pipeline__components__linear__storage=storage,
    )
    root = Path(experiment.pipeline.model.source)
    files = [{"path": path.name, "size": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
             for path in sorted(root.iterdir()) if path.is_file()]
    independent_pin = _digest(files)
    pinned = experiment.with_params(pipeline__model__expected_checkpoint_digest=independent_pin)
    resolved = _native.resolve_experiment(pinned.canonical_bytes())
    assert resolved.canonical_composition == pinned.pipeline.canonical_bytes()
    assert resolved.configuration_digest == pinned.configuration_digest()

    def forbidden(*args, **kwargs):
        pytest.fail("source admission must precede native publisher/worker acquisition")

    monkeypatch.setattr(_native, "ReplicatedPublisher", forbidden)
    monkeypatch.setattr(_native, "ReplicatedWorker", forbidden)
    assert admit_source(pinned).checkpoint_digest == independent_pin
    # LocalServers sends canonical JSON; replicated_worker reconstructs exactly
    # this declaration before calling shared admission. No worker substitute.
    declarations = [Experiment.from_spec(json.loads(pinned.canonical_bytes())) for _ in range(3)]
    for peer in declarations:
        assert peer.canonical_bytes() == pinned.canonical_bytes()
        assert peer.pipeline.model.expected_checkpoint_digest == independent_pin
        assert admit_source(peer).checkpoint_digest == independent_pin

    path = root / "model.safetensors"
    data = bytearray(path.read_bytes())
    header_size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + header_size])
    begin = 8 + header_size + header["model.embed_tokens.weight"]["data_offsets"][0]
    old_word = bytes(data[begin:begin + 4])
    data[begin:begin + 4] = struct.pack("<f", 1 / 8)
    assert bytes(data[begin:begin + 4]) != old_word
    old_size = path.stat().st_size
    path.write_bytes(data)
    assert path.stat().st_size == old_size
    # Valid finite float32 mutation preserves all metadata/length admission.
    for _ in range(3):
        unpinned_peer = Experiment.from_spec(json.loads(experiment.canonical_bytes()))
        assert admit_source(unpinned_peer).checkpoint_digest != independent_pin
    for peer in declarations:
        with pytest.raises(ValueError, match="checkpoint differs from expected_checkpoint_digest"):
            admit_source(peer)


@pytest.mark.rust
@pytest.mark.parametrize("pin", [None, "A" * 64, "a" * 63, 42])
def test_native_parser_rejects_noncanonical_pin(tmp_path, pin):
    from pllm import _native
    from test_replicated_sdk import experiment_fixture

    spec = experiment_fixture(tmp_path).to_spec()
    spec["pipeline"]["model"]["expected_checkpoint_digest"] = pin
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(ValueError):
        _native.resolve_experiment(encoded)


@pytest.mark.rust
def test_native_parser_rejects_pinned_nonreplicated_composition(tmp_path):
    from pllm import _native
    from test_replicated_sdk import experiment_fixture

    spec = experiment_fixture(tmp_path).to_spec()
    spec["pipeline"]["model"]["expected_checkpoint_digest"] = PIN
    spec["pipeline"]["components"] = {"kernels": Cpu().to_spec()}
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(ValueError, match="replicated PUMA source admission"):
        _native.resolve_experiment(encoded)


@pytest.mark.rust
@pytest.mark.parametrize("role", ["worker_a", "worker_b", "worker_c"])
@pytest.mark.parametrize("weights,storage", [
    ("private", "expanded"), ("public", "expanded"), ("public", "compact"),
])
def test_actual_replicated_worker_factory_rejects_wrong_checkpoint_pin_before_native_acquisition(
    tmp_path, monkeypatch, role, weights, storage,
):
    from pllm import _native
    from pllm.runtime import replicated_worker
    from pllm.runtime.replicated_protocol import ROLES
    from test_replicated_sdk import experiment_fixture

    experiment = experiment_fixture(tmp_path, active=True, weights=weights).with_params(
        pipeline__components__linear__range_policy="checked" if weights == "public" else "static",
        pipeline__components__linear__storage=storage,
    )
    root = Path(experiment.pipeline.model.source)
    inventory = [{"path": path.name, "size": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in sorted(root.iterdir()) if path.is_file()]
    actual = _digest(inventory)
    wrong = ("0" if actual[0] != "0" else "1") + actual[1:]
    declaration = experiment.with_params(pipeline__model__expected_checkpoint_digest=wrong)
    restored = Experiment.from_spec(json.loads(declaration.canonical_bytes()))
    assert restored.canonical_bytes() == declaration.canonical_bytes()
    assert restored.pipeline.model.expected_checkpoint_digest == wrong
    acquisitions = []

    def forbidden(*args, **kwargs):
        acquisitions.append((args, kwargs))
        pytest.fail("wrong pin reached native acquisition or worker reservation")

    monkeypatch.setattr(_native, "ReplicatedPublisher", forbidden)
    monkeypatch.setattr(_native, "ReplicatedWorker", forbidden)
    monkeypatch.setattr(replicated_worker, "reserve_incremental_memory", forbidden)
    peers = {peer: (f"http://127.0.0.1:{9100 + index}",
                    f"outgoing-{role}-{peer}-secret", f"incoming-{peer}-{role}-secret")
             for index, peer in enumerate(ROLES) if peer != role}
    with pytest.raises(ValueError, match="checkpoint differs from expected_checkpoint_digest"):
        # Real factory, real source admission, real source hashing; no source or
        # worker stand-in and no app/network activation after the refusal.
        replicated_worker.create_replicated_worker_app(restored, role, "client-pin-test-secret", peers)
    assert acquisitions == []


@pytest.mark.rust
def test_local_topology_rejects_wrong_compact_checkpoint_pin_before_pricing_or_launch(tmp_path, monkeypatch):
    from pllm.runtime import benchmark_memory, servers
    from pllm.runtime.replicated_source import admit_source
    from test_replicated_compact_process_sdk import _synthetic_compact_experiment

    experiment = _synthetic_compact_experiment(tmp_path).with_params(budget__max_input_tokens=4)
    assert (experiment.budget.max_input_tokens, experiment.budget.max_new_tokens) == (4, 2)
    root = Path(experiment.pipeline.model.source)
    inventory = [{"path": path.name, "size": path.stat().st_size,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                 for path in sorted(root.iterdir()) if path.is_file()]
    actual = _digest(inventory)
    assert admit_source(experiment.with_params(
        pipeline__model__expected_checkpoint_digest=actual,
    )).checkpoint_digest == actual
    wrong = ("0" if actual[0] != "0" else "1") + actual[1:]
    declaration = experiment.with_params(pipeline__model__expected_checkpoint_digest=wrong)
    topology = servers.build_roles(declaration)
    acquisitions = []

    def forbidden(*args, **kwargs):
        acquisitions.append((args, kwargs))
        pytest.fail("wrong checkpoint pin reached source pricing, port allocation, or process launch")

    monkeypatch.setattr(benchmark_memory, "_admitted_replicated_memory", forbidden)
    monkeypatch.setattr(servers.LocalTopology, "_free_port", staticmethod(forbidden))
    monkeypatch.setattr(servers.LocalTopology, "_spawn", forbidden)
    monkeypatch.setattr(servers, "_spawn_role_process", forbidden)
    monkeypatch.setattr(servers, "provider_popen_factory", forbidden)
    with pytest.raises(ValueError, match="checkpoint differs from expected_checkpoint_digest"):
        # Real supervisor startup and source admission; only downstream
        # acquisition boundaries are trapped.
        topology.start()
    assert acquisitions == []
    assert topology._closed and not topology._started and not topology._starting
    assert topology._memory_admission is None
    assert topology._processes == {}
    assert topology._role_process_owners == {}
    assert topology._ready_role_owners == set()
    assert topology._role_urls == {}
