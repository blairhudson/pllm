from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import pllm
import pllm.models as public_models
from pllm.model_loader import (
    ModelLoadError,
    coerce_model,
    model_from_runtime_spec,
    resolve_model,
)
from pllm.runtime.hf_hub import ResolvedModelSource
from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
from pllm.sources import TinyModel


def test_root_slots_and_payload_cleanup_failures_keep_all_originals():
    from pllm.model_loader import _SourceStorageCustody
    custody = _SourceStorageCustody()
    owner = custody.owner
    primary, first, second, payload_error = (RuntimeError(name) for name in
                                            ("source", "root-a", "root-b", "payload"))
    events = []

    class FakeFD:
        INERT, OPEN, OPEN_FAILED, OPEN_ERROR, CLOSE_ACTIVE, CLOSED, UNKNOWN = range(7)

        def __init__(self, name, error):
            self.state = self.OPEN
            self.name, self.error = name, error

        def close(self):
            events.append(self.name)
            self.state = self.UNKNOWN
            raise self.error

    class Payload:
        _source_state = "open"
        _source_close_error = _source_unlink_error = None

        def close(self):
            events.append("payload")
            self._source_close_error = payload_error
            self._source_state = "close_unknown"
            raise payload_error

    class Funding:
        def release(self, size):
            raise AssertionError("unresolved charge released")

    owner._root_fd_a = FakeFD("a", first)
    owner._root_fd_b = FakeFD("b", second)
    owner._root_walk_state = "unresolved"
    owner.handles["payload"] = Payload()
    owner._funding, owner._charge = Funding(), 123
    owner.primary, owner._entry_failed = primary, True
    with pytest.raises(RuntimeError) as caught:
        owner.close()
    assert caught.value is first
    assert events == ["a", "b", "payload"]
    assert owner._root_fd_a_close_error is first
    assert owner._root_fd_b_close_error is second
    assert owner.handles["payload"]._source_close_error is payload_error
    assert owner.cleanup_failure is first and owner.primary is primary
    assert owner._charge == 123 and custody.owner is owner
    # Old raw originals are evidence, not exceptions to replay at later boundary.
    with pytest.raises(ModelLoadError, match="unresolved") as later:
        owner.close()
    assert later.value not in (first, second, payload_error)
    assert events == ["a", "b", "payload"] and owner._charge == 123
    assert owner._root_fd_a_close_error is first and owner._root_fd_b_close_error is second


def test_root_slot_cleanup_preserves_existing_failure_selection():
    from pllm.model_loader import _OwnedModelSource, _source_close_root_slots
    owner = _OwnedModelSource()
    existing, original = RuntimeError("existing"), RuntimeError("new raw original")

    class FakeFD:
        INERT, OPEN, OPEN_FAILED, OPEN_ERROR, CLOSE_ACTIVE, CLOSED, UNKNOWN = range(7)
        state = OPEN_FAILED

        def close(self):
            self.state = self.UNKNOWN
            raise original

    owner.cleanup_failure = existing
    owner._root_fd_b = FakeFD()
    with pytest.raises(RuntimeError) as caught:
        _source_close_root_slots(owner)
    assert caught.value is original
    assert owner._root_fd_b_close_error is original
    assert owner.cleanup_failure is existing


@pytest.mark.parametrize("state", [0, 3, 4, 6])
def test_root_slot_non_ack_states_never_close_or_retire(state):
    from pllm.model_loader import _OwnedModelSource, _source_close_root_slots
    owner = _OwnedModelSource()

    class FakeFD:
        INERT, OPEN, OPEN_FAILED, OPEN_ERROR, CLOSE_ACTIVE, CLOSED, UNKNOWN = range(7)

        def close(self):
            raise AssertionError("ineligible close")

    handle = FakeFD()
    handle.state = state
    owner._root_fd_a = handle
    owner._root_walk_state = "unresolved"
    with pytest.raises(ModelLoadError, match="unresolved"):
        _source_close_root_slots(owner)
    assert owner._root_fd_a is handle and owner._root_walk_state == "unresolved"


def test_public_loader_locks_checkpoint_contents_without_path_identity(tmp_path: Path) -> None:
    roots = [
        create_tiny_llama_checkpoint(tmp_path / name / "model", seed=31)
        for name in ("first", "second")
    ]
    first = pllm.load_model(pllm.Model.path(str(roots[0])), cache_dir=tmp_path / "cache")
    second = pllm.load_model(pllm.Model.path(str(roots[1])), cache_dir=tmp_path / "other-cache")

    assert isinstance(first, pllm.ModelManifest)
    assert public_models.ModelLoadError is pllm.ModelLoadError
    assert public_models.ModelManifest is pllm.ModelManifest
    assert public_models.load_model is pllm.load_model
    assert len(first.checkpoint_digest or "") == 64
    assert len(first.source_lock_digest or "") == 64
    assert first.checkpoint_digest == second.checkpoint_digest
    assert first.source_lock_digest == second.source_lock_digest
    assert first.metadata["model_spec"] == {
        "source": str(roots[0]),
        "local_files_only": True,
    }
    lock = first.metadata["source_lock"]
    schema = json.loads(
        Path("schemas/model-source-lock.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator(schema).validate(lock)
    serialized = json.dumps(lock, sort_keys=True)
    assert str(tmp_path) not in serialized
    assert lock["checkpoint_digest"] == first.checkpoint_digest
    weight = next(row for row in lock["files"] if row["path"] == "model.safetensors")
    assert weight["sha256"] == hashlib.sha256((roots[0] / "model.safetensors").read_bytes()).hexdigest()

    path = roots[1] / "model.safetensors"
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    changed = pllm.load_model(pllm.Model.path(str(roots[1])))
    assert changed.checkpoint_digest != first.checkpoint_digest
    assert changed.source_lock_digest != first.source_lock_digest


def test_public_loader_binds_model_id_and_source_format(tmp_path: Path) -> None:
    root = create_tiny_llama_checkpoint(tmp_path / "model", num_hidden_layers=1)
    model = pllm.Model.path(str(root), format="safetensors", model_id="org/tiny")
    resolved = resolve_model(model)
    assert resolved.model is model
    assert resolved.path == root.resolve()
    assert resolved.manifest.id == "org/tiny"
    assert resolved.manifest.source_format == "safetensors"
    assert resolved.manifest.checkpoint_digest == resolved.checkpoint_digest
    assert resolved.manifest.source_lock_digest == resolved.source_lock_digest
    assert resolved.manifest.metadata["config_only"] is False


def test_remote_huggingface_model_uses_the_canonical_resolver(tmp_path: Path, monkeypatch) -> None:
    root = create_tiny_llama_checkpoint(tmp_path / "resolved", num_hidden_layers=1)
    calls = []

    def fake(source, **kwargs):
        calls.append((source, kwargs))
        return ResolvedModelSource(
            path=root.resolve(),
            model_id=kwargs["model_id"] or source,
            repo_id=source,
            revision=kwargs["revision"],
        )

    monkeypatch.setattr("pllm.model_loader.resolve_huggingface_source", fake)
    model = pllm.Model.hf(
        "org/model",
        model_id="public-id",
        revision="abc123",
        local_files_only=True,
    )
    manifest = pllm.load_model(model, token="secret", cache_dir=tmp_path / "cache")
    assert manifest.id == "public-id"
    assert calls == [
        (
            "org/model",
            {
                "model_id": "public-id",
                "revision": "abc123",
                "token": "secret",
                "cache_dir": tmp_path / "cache",
                "local_files_only": True,
            },
        )
    ]
    serialized = json.dumps(manifest.to_dict())
    assert "secret" not in serialized
    assert str(tmp_path / "cache") not in serialized


def test_shared_hf_snapshot_binds_commit_and_rejects_wrong_revision(tmp_path: Path, monkeypatch) -> None:
    commit = "a" * 40
    root = create_tiny_llama_checkpoint(
        tmp_path / "models--org--model" / "snapshots" / commit, num_hidden_layers=1,
    )

    def fake(source, **kwargs):
        return ResolvedModelSource(
            path=root.resolve(), model_id=source, repo_id=source, revision=kwargs["revision"],
        )

    monkeypatch.setattr("pllm.model_loader.resolve_huggingface_source", fake)
    manifest = pllm.load_model(pllm.Model.hf("org/model", revision=commit))
    assert manifest.metadata["source_lock"]["commit"] == commit
    assert manifest.metadata["source_lock"]["repo_id"] == "org/model"
    assert str(tmp_path) not in json.dumps(manifest.metadata["source_lock"])
    with pytest.raises(ModelLoadError, match="pinned revision"):
        pllm.load_model(pllm.Model.hf("org/model", revision="b" * 40))


def test_shared_hf_blob_content_is_checked_against_its_cache_identity(tmp_path: Path) -> None:
    import hashlib

    from pllm.model_loader import _source_lock

    commit = "a" * 40
    repository = tmp_path / "models--org--model"
    root = repository / "snapshots" / commit
    blobs = repository / "blobs"
    root.mkdir(parents=True)
    blobs.mkdir()
    payload = b"cached checkpoint source"
    etag = hashlib.sha256(payload).hexdigest()
    blob = blobs / etag
    blob.write_bytes(payload)
    link = root / "model.safetensors"
    link.symlink_to(blob)
    model = pllm.Model.hf("org/model", revision=commit)
    _source_lock(root, model)
    blob.write_bytes(b"cached checkpoint sourcf")
    with pytest.raises(ModelLoadError, match="shared HF blob digest mismatch"):
        _source_lock(root, model)
    link.unlink()
    outside = tmp_path / "user-data"
    outside.write_bytes(payload)
    link.symlink_to(outside)
    with pytest.raises(ModelLoadError, match="escapes its blob cache"):
        _source_lock(root, model)
    link.unlink()
    git_etag = hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest()
    git_blob = blobs / git_etag
    git_blob.write_bytes(payload)
    link.symlink_to(git_blob)
    _source_lock(root, model)
    git_blob.write_bytes(b"cached checkpoint sourcf")
    with pytest.raises(ModelLoadError, match="shared HF blob digest mismatch"):
        _source_lock(root, model)


@pytest.mark.parametrize("git_object", [False, True])
def test_deduplicated_hub_blob_preserves_repository_etag_and_rejects_escape(tmp_path, git_object):
    from pllm.model_loader import _source_lock

    commit = "a" * 40
    repository = tmp_path / "hub/models--org--model"
    root = repository / "snapshots" / commit
    root.mkdir(parents=True)
    (repository / "blobs").mkdir()
    payload = b"deduplicated public checkpoint"
    etag = (hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if git_object else hashlib.sha256(payload).hexdigest())
    # The shared store uses an independent storage address, not the source ETag.
    storage_key = "b" * 64
    shared = tmp_path / "hub/blobs" / storage_key[:2] / storage_key
    shared.parent.mkdir(parents=True)
    shared.write_bytes(payload)
    anchor = repository / "blobs" / etag
    anchor.symlink_to(shared)
    source = root / "model.safetensors"
    source.symlink_to(Path("../../blobs") / etag)
    model = pllm.Model.hf("org/model", revision=commit, local_files_only=True)
    _, _, lock = _source_lock(root, model)
    assert lock["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()

    shared.write_bytes(b"modified cached checkpoint")
    with pytest.raises(ModelLoadError, match="digest mismatch"):
        _source_lock(root, model)
    shared.write_bytes(payload)
    source.unlink()
    source.symlink_to(shared)
    with pytest.raises(ModelLoadError, match="escapes its blob cache"):
        _source_lock(root, model)

    source.unlink()
    source.symlink_to(anchor)
    anchor.unlink()
    outside = tmp_path / "outside" / storage_key[:2] / storage_key
    outside.parent.mkdir(parents=True)
    outside.write_bytes(payload)
    anchor.symlink_to(outside)
    with pytest.raises(ModelLoadError, match="escapes its blob cache"):
        _source_lock(root, model)


def test_runtime_model_request_accepts_canonical_and_legacy_shapes() -> None:
    canonical = model_from_runtime_spec({
        "engine": "masked",
        "kind": "huggingface",
        "source": "org/model",
        "model_id": "public",
        "revision": "abc",
    })
    assert canonical == pllm.Model.hf("org/model", model_id="public", revision="abc")
    assert model_from_runtime_spec({"kind": "huggingface", "repo_id": "org/model"}) == pllm.Model(
        "org/model"
    )
    assert model_from_runtime_spec({"kind": "gguf", "path": "/models/model.gguf"}) == pllm.Model.path(
        "/models/model.gguf", format="gguf"
    )
    assert model_from_runtime_spec({"kind": "ollama", "name": "qwen:latest"}) == pllm.Model.ollama(
        "qwen:latest"
    )
    assert model_from_runtime_spec({"model": {"source": "org/model"}}) == pllm.Model("org/model")
    for invalid in (
        {},
        {"source": "one", "path": "two"},
        {"repo_id": "one", "path": "two"},
        {"model": "org/model"},
        {"model": {"source": "org/model"}, "model_id": "outer"},
        {
            "kind": "ollama",
            "source": "qwen",
            "endpoint": "http://one",
            "base_url": "http://two",
        },
    ):
        with pytest.raises(pllm.ConfigurationError):
            model_from_runtime_spec(invalid)


def test_synchronous_ollama_loader_keeps_credentials_operational(monkeypatch) -> None:
    calls = []

    async def fake(base_url, name, *, api_key=None, client=None):
        calls.append((base_url, name, api_key, client))
        return pllm.ModelManifest(
            id=name,
            architecture="llama",
            source_format="ollama",
            source=f"{base_url}/{name}",
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            context_length=32,
        )

    monkeypatch.setattr("pllm.model_loader.load_ollama_model", fake)
    model = pllm.Model.ollama(
        "qwen:latest",
        endpoint="https://ollama.example",
        model_id="public-model",
    )
    manifest = pllm.load_model(model, api_key="secret")
    assert manifest.id == "public-model"
    assert manifest.metadata["model_spec"] == model.to_spec()
    assert "secret" not in json.dumps(manifest.to_dict())
    assert calls == [("https://ollama.example", "qwen:latest", "secret", None)]

    async def nested():
        with pytest.raises(ModelLoadError, match="running event loop"):
            pllm.load_model(model)

    asyncio.run(nested())


def test_tiny_model_is_a_deterministic_public_source(tmp_path: Path) -> None:
    model = TinyModel(model_id="tiny-public")
    first = pllm.load_model(model, cache_dir=tmp_path / "cache")
    second = pllm.load_model(
        pllm.Model.tiny(model_id="tiny-public"),
        cache_dir=tmp_path / "other-cache",
    )
    assert first.id == "tiny-public"
    assert first.architecture == "Qwen2ForCausalLM"
    assert first.source_format == "tiny"
    assert first.checkpoint_digest == second.checkpoint_digest
    assert first.source_lock_digest == second.source_lock_digest
    assert first.metadata["model_spec"] == model.to_spec()
    with pytest.raises(ModelLoadError, match="unsupported tiny model family"):
        pllm.load_model(pllm.Model("other", kind="tiny"), cache_dir=tmp_path / "cache")


def test_config_only_sources_are_explicitly_internal(tmp_path: Path) -> None:
    config = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 32,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    model = pllm.Model.path(str(tmp_path))
    with pytest.raises(ModelLoadError):
        pllm.load_model(model)
    resolved = resolve_model(model, allow_config_only=True)
    assert resolved.manifest.metadata["config_only"] is True
    assert resolved.checkpoint_digest is not None


def test_huggingface_pull_entry_is_unique() -> None:
    root = Path("python/pllm")
    users = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if "resolve_huggingface_source" in path.read_text(encoding="utf-8")
    )
    assert users == ["model_loader.py", "runtime/hf_hub.py"]


def test_recorded_source_digest_mismatch_and_unsupported_kind_fail_closed(tmp_path: Path) -> None:
    root = create_tiny_llama_checkpoint(tmp_path / "model", num_hidden_layers=1)
    weight = root / "model.safetensors"
    (root / ".pllm-model.json").write_text(
        json.dumps({
            "schema": 1,
            "repo_id": "org/model",
            "revision": "main",
            "commit": "abc",
            "files": [
                {
                    "path": weight.name,
                    "size": weight.stat().st_size,
                    "sha256": "0" * 64,
                }
            ],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="digest mismatch"):
        pllm.load_model(pllm.Model.path(str(root)))
    (root / ".pllm-model.json").write_text(
        json.dumps({
            "schema": 1,
            "repo_id": "org/model",
            "revision": "main",
            "commit": "abc",
            "files": [{"path": "missing.json", "size": 0, "sha256": None}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="missing recorded files"):
        pllm.load_model(pllm.Model.path(str(root)))
    with pytest.raises(TypeError):
        coerce_model(object())
