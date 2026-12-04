from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
import numpy as np
import pytest

from conftest import start_gateway, start_preparation
from pllm.runtime import OpenAI, PrivacyMode
from pllm.runtime import hf_hub
from pllm.runtime.client import _BFVStageClient
from pllm.runtime.config import GatewayConfig
from pllm.runtime.hf_hub import _configure_hf_transfer, resolve_huggingface_source
from pllm.runtime.loaders import load_hf_directory
from pllm.runtime.proprietary_engine import DirectFHETransformerEngine
from pllm.runtime.quantization import quantize_activation_per_row
from pllm.runtime.stage_protocol import DirectFHEStageRequest, DirectFHEStageResponse
from pllm.runtime.tiny_gemma import create_tiny_gemma4_checkpoint
from pllm.runtime.transformer_client import ClientBundle
from pllm.runtime.transformer_engine import MaskedTransformerEngine

PYDEPS = os.environ.get("PLLM_TENSEAL_PATH", "")


def test_native_inert_fileno_preserves_handled_exception_context():
    from pllm import _native

    owner = _native._ReadonlyFD()
    try:
        raise ValueError("prior handled exception")
    except ValueError as prior:
        with pytest.raises(RuntimeError) as caught:
            owner.fileno()
        error = caught.value
        message = "descriptor alias requires validated OPEN owner"
        assert type(error) is RuntimeError
        assert str(error) == message
        assert error.args == (message,)
        assert error.__context__ is prior
        assert error.__cause__ is None
        assert error.__suppress_context__ is False
    assert owner.state == _native._ReadonlyFD.INERT


def test_cached_pin_outer_refuses_before_any_input_or_factory(monkeypatch):
    from types import SimpleNamespace

    class Poison:
        def __str__(self):
            raise AssertionError("coercion")

        def encode(self, *args):
            raise AssertionError("encoding")

    def forbidden(*args, **kwargs):
        raise AssertionError("unfunded operation")

    monkeypatch.setattr(hf_hub, "_validate_cached_pin_request", forbidden)
    monkeypatch.setattr(hf_hub, "_walk_cached_pin_root", forbidden)
    monkeypatch.setattr(hf_hub.os, "open", forbidden)
    custody = SimpleNamespace(entry_lease=object(), quote=object(), owner=object())
    with pytest.raises(hf_hub.HuggingFaceSourceError, match="root producer unavailable"):
        hf_hub._open_cached_pin_root(Poison(), Poison(), Poison(), Poison(),
                                     custody=custody, admission=forbidden)


@pytest.mark.parametrize("root,repo,pin", [
    ("/", "org/repo", "a" * 40),
    ("/cache/é", "O_1/r.e-p", "0123456789abcdef" * 2 + "01234567"),
])
def test_cached_pin_pure_supported_grammar(root, repo, pin):
    from pllm.runtime.source_io import SourceReadPolicy
    policy = SourceReadPolicy(bounded_json=True, _unbuffered=True)
    assert hf_hub._validate_cached_pin_request(root, repo, pin, policy) is None


@pytest.mark.parametrize("root,repo,pin", [
    ("//cache", "org/repo", "a" * 40), ("/cache/", "org/repo", "a" * 40),
    ("/a//b", "org/repo", "a" * 40), ("/a/./b", "org/repo", "a" * 40),
    ("/..", "org/repo", "a" * 40), ("/a\0", "org/repo", "a" * 40),
    ("/a\x1f", "org/repo", "a" * 40), ("/a\x7f", "org/repo", "a" * 40),
    ("/a\x9f", "org/repo", "a" * 40), ("/a\ud800", "org/repo", "a" * 40),
    ("/a", "org/r..p", "a" * 40), ("/a", "org/r--p", "a" * 40),
    ("/a", "org/r.git", "a" * 40), ("/a", "org/-repo", "a" * 40),
    ("/a", "org/r/extra", "a" * 40), ("/a", "org/répo", "a" * 40),
    ("/a", "o" * 97 + "/repo", "a" * 40), ("/a", "org/repo", "A" * 40),
    ("/a", "org/repo", "a" * 39),
])
def test_cached_pin_pure_rejects_unsupported_grammar(root, repo, pin):
    from pllm.runtime.source_io import SourceReadPolicy
    with pytest.raises(hf_hub.HuggingFaceSourceError):
        hf_hub._validate_cached_pin_request(
            root, repo, pin, SourceReadPolicy(bounded_json=True, _unbuffered=True))


def test_cached_pin_exact_types_and_limits_precede_input_scan():
    from pllm.runtime.source_io import SourceReadPolicy

    class Text(str):
        def __len__(self):
            raise AssertionError("subclass inspected")

    policy = SourceReadPolicy(bounded_json=True, _unbuffered=True)
    with pytest.raises(hf_hub.HuggingFaceSourceError, match="input bounds"):
        hf_hub._validate_cached_pin_request(Text("/cache"), "org/repo", "a" * 40, policy)
    object.__setattr__(policy, "metadata_bytes", True)
    with pytest.raises(hf_hub.HuggingFaceSourceError, match="policy limits"):
        hf_hub._validate_cached_pin_request(object(), object(), object(), policy)
    with pytest.raises(hf_hub.HuggingFaceSourceError, match="policy"):
        hf_hub._validate_cached_pin_request("/", "org/repo", "a" * 40, object())


def test_cached_pin_inventory_missing_item_and_checked_overflow(monkeypatch):
    import sys
    from pllm.runtime import source_io
    policy = source_io.SourceReadPolicy(bounded_json=True, _unbuffered=True)
    names = ("helpers", "code", "frames_tracebacks", "owner", "slots_and_exception_refs",
             "error", "native_wrapper_overlap", "result_and_provenance", "startup_base",
             "native_error_controls", "inventory_control_storage")
    # Arithmetic fault injection only: these dictionaries grant no entry funding.
    for missing in names:
        items = dict.fromkeys(names, 1)
        del items[missing]
        monkeypatch.setattr(source_io, "_cached_pin_root_controls", lambda: items)
        with pytest.raises(source_io.SourceReadError, match="pricing unavailable"):
            source_io._cached_pin_root_peak(policy, "/cache", "org/repo", "a" * 40)
    items = dict.fromkeys(names, sys.maxsize)
    with pytest.raises(source_io.SourceReadError, match="addressable"):
        source_io._cached_pin_root_peak(policy, "/cache", "org/repo", "a" * 40)


def test_cached_pin_derived_sizes_without_deriving_names(monkeypatch):
    from pllm.runtime import source_io
    names = ("helpers", "code", "frames_tracebacks", "owner", "slots_and_exception_refs",
             "error", "native_wrapper_overlap", "result_and_provenance", "startup_base",
             "native_error_controls", "inventory_control_storage")
    monkeypatch.setattr(source_io, "_cached_pin_root_controls", lambda: dict.fromkeys(names, 1))
    policy = source_io.SourceReadPolicy(bounded_json=True, _unbuffered=True)
    short = source_io._cached_pin_root_peak(policy, "/", "o/r", "a" * 40)
    long = source_io._cached_pin_root_peak(policy, "/", "o" * 96 + "/" + "r" * 96, "a" * 40)
    assert long > short
    # Pure numeric overlap check, not a qualified inventory or admitted entry.
    assert source_io._cached_pin_root_peak(policy, "/" + "x" * 100, "o/r", "a" * 40) > short


@pytest.mark.parametrize("failure", ["child", "fstat", "parent_unknown", "replacement", "final_status"])
def test_cached_pin_fake_walk_failures_retain_slots_without_replay(monkeypatch, failure):
    import pllm
    from types import SimpleNamespace
    from pllm.model_loader import _SourceStorageCustody, _source_close_root_slots
    from pllm.runtime import source_io
    original = RuntimeError(failure)
    created = []

    class FakeFD:
        INERT, OPEN, OPEN_FAILED, OPEN_ERROR, CLOSE_ACTIVE, CLOSED, UNKNOWN = range(7)
        DIRECTORY = 8

        def __init__(self):
            if failure == "replacement" and len(created) == 2:
                raise original
            self._state = self.INERT
            self.kind = self.DIRECTORY
            self.closes = self.opens = self.final_reads = 0
            self.final = False
            created.append(self)

        @property
        def state(self):
            if self.final:
                self.final_reads += 1
                # Final status getter fault, NOT tuple-allocation injection.
                if failure == "final_status" and self.final_reads == 2:
                    raise original
            return self._state

        def open_absolute(self, path, kind):
            assert path == b"/" and self.opens == 0
            self.opens += 1
            self._state = self.OPEN

        def open_at(self, parent, name, kind):
            assert self.opens == 0 and parent._state == self.OPEN
            self.opens += 1
            self._state = self.OPEN
            if failure in ("child", "fstat"):
                self._state = self.OPEN_ERROR if failure == "child" else self.OPEN_FAILED
                raise original
            self.final = name == b"a" * 40

        def close(self):
            assert self._state in (self.OPEN, self.OPEN_FAILED)
            self.closes += 1
            self._state = self.UNKNOWN if failure == "parent_unknown" else self.CLOSED

    monkeypatch.setattr(pllm, "_native", SimpleNamespace(_ReadonlyFD=FakeFD))
    # Bypass missing pricing only to exercise unwired mechanical state machine.
    # This is NOT evidence of funded C_entry, admission authority or readiness.
    monkeypatch.setattr(source_io, "_cached_pin_root_peak", lambda *args: 1)
    custody = _SourceStorageCustody()
    admission = source_io._MetadataAdmission(1, admit_peak=lambda value: None)
    with pytest.raises((RuntimeError, hf_hub.HuggingFaceSourceError)):
        hf_hub._walk_cached_pin_root(
            "/cache", "org/repo", "a" * 40,
            source_io.SourceReadPolicy(bounded_json=True, _unbuffered=True),
            custody=custody, admission=admission)
    owner = custody.owner
    assert owner._root_walk_state == "unresolved" and owner.primary is not None
    assert owner._root_fd_a is not None and owner._root_fd_b is not None
    if failure == "parent_unknown":
        first_closes = owner._root_fd_a.closes
        with pytest.raises(Exception, match="unresolved"):
            _source_close_root_slots(owner)
        assert owner._root_fd_a.closes == first_closes
    assert all(handle.opens <= 1 for handle in created)


def test_cached_pin_fake_publication_failure_keeps_published_owner(monkeypatch):
    import pllm
    from types import SimpleNamespace
    from pllm.model_loader import _OwnedModelSource, _SourceStorageCustody
    from pllm.runtime import source_io
    custody = _SourceStorageCustody()
    original = RuntimeError("publication failed")
    created = []

    class FakeFD:
        def __init__(self):
            created.append(self)

        def open_absolute(self, *args):
            raise AssertionError("open before both publications")

    def publish(owner, name, value):
        if name == "_root_fd_b":
            raise original
        object.__setattr__(owner, name, value)

    monkeypatch.setattr(pllm, "_native", SimpleNamespace(_ReadonlyFD=FakeFD))
    monkeypatch.setattr(source_io, "_cached_pin_root_peak", lambda *args: 1)
    monkeypatch.setattr(_OwnedModelSource, "__setattr__", publish)
    with pytest.raises(RuntimeError) as caught:
        hf_hub._walk_cached_pin_root(
            "/cache", "org/repo", "a" * 40,
            source_io.SourceReadPolicy(bounded_json=True, _unbuffered=True),
            custody=custody,
            admission=source_io._MetadataAdmission(1, admit_peak=lambda value: None))
    assert caught.value is original
    assert custody.owner._root_fd_a is created[0]
    assert custody.owner._root_fd_b is None
    assert custody.owner.primary is original
    assert custody.owner._root_walk_state == "unresolved"


def test_cached_pin_fake_success_retains_exact_provenance_and_final_slot(monkeypatch):
    import pllm
    from types import SimpleNamespace
    from pllm.model_loader import _SourceStorageCustody
    from pllm.runtime import source_io
    created, opened = [], []

    class FakeFD:
        INERT, OPEN, OPEN_FAILED, OPEN_ERROR, CLOSE_ACTIVE, CLOSED, UNKNOWN = range(7)
        DIRECTORY = 8

        def __init__(self):
            self.state = self.INERT
            self.kind = self.DIRECTORY
            created.append(self)

        def open_absolute(self, path, kind):
            assert self.state == self.INERT and path == b"/" and kind == self.DIRECTORY
            self.state = self.OPEN
            opened.append((self, path))

        def open_at(self, parent, name, kind):
            assert self.state == self.INERT and parent.state == self.OPEN
            assert kind == self.DIRECTORY
            self.state = self.OPEN
            opened.append((self, name))

        def close(self):
            assert self.state == self.OPEN
            self.state = self.CLOSED

    monkeypatch.setattr(pllm, "_native", SimpleNamespace(_ReadonlyFD=FakeFD))
    # Fake-only mechanical completion: pricing bypass is NOT funded C_entry,
    # qualified admission, real native/FS walking, or production readiness.
    monkeypatch.setattr(source_io, "_cached_pin_root_peak", lambda *args: 1)
    custody = _SourceStorageCustody()
    retained_owner = custody.owner
    cache_root = "/" + "cache"
    repo_id = "/".join(("org", "repo"))
    revision = "".join(("a" * 20, "b" * 20))
    result = hf_hub._walk_cached_pin_root(
        cache_root, repo_id, revision,
        source_io.SourceReadPolicy(bounded_json=True, _unbuffered=True),
        custody=custody,
        admission=source_io._MetadataAdmission(1, admit_peak=lambda value: None))
    assert len(result) == 5
    owner, active_slot, returned_root, returned_repo, returned_pin = result
    assert owner is retained_owner is custody.owner
    assert returned_root is cache_root and returned_repo is repo_id and returned_pin is revision
    assert active_slot == owner._root_active_slot
    final_slot = getattr(owner, "_root_fd_" + active_slot)
    assert final_slot is created[-1] is opened[-1][0]
    assert final_slot.state == FakeFD.OPEN and final_slot.kind == FakeFD.DIRECTORY
    assert owner._root_walk_state == "ready"
    assert all(handle.state == FakeFD.CLOSED for handle in created[:-1])
    assert [name for _, name in opened] == [
        b"/", b"cache", b"models--org--repo", b"snapshots", revision.encode("ascii")]


def run(value):
    return asyncio.run(value)


def test_privacy_mode_is_a_server_startup_configuration():
    assert PrivacyMode.parse("public") is PrivacyMode.PUBLIC
    assert PrivacyMode.parse("proprietary") is PrivacyMode.PROPRIETARY
    assert GatewayConfig.from_dict({"privacy_mode": "proprietary"}).privacy_mode == "proprietary"


def test_huggingface_local_source_resolution(tmp_path: Path):
    root = create_tiny_gemma4_checkpoint(tmp_path / "hf-model")
    resolved = resolve_huggingface_source(root, model_id="tiny-hf")
    assert resolved.path == root.resolve()
    assert resolved.model_id == "tiny-hf"
    assert resolved.repo_id is None


def test_huggingface_repo_resolution_uses_shared_hub_snapshot(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    root = create_tiny_gemma4_checkpoint(tmp_path / "snapshot")
    captured = {}

    def fake_download(repo_id, **kwargs):
        captured.update(repo_id=repo_id, **kwargs)
        return str(root.resolve())

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    resolved = resolve_huggingface_source(
        "org/model",
        revision="abc123",
        token="secret",
        cache_dir=tmp_path / "cache",
    )
    assert resolved.path == root.resolve()
    assert resolved.model_id == "org/model"
    assert captured["repo_id"] == "org/model"
    assert captured["revision"] == "abc123"
    assert captured["token"] == "secret"
    assert captured["cache_dir"] == str(tmp_path / "cache")
    assert captured["local_files_only"] is False
    assert "*.safetensors" in captured["allow_patterns"]
    assert "*.bin" in captured["ignore_patterns"]


def test_huggingface_download_defaults_to_resumable_http(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    _configure_hf_transfer()
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"

    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    _configure_hf_transfer()
    assert os.environ["HF_HUB_DISABLE_XET"] == "0"


def test_huggingface_environment_auth_and_cache_are_delegated(tmp_path: Path, monkeypatch):
    root = create_tiny_gemma4_checkpoint(tmp_path / "snapshot")
    captured = {}

    def fake_download(repo_id, **kwargs):
        captured.update(repo_id=repo_id, **kwargs)
        return root.resolve()

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    monkeypatch.setenv("HF_TOKEN", "environment-token")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    resolve_huggingface_source("org/model")
    assert captured["token"] is None
    assert captured["cache_dir"] is None


def test_huggingface_offline_source_uses_shared_cache(tmp_path: Path, monkeypatch):
    root = create_tiny_gemma4_checkpoint(tmp_path / "snapshot")
    captured = {}

    def fake_download(repo_id, **kwargs):
        captured.update(repo_id=repo_id, **kwargs)
        return str(root.resolve())

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    resolved = resolve_huggingface_source("org/model", local_files_only=True)
    assert resolved.path == root.resolve()
    assert captured["local_files_only"] is True
    assert captured["cache_dir"] is None


def test_public_and_proprietary_bundles_advertise_distinct_protocols(tmp_path: Path):
    root = create_tiny_gemma4_checkpoint(tmp_path / "tiny", num_hidden_layers=1)
    manifest = load_hf_directory(root, model_id="tiny")
    public = MaskedTransformerEngine(threads=1, tenseal_path=PYDEPS)
    proprietary = DirectFHETransformerEngine(threads=1, tenseal_path=PYDEPS)
    run(public.load(manifest))
    manifest2 = load_hf_directory(root, model_id="tiny-proprietary")
    run(proprietary.load(manifest2))
    public_bundle = ClientBundle.unpack(public.client_bundle("tiny"))
    proprietary_bundle = ClientBundle.unpack(proprietary.client_bundle("tiny-proprietary"))
    assert public_bundle.privacy["mode"] == "public"
    assert public_bundle.privacy["protocol"] == "masked_w4a4"
    assert public_bundle.privacy["model_weight_correlations_disclosed"] is True
    assert public_bundle.stages["token_lookup"].client_weight is not None
    assert public_bundle.stages["lm_head"].client_weight is not None
    assert proprietary_bundle.privacy["mode"] == "proprietary"
    assert proprietary_bundle.privacy["protocol"] == "direct_bfv_w4a4"
    assert proprietary_bundle.privacy["model_weight_correlations_disclosed"] is False
    assert proprietary_bundle.privacy["malicious_client_model_privacy"] is False
    assert proprietary_bundle.stages["token_lookup"].client_weight is None
    assert proprietary_bundle.stages["lm_head"].client_weight is None


@pytest.mark.he
def test_proprietary_direct_bfv_stage_matches_clear_w4a4(tmp_path: Path):
    root = create_tiny_gemma4_checkpoint(
        tmp_path / "tiny-direct",
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
    )
    manifest = load_hf_directory(root, model_id="tiny-direct")
    engine = DirectFHETransformerEngine(threads=1, tenseal_path=PYDEPS)
    run(engine.load(manifest))
    stage = next(row for row in manifest.stages if row.id == "layers.0.self_attn.qkv_proj")
    runtime = engine.models[manifest.id].stages[stage.id]
    client = _BFVStageClient(plain_modulus=runtime.modulus, pydeps_path=PYDEPS)
    engine.register_bfv_context(manifest.id, "ctx", client.public_context)
    activation = np.random.default_rng(3).normal(size=(2, stage.in_features)).astype(np.float32)
    qa = quantize_activation_per_row(activation, bits=4)
    request = DirectFHEStageRequest(
        model=manifest.id,
        stage_id=stage.id,
        context_id="ctx",
        input_shape=qa.original_shape,
        activation_scales=qa.scales,
        encrypted_rows=tuple(client.encrypt(row) for row in qa.values),
    )
    response = DirectFHEStageResponse.unpack(
        run(engine.execute_stage(manifest.id, stage, [request.pack()]))[0]
    )
    actual = np.stack([client.decrypt(row, stage_id=stage.id) for row in response.output_rows]).astype(np.int64)
    actual = np.where(actual > runtime.modulus // 2, actual - runtime.modulus, actual)
    expected = qa.values.astype(np.int32) @ runtime.weight.values.astype(np.int32).T
    assert np.array_equal(actual, expected)


@pytest.mark.he
def test_both_modes_complete_openai_responses_without_remote_plaintext(tmp_path: Path):
    root = create_tiny_gemma4_checkpoint(
        tmp_path / "tiny-api",
        vocab_size=4,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
    )
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config.update({"bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 3})
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (root / "pllm_tokenizer.json").write_text(json.dumps({
        "type": "alphabet",
        "alphabet": " a",
        "vocab_size": 4,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
    }))
    canary = "PRIVATE-MODE-CANARY-5f21"
    results = {}
    for mode, engine in (
        ("public", MaskedTransformerEngine(threads=1, tenseal_path=PYDEPS)),
        ("proprietary", DirectFHETransformerEngine(threads=1, tenseal_path=PYDEPS)),
    ):
        gateway = start_gateway(
            bfv=True,
            engines={engine.capabilities.name: engine},
            privacy_mode=mode,
        )
        preparation = None
        try:
            model_id = f"tiny-{mode}"
            if mode == "public":
                preparation_engine = MaskedTransformerEngine(threads=1)
                run(preparation_engine.load(load_hf_directory(root, model_id=model_id)))
                preparation = start_preparation(
                    preparation_engine, gateway.base_url, gateway.push_api_key
                )
            with httpx.Client(base_url=gateway.base_url, timeout=120) as admin:
                loaded = admin.post(
                    "/v1/runtime/models/load",
                    headers={"Authorization": f"Bearer {gateway.api_key}"},
                    json={
                        "engine": engine.capabilities.name,
                        "kind": "huggingface",
                        "path": str(root),
                        "model_id": model_id,
                    },
                )
                assert loaded.status_code == 200, loaded.text
                listed = admin.get(
                    "/v1/models", headers={"Authorization": f"Bearer {gateway.api_key}"}
                ).json()["data"]
                descriptor = next(row for row in listed if row["id"] == model_id)
                assert descriptor["runtime"]["privacy_mode"] == mode
            with OpenAI(
                api_key=gateway.api_key,
                base_url=gateway.base_url,
                preparation_base_url=preparation.base_url if preparation else None,
                preparation_api_key=preparation.api_key if preparation else None,
                correlation_mode="bfv",
                correlation_prefetch=1,
                tenseal_path=PYDEPS,
                timeout=120,
            ) as client:
                if mode == "public":
                    rows = client.prepared_rows_for_response(
                        canary, 1, model=model_id
                    )
                    client.preprocess(model_id, count=rows)
                response = client.responses.create(
                    model=model_id,
                    input=canary,
                    max_output_tokens=1,
                    temperature=0,
                )
                assert response.status == "incomplete"
                audit = client.privacy_audit.to_dict()
                assert audit["plaintext_prompt_bytes_sent"] == 0
                assert audit["plaintext_token_ids_sent"] == 0
                if mode == "public":
                    assert audit["preparation_upload_bytes"] > 0
                    assert audit["inference_upload_bytes"] > 0
                    assert audit["online_steps"] > 0
                    assert audit["direct_fhe_steps"] == 0
                else:
                    assert audit["correlation_count"] == 0
                    assert audit["online_steps"] > 0
                    assert audit["direct_fhe_steps"] == audit["online_steps"]
                    assert audit["direct_fhe_upload_bytes"] > 0
                assert len(response.output_text) == 1
                assert response.usage is not None and response.usage.output_tokens == 1
                results[mode] = response.output_text
            remote_audit = b"\n".join(payload for _, payload in gateway.audit)
            assert canary.encode() not in remote_audit
        finally:
            gateway.close()
            if preparation is not None:
                preparation.close()
    assert set(results) == {"public", "proprietary"}
    assert results["public"] == results["proprietary"]
    assert len(results["public"]) == 1

@pytest.mark.parametrize(
    ("mode", "expected_engine"),
    [
        ("public", "masked-transformer-w4a4"),
        ("proprietary", "guarded-transformer-proprietary"),
    ],
)
def test_server_cli_mode_selects_engine_and_hf_model(
    tmp_path: Path,
    monkeypatch,
    mode: str,
    expected_engine: str,
):
    from pllm._cli.app import build_parser
    from pllm.runtime import cli

    root = create_tiny_gemma4_checkpoint(tmp_path / mode, num_hidden_layers=1)
    captured = {}

    def fake_run(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    args = build_parser().parse_args([
        "serve",
        "inference",
        "--privacy-mode", mode,
        "--api-key", "test",
        "--provider-push-api-key", "push-test",
        "--model", str(root),
        "--model-id", f"tiny-{mode}",
        "--local-files-only",
    ])
    cli.run_server(args)
    app = captured["app"]
    assert app.state.config.privacy_mode == mode
    assert expected_engine in app.state.engines
    assert app.state.config.engine_models[0]["engine"] == expected_engine
    assert app.state.config.engine_models[0]["model_id"] == f"tiny-{mode}"
