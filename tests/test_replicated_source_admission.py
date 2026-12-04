"""Generated, small source admission fixtures; no publisher or worker execution."""

import json
from pathlib import Path

import pytest
import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pllm import Model, model_loader
from pllm.configuration import Deployment, ExecutionBudget, Experiment
from pllm.profiles import PumaThreePartyCpu
from pllm.protocols import PumaThreePartyDecoder
from pllm.runtime import checkpoint_shards, delegated_source, source_io
from pllm.runtime import replicated_source


def _forbidden(*args, **kwargs):
    raise AssertionError("replicated metadata admission acquired a tensor-value owner")


def _experiment_fixture(path, *, weights="private", storage="expanded"):
    """Generate tiny original tensors from the real SDK metadata contract only."""
    root = path / "source"
    root.mkdir()
    config = {
        "model_type": "qwen2", "hidden_size": 2, "intermediate_size": 2,
        "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
        "head_dim": 2, "vocab_size": 5, "tie_word_embeddings": False,
        "hidden_act": "silu", "attention_bias": True,
        "max_position_embeddings": 64, "rope_theta": 10000,
        "rms_norm_eps": 0.000001, "attention_dropout": 0.0,
        "use_sliding_window": False, "use_cache": True, "max_window_layers": 1,
        "bos_token_id": 0, "eos_token_id": 1,
    }
    (root / "config.json").write_text(json.dumps(config))
    tokenizer = Tokenizer(WordLevel(
        {"<bos>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4},
        unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens(["<bos>", "<eos>", "<unk>"])
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<bos>", "eos_token": "<eos>", "add_bos_token": False,
        "model_max_length": 64,
    }))
    experiment = Experiment(
        "source-admission", PumaThreePartyCpu(
            Model.path(str(root)), linear=PumaThreePartyDecoder(
                weights=weights, storage=storage,
                range_policy="checked" if weights == "public" else "static")),
        Deployment.local(root=str(path / "roles")),
        ExecutionBudget(requests=1, max_input_tokens=8, max_new_tokens=2))
    contract = json.loads(replicated_source._native.replicated_source_contract(
        experiment.canonical_bytes(), delegated_source._encode_config(config), 8, 2,
        "0" * 64, "0" * 64))
    save_file({key: np.ones(shape, dtype=np.float32) if "norm" in key
               else np.zeros(shape, dtype=np.float32)
               for key, shape in contract["source_shapes"].items()},
              root / "model.safetensors", metadata={"format": "pt"})
    return experiment


@pytest.mark.rust
@pytest.mark.parametrize("weights,storage", [
    ("private", "expanded"), ("public", "expanded"), ("public", "compact"),
])
def test_specs_only_admission_preserves_specs_locks_and_pin(tmp_path, monkeypatch, weights, storage):
    experiment = _experiment_fixture(tmp_path, weights=weights, storage=storage)
    root = Path(experiment.pipeline.model.source).resolve()
    checkpoint, lock_digest, lock = model_loader._source_lock(root, experiment.pipeline.model)
    experiment = experiment.with_params(pipeline__model__expected_checkpoint_digest=checkpoint)
    config = delegated_source._encode_config(source_io._checkpoint_json(
        (root / "config.json").read_bytes(), "config.json"))
    contract = json.loads(replicated_source._native.replicated_source_contract(
        experiment.canonical_bytes(), config, experiment.budget.max_input_tokens,
        experiment.budget.max_new_tokens, "0" * 64, "0" * 64))
    identities = source_io._checkpoint_files(root, contract["source_float32_bytes"], delegated_source._capacity(contract))
    store, expected_specs = delegated_source._store(root, identities, contract)
    store.clear_cache()

    locked = source_io._lock_checkpoint
    native_contract = replicated_source._native.replicated_source_contract
    lock_calls, events = [], []

    def observe_lock(path, model, size, actual_identities, capacity="capsule"):
        result = locked(path, model, size, actual_identities, capacity)
        lock_calls.append((path, model, size, actual_identities, capacity, result))
        events.append("lock")
        return result

    def observe_contract(*args):
        events.append("contract")
        return native_contract(*args)

    monkeypatch.setattr(source_io, "_lock_checkpoint", observe_lock)
    monkeypatch.setattr(replicated_source._native, "replicated_source_contract", observe_contract)
    monkeypatch.setattr(checkpoint_shards, "_AdmittedTensorStore", _forbidden)
    monkeypatch.setattr(delegated_source, "_store", _forbidden)
    admitted = replicated_source.admit_source(experiment)
    assert admitted._tensor_specs == expected_specs
    assert admitted._identities == identities
    assert (admitted.checkpoint_digest, admitted.source_lock_digest, dict(admitted.source_lock)) == (
        checkpoint, lock_digest, lock)
    assert events == ["contract", "lock", "contract", "lock"]
    assert len(lock_calls) == 2
    assert lock_calls[0] == lock_calls[1] == (
        root, experiment.pipeline.model, contract["source_float32_bytes"],
        identities, delegated_source._capacity(contract), (checkpoint, lock_digest, lock))
    assert lock_calls[0][0] is lock_calls[1][0] is admitted.path
    assert lock_calls[0][3] is lock_calls[1][3] is admitted._identities
    lock_calls.clear()
    events.clear()
    wrong_pin = "0" * 64 if checkpoint != "0" * 64 else "1" * 64
    with pytest.raises(ValueError, match="differs from expected_checkpoint_digest"):
        replicated_source.admit_source(experiment.with_params(
            pipeline__model__expected_checkpoint_digest=wrong_pin))
    assert events == ["contract", "lock"]
    assert len(lock_calls) == 1
    assert lock_calls[0][-1] == (checkpoint, lock_digest, lock)


@pytest.mark.rust
def test_trailing_inventory_mutation_refuses_before_content_lock(tmp_path, monkeypatch):
    experiment = _experiment_fixture(tmp_path)
    root = Path(experiment.pipeline.model.source)
    unchanged = source_io._checkpoint_unchanged
    checks = []

    def mutate_at_trailing_check(path, size, identities, capacity="capsule"):
        checks.append(identities)
        if len(checks) == 2:
            with (root / "model.safetensors").open("ab") as stream:
                stream.write(b"\0")
        return unchanged(path, size, identities, capacity)

    monkeypatch.setattr(source_io, "_checkpoint_unchanged", mutate_at_trailing_check)
    monkeypatch.setattr(checkpoint_shards, "_AdmittedTensorStore", _forbidden)
    monkeypatch.setattr(source_io, "_lock_checkpoint", _forbidden)
    with pytest.raises(source_io.DelegatedSourceError, match="source changed after admission"):
        replicated_source.admit_source(experiment)
    assert len(checks) == 2 and checks[0] is checks[1]
