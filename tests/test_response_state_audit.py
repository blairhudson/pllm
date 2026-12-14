"""The measured audit detects exact-state differences and retires instrumentation."""
import asyncio
import gc
import hashlib
import hmac
import json
import weakref

import numpy as np
import pytest

from pllm import Deployment, ExecutionBudget, Experiment, Model, lower_model
from pllm.metrics import BenchmarkTarget, Scenario
from pllm.profiles import ClientOnlyCpu
from pllm.quantization import SymmetricPerRow
from pllm.runtime.benchmark_cli import LoopbackBenchmarkError, run_loopback_benchmark
from pllm.runtime.benchmark_response_audit import _array, _commit, response_state_audit
from pllm.runtime.client import RuntimeClient
from pllm.runtime.dashboard import OTelStore
from pllm.runtime.loaders import load_hf_directory
from pllm.runtime.model_binding import compile_runtime_model
from pllm.runtime.semantic_executor import SemanticDecoderRuntime
from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
from pllm.runtime.transformer_client import ClientBundle, MaskedTransformerClientRuntime
from pllm.runtime.transformer_engine import MaskedTransformerEngine


def test_target_audit_contract():
    exp = Experiment("audit", ClientOnlyCpu(Model.tiny()), Deployment.local(root="local://audit"), ExecutionBudget(1, 128, 8))
    ordinary = BenchmarkTarget.response(exp)
    assert "state_audit" not in ordinary.to_spec()["parameters"]
    audited = BenchmarkTarget.response(exp, state_audit=True)
    assert audited.digest != ordinary.digest
    assert BenchmarkTarget.from_spec(audited.to_spec()).digest == audited.digest
    for kw in ({"state_audit": 1}, {"state_audit": True, "backend": "docker"},
               {"state_audit": True, "scenario": Scenario.repeat()},
               {"state_audit": True, "scenario": Scenario.cold(max_output_tokens=65)},
               {"state_audit": True, "client_metadata": True},
               {"state_audit": True, "concurrent_requests": 2}):
        with pytest.raises(ValueError):
            BenchmarkTarget.response(exp, **kw)


def compiled_fixture(tmp_path, family, *, tie_word_embeddings=True):
    path = create_tiny_llama_checkpoint(tmp_path / "model", model_type=family,
        with_qkv_bias=family == "qwen2", qk_norm=family == "qwen3",
        tie_word_embeddings=tie_word_embeddings)
    engine = MaskedTransformerEngine(threads=1, weight_bits=8, activation_bits=8)
    asyncio.run(engine.load(load_hf_directory(path, model_id="audit")))
    bundle = ClientBundle.unpack(engine.client_bundle("audit", placement="client"))
    plan = lower_model(json.loads((path / "config.json").read_text()), batch=1,
                       max_input_tokens=16, max_new_tokens=3)
    compiled = compile_runtime_model(plan, bundle, composition=ClientOnlyCpu(Model("audit"),
        quantization=SymmetricPerRow(causal_reduction="prefix_f32")))
    return compiled, compiled.client_linear_executor(engine)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_audit_preserves_decoding_detects_bit_change_and_keeps_no_runtime(tmp_path, family):
    compiled, remote = compiled_fixture(tmp_path, family)
    all_rows, all_tokens = [], []
    original = MaskedTransformerClientRuntime.sample
    for changed in (False, False, True):
        runtime = compiled.runtime(remote)
        rng = runtime.rng
        logits = runtime.forward_ids([0, 2, 3])[-1]
        if changed:
            runtime.caches[0].key.view(np.uint32).flat[0] ^= 1
        tokens = []
        with response_state_audit(b"x" * 32) as records:
            for _ in range(3):
                token = runtime.sample(logits, temperature=0)
                tokens.append(token)
                if len(tokens) < 3:
                    logits = runtime.forward_ids([token])[-1]
        assert runtime.rng is rng
        assert MaskedTransformerClientRuntime.sample is original
        assert all(row["rng_before"] == row["rng_after"] for row in records[0]["selections"])
        all_rows.append(records)
        all_tokens.append(tokens)
        reference = weakref.ref(runtime)
        runtime.close()
        del runtime
        gc.collect()
        assert reference() is None
    assert all_rows[0] == all_rows[1]
    assert all_tokens[0] == all_tokens[1]
    assert all_rows[0][0]["selections"][0]["logits_and_active_kv"] != all_rows[2][0]["selections"][0]["logits_and_active_kv"]


def test_failure_restores_sampler_rng_and_lock(tmp_path, monkeypatch):
    compiled, remote = compiled_fixture(tmp_path, "llama")
    runtime = compiled.runtime(remote)
    rng = runtime.rng
    logits = runtime.forward_ids([0, 2])[-1]
    def failure(*args, **kwargs):
        raise RuntimeError("injected sampler failure")
    monkeypatch.setattr(MaskedTransformerClientRuntime, "sample", failure)
    with pytest.raises(RuntimeError, match="injected"):
        with response_state_audit(b"x" * 32) as records:
            runtime.sample(logits)
    assert records[0]["failed"]
    assert runtime.rng is rng
    assert MaskedTransformerClientRuntime.sample is failure
    with response_state_audit(b"x" * 32):
        pass
    runtime.close()


def _state_commitment(salt, logits, caches):
    digest = hmac.new(salt, b"pllm.response-full-state.v1\0", hashlib.sha256)
    _array(digest, logits)
    checked = logits.size
    for cache in caches:
        for active in (cache.key[:cache.length], cache.value[:cache.length]):
            _array(digest, active)
            checked += active.size
    return {
        "cache_lengths": [cache.length for cache in caches],
        "checked_values": checked,
        "logits_and_active_kv": digest.hexdigest(),
    }


def _cold_greedy_oracle(compiled, remote, prompt, salt):
    """Recompute each complete prefix independently of SDK sampling and feedback."""
    prefix = list(prompt)
    selected, rows = [], []
    for _ in range(2):
        runtime = compiled.runtime(remote)
        try:
            _, logits, caches = runtime.prepare_ids(prefix)
            assert np.isfinite(logits).all()
            token = int(np.argmax(logits))
            assert token not in (runtime.cfg["bos_token_id"], runtime.cfg["eos_token_id"])
            selected.append(token)
            rows.append({
                **_state_commitment(salt, logits, caches),
                "position": runtime.position,
            })
            prefix.append(token)
        finally:
            runtime.close()
    return selected, rows


@pytest.mark.parametrize(
    ("family", "fault"),
    [("qwen2", None), ("qwen3", None),
     ("qwen2", "choice"), ("qwen2", "missing_feedback"), ("qwen2", "wrong_feedback"),
     ("qwen2", "stale_kv"), ("qwen2", "retirement")],
)
def test_cold_response_greedy_trajectory(tmp_path, monkeypatch, family, fault):
    salt = b"trajectory fixture audit salt!!!"
    prompt = [20, 21, 22, 23]
    compiled, remote = compiled_fixture(tmp_path, family, tie_word_embeddings=False)
    selected, expected_state = _cold_greedy_oracle(compiled, remote, prompt, salt)
    prefill = (0, tuple(_commit(salt, token) for token in prompt))
    first_selected, second_selected = (_commit(salt, token) for token in selected)
    wrong_token = next(token for token in (2, 3, 4) if token not in selected)
    wrong_selected = _commit(salt, wrong_token)
    assert selected[0] != selected[1], "fixture must distinguish feedback from pending output"
    path = tmp_path / "model"
    experiment = Experiment(
        "audit-trajectory",
        ClientOnlyCpu(Model.path(str(path), model_id="audit"),
                      quantization=SymmetricPerRow(causal_reduction="prefix_f32")),
        Deployment.local(root="local://audit"),
        ExecutionBudget(1, 16, 2),
    )
    executions, saved, retirements = [], [], []
    prefill_logits = None
    forward = SemanticDecoderRuntime._forward
    evict_response = RuntimeClient.evict_response
    finish_run_window = OTelStore.finish_run_window

    def observe_forward(runtime, ids, **kwargs):
        nonlocal prefill_logits
        position = runtime.position
        logits = forward(runtime, ids, **kwargs)
        executions.append((position, tuple(_commit(salt, int(token)) for token in ids)))
        if fault == "missing_feedback" and position == 0:
            prefill_logits = logits[-1]
        return logits

    def observe_eviction(client, response_id):
        state = client._transformer_conversations.get(response_id)
        if state is not None:
            saved.append((
                tuple(_commit(salt, token) for token in state.pending_token_ids),
                {"position": state.snapshot.position,
                 **_state_commitment(salt, state.next_logits, state.snapshot.caches)},
            ))
        evict_response(client, response_id)
        assert response_id not in client._transformer_conversations

    # Fail after taking the real sampler-window ownership out of circulation.
    def observe_retirement(store, run_id):
        metrics = finish_run_window(store, run_id)
        retirements.append(bool(metrics))
        if fault == "retirement":
            raise RuntimeError("injected benchmark retirement failure")
        return metrics

    monkeypatch.setattr(SemanticDecoderRuntime, "_forward", observe_forward)
    monkeypatch.setattr(RuntimeClient, "evict_response", observe_eviction)
    monkeypatch.setattr(OTelStore, "finish_run_window", observe_retirement)
    if fault == "choice":
        sample = MaskedTransformerClientRuntime.sample

        def wrong_choice(runtime, logits, **kwargs):
            token = sample(runtime, logits, **kwargs)
            return wrong_token if runtime.position == 5 else token

        monkeypatch.setattr(MaskedTransformerClientRuntime, "sample", wrong_choice)
    elif fault in {"missing_feedback", "wrong_feedback", "stale_kv"}:
        decode_step = SemanticDecoderRuntime.decode_step

        def faulty_step(runtime, token, caches, position):
            if fault == "missing_feedback":
                return prefill_logits, caches
            if fault == "wrong_feedback":
                token = wrong_token
            logits, caches = decode_step(runtime, token, caches, position)
            if fault == "stale_kv":
                caches[0].key[4] = caches[0].key[3]
            return logits, caches

        monkeypatch.setattr(SemanticDecoderRuntime, "decode_step", faulty_step)

    def run():
        return run_loopback_benchmark(
            model=str(path), model_id="audit", tiny=False, experiment=experiment,
            prompt={"kind": "token_ids", "ids": prompt}, max_output_tokens=2,
            warmups=0, repetitions=1, timeout_seconds=30, backend="native",
            local_dispatch=True, temperature=0, capture_output_digest=True, _cohort_salt=salt,
        )

    with response_state_audit(salt) as records:
        if fault in {"missing_feedback", "retirement"}:
            with pytest.raises(LoopbackBenchmarkError, match="owned dashboard operation failed"):
                run()
        else:
            report = run()
            assert report["checks"]["passed"]
            row, = report["runs"]
            assert row["status"] == "completed"
            assert row["tokens"]["authoritative"]
            assert (row["tokens"]["input_tokens"], row["tokens"]["output_tokens"]) == (4, 2)
            generation = row["generation"]
            assert set(generation) == {"response_status", "incomplete_details", "output_text_digest"}
            assert generation["response_status"] == "incomplete"
            assert generation["incomplete_details"] == {"reason": "max_output_tokens"}

    assert retirements == [True]
    record, = records
    first, second = record["selections"]
    assert not record["failed"]
    assert expected_state[0]["position"] == 4
    assert expected_state[1]["position"] == 5
    assert expected_state[0]["cache_lengths"] == [4, 4]
    assert expected_state[1]["cache_lengths"] == [5, 5]
    for row in (first, second):
        assert set(row) == expected_state[0].keys() | {"selected_token", "rng_before", "rng_after"}
        assert row["rng_before"] == row["rng_after"]
    assert first["selected_token"] == first_selected
    assert {key: first[key] for key in expected_state[0]} == expected_state[0]

    if fault == "missing_feedback":
        assert executions == [prefill]
        assert second == first
        assert saved == []
        return
    consumed = wrong_selected if fault == "wrong_feedback" else first_selected
    assert executions == [prefill, (4, (consumed,))]
    assert second["position"] == 5 and second["cache_lengths"] == [5, 5]
    assert second["checked_values"] == expected_state[1]["checked_values"]
    assert (second["logits_and_active_kv"] == expected_state[1]["logits_and_active_kv"]) is (
        fault not in {"wrong_feedback", "stale_kv"}
    )
    if fault != "wrong_feedback":
        expected_second = wrong_selected if fault == "choice" else second_selected
        assert second["selected_token"] == expected_second
    assert saved == [
        ((second["selected_token"],), {key: second[key] for key in expected_state[1]}),
    ]
