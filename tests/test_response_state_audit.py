"""The measured audit detects exact-state differences and retires instrumentation."""
import asyncio
from dataclasses import replace
import gc
import hashlib
import hmac
import json
from threading import Lock
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from pllm import Deployment, ExecutionBudget, Experiment, Model, lower_model
from pllm._benchmark_contract import TargetUnavailable
from pllm._benchmark_worker import Measurement
from pllm.metrics import BenchmarkTarget, Sampling, Scenario
from pllm.profiles import ClientOnlyCpu
from pllm.quantization import SymmetricPerRow
from pllm.runtime import benchmark_cli, benchmark_memory
from pllm.runtime.benchmark_cli import LoopbackBenchmarkError
from pllm.runtime.benchmark_response_audit import _array, _commit, response_state_audit
from pllm.runtime.benchmark_response_target import execute_response
from pllm.runtime.client import RuntimeClient, _TransformerConversationState
from pllm.runtime.dashboard import OTelStore
from pllm.runtime.loaders import load_hf_directory
from pllm.runtime.model_binding import compile_runtime_model
from pllm.runtime.semantic_executor import SemanticDecoderRuntime
from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
from pllm.runtime.transformer_client import ClientBundle, LayerCache, MaskedTransformerClientRuntime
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


@pytest.mark.parametrize("fault", [
    None, "eos", "grow_key", "grow_value", "grow_both", "disjoint_spare",
    "missing_layer", "extra_layer", "duplicate_layer", "wrong_heads",
    "wrong_width", "wrong_rank", "wrong_dtype", "wrong_at_sample", "saved_prompt",
    "reordered_prompt", "stale_at_sample", "changed_before_decode",
    "changed_key_prefix", "changed_value_prefix", "changed_snapshot",
    "nan_key", "inf_value", "alias_between_layers", "alias_at_sample", "alias_snapshot",
    "nonfinal_nan_logits", "integer_logits", "complex_logits", "list_logits",
    "nonfinite_sample_logits", "nonfinite_saved_logits", "nonfinite_saved_kv",
])
def test_cold_audit_binds_declared_kv_and_forwarded_prompt(monkeypatch, fault):
    """Drive the real audit, sampler, snapshot and eviction hooks with synthetic state."""
    salt = b"x" * 32
    prompt = [3, 1, 4]
    geometry = [(2, 4), (2, 4) if fault == "duplicate_layer" else (1, 8)]
    runtime = object.__new__(SemanticDecoderRuntime)
    runtime.cfg = {"vocab_size": 5, "eos_token_id": 0, "num_attention_heads": 4,
                   "num_key_value_heads": 2, "head_dim": 4}
    runtime._graphs = {
        "prefill": {"query_sequence": 6},
        "decode": {
            "maximum_key_sequence": 8,
            "state_inputs": [
                {"layer": layer, "kind": kind, "shape": [1, heads, 7, width]}
                for layer, (heads, width) in enumerate(geometry)
                for kind in ("key", "value")
            ],
        },
    }
    runtime.layers = len(geometry)
    runtime.position = 0
    runtime.caches = []
    runtime.shared_kv = {}
    runtime.rng = np.random.default_rng()
    runtime.bundle = SimpleNamespace(privacy={})
    runtime._boundary = None
    client = SimpleNamespace(
        cache={}, histories={}, message_histories={}, _transformer_conversations={},
        _transformer_conversation_lock=Lock(), _response_cache_lock=Lock(),
        _decode_pending_responses=set(), _decode_terminal_responses=set(),
        _response_cache_order=[],
    )

    grow_key = fault in ("grow_key", "grow_both")
    grow_value = fault in ("grow_value", "grow_both")
    forwarded_positions = []

    def forward(runtime, ids, *, final_logits_only=False):
        position = runtime.position
        forwarded_positions.append(position)
        first = position == 0
        runtime.position += ids.size
        if first:
            for layer, (heads, width) in enumerate(geometry):
                key_capacity = runtime.position if layer == 0 and grow_key else 8
                value_capacity = runtime.position if layer == 1 and grow_value else 8
                key = np.full((key_capacity, heads, width), -1, dtype=np.float32)
                value = np.full((value_capacity, heads, width), -2, dtype=np.float32)
                if fault == "disjoint_spare":
                    backing = np.empty((*key.shape, 2), dtype=np.float32)
                    key, value = backing[..., 0], backing[..., 1]
                    key.fill(np.nan)
                    value.fill(np.inf)
                runtime.caches.append(LayerCache(key, value, position))
        for layer, cache in enumerate(runtime.caches):
            for kind in ("key", "value"):
                array = getattr(cache, kind)
                if array.shape[0] < runtime.position:
                    # Repack only the backing that needs growth, with different
                    # strides and different inactive bytes.
                    grown = np.full((9, array.shape[1], 2 * array.shape[2]), -3, dtype=np.float32)
                    grown = grown[..., ::2]
                    grown[:position] = array[:position]
                    setattr(cache, kind, grown)
                    array = grown
                rows = np.arange(position, runtime.position, dtype=np.float32)
                offset = 10 * layer + (100 if kind == "value" else 0)
                if layer == 0 and fault in ("alias_at_sample", "alias_snapshot"):
                    offset = 0  # Aliasing changes ownership but preserves the commitment bytes.
                array[position:runtime.position] = rows[:, None, None] + offset
            cache.length = runtime.position
        if not first:
            # A self-consistent snapshot and a mutated live layer count cannot
            # substitute for the bound graph's declaration of all cache owners.
            if fault == "missing_layer":
                runtime.caches.pop()
                runtime.layers -= 1
            elif fault == "extra_layer":
                runtime.caches.append(runtime.caches[-1])
                runtime.layers += 1
            elif fault == "duplicate_layer":
                runtime.caches[1] = runtime.caches[0]
            elif fault == "wrong_heads":
                runtime.caches[1].key = runtime.caches[1].key.reshape(8, 2, 4)
            elif fault == "wrong_width":
                runtime.caches[1].value = runtime.caches[1].value[:, :, :4]
            elif fault == "wrong_rank":
                runtime.caches[0].value = runtime.caches[0].value[..., None]
            elif fault == "wrong_dtype":
                runtime.caches[0].key = runtime.caches[0].key.astype(np.float64)
            elif fault == "changed_key_prefix":
                runtime.caches[0].key[0] = runtime.caches[0].key[1]
            elif fault == "changed_value_prefix":
                runtime.caches[1].value[2] = runtime.caches[1].value[0]
            elif fault == "nan_key":
                runtime.caches[0].key[position, 0, 0] = np.nan
            elif fault == "inf_value":
                runtime.caches[1].value[position, 0, 0] = -np.inf
        if first and fault == "alias_between_layers":
            runtime.caches[1].value = runtime.caches[0].key.reshape(8, 1, 8)
        selected = 0 if fault == "eos" else 3
        logits = np.zeros((1 if final_logits_only else ids.size, 5), dtype=np.float32)
        logits[:, 2 if first else selected] = 1
        if first and fault == "nonfinal_nan_logits":
            logits[0, 0] = np.nan
        if not first and fault == "integer_logits":
            return logits.astype(np.int32)
        if not first and fault == "complex_logits":
            return logits.astype(np.complex64)
        if not first and fault == "list_logits":
            return logits.tolist()
        return logits

    monkeypatch.setattr(SemanticDecoderRuntime, "_forward", forward)
    expected_rows = []

    def run():
        logits = runtime._forward(np.asarray(prompt, dtype=np.int64),
                                  final_logits_only=fault != "nonfinal_nan_logits")[-1]
        expected_rows.append(_state_commitment(salt, logits, runtime.caches))
        first = runtime.sample(logits)
        if fault == "changed_before_decode":
            runtime.caches[1].value[0] = runtime.caches[1].value[1]
        key, value = runtime.caches[0].key, runtime.caches[1].value
        logits = runtime._forward(np.asarray([first], dtype=np.int64))[-1]
        assert (runtime.caches[0].key is not key) == grow_key
        assert (runtime.caches[1].value is not value) == grow_value
        if fault == "wrong_at_sample":
            runtime.caches[0].value = runtime.caches[0].value[:, :1]
        elif fault == "stale_at_sample":
            runtime.caches[1].value[3] = runtime.caches[1].value[2]
        elif fault == "alias_at_sample":
            runtime.caches[0].value = runtime.caches[0].key.view()
        elif fault == "nonfinite_sample_logits":
            logits[0] = np.nan
        expected_rows.append(_state_commitment(salt, logits, runtime.caches))
        final = runtime.sample(logits)
        emitted, pending = ([first], []) if fault == "eos" else ([first, final], [final])
        saved_ids = [*prompt, *emitted]
        if fault == "saved_prompt":
            saved_ids[1] = 0
        if fault == "reordered_prompt":
            saved_ids[0], saved_ids[1] = saved_ids[1], saved_ids[0]
        snapshot = MaskedTransformerClientRuntime.snapshot(runtime)
        if fault == "changed_snapshot":
            snapshot.caches[0].key[3] = snapshot.caches[0].key[2]
        elif fault == "alias_snapshot":
            snapshot.caches[0].value = snapshot.caches[0].key.view()
        elif fault == "nonfinite_saved_kv":
            snapshot.caches[0].value[3, 0, 0] = np.inf
        elif fault == "nonfinite_saved_logits":
            logits[0] = -np.inf
        client._transformer_conversations["response"] = _TransformerConversationState(
            "fixture", "fixture", saved_ids, "", snapshot, logits.copy(), pending,
        )
        RuntimeClient.evict_response(client, "response")
        generation = {"response_status": "completed" if fault == "eos" else "incomplete"}
        if fault != "eos":
            generation["incomplete_details"] = {"reason": "max_output_tokens"}
        return {"checks": {"passed": True}, "runs": [{
            "status": "completed", "generation": generation,
            "tokens": {"authoritative": True, "input_tokens": len(prompt), "output_tokens": len(emitted)},
        }]}

    with response_state_audit(salt) as records:
        if fault not in (None, "eos", "grow_key", "grow_value", "grow_both", "disjoint_spare"):
            with pytest.raises(TargetUnavailable, match="^response_state_audit_incomplete$") as failure:
                records._run_cold_response(salt, 2, run)
            assert failure.value.status == "failed" and failure.value.details == {}
            if fault in {"alias_between_layers", "nonfinal_nan_logits"}:
                assert not records
                assert forwarded_positions == [0]
            else:
                retired_faults = {"saved_prompt", "reordered_prompt", "changed_snapshot",
                                  "alias_snapshot", "nonfinite_saved_logits", "nonfinite_saved_kv"}
                assert len(records[0]["selections"]) == (2 if fault in retired_faults else 1)
                assert forwarded_positions == ([0] if fault == "changed_before_decode" else [0, 3])
        else:
            records._run_cold_response(salt, 2, run)
            first, final = records[0]["selections"]
            assert forwarded_positions == [0, 3]
            assert first["cache_lengths"] == [3, 3] and final["cache_lengths"] == [4, 4]
            assert final["checked_values"] == 5 + 2 * 4 * (2 * 4 + 1 * 8)
            for row, expected in zip((first, final), expected_rows, strict=True):
                assert {key: row[key] for key in expected} == expected
            assert set(records[0]) == {
                "sampler_seed", "temperature", "numeric_body_fingerprint",
                "cryptographic_randomness_frozen", "selections", "failed",
            }
    assert not client._transformer_conversations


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
     ("qwen2", "extra_feedback"), ("qwen2", "position"), ("qwen2", "cache_length"),
     ("qwen2", "final_replay"), ("qwen2", "wrong_pending"), ("qwen2", "retirement"),
     ("qwen2", "missing_eviction"), ("qwen2", "report_status"),
     ("qwen2", "stale_logits"), ("qwen2", "saved_logits"), ("qwen2", "saved_kv"),
     ("qwen2", "saved_prior_id"), ("qwen2", "saved_final_id"),
     ("qwen2", "stale_kv"), ("qwen2", "post_commit_stale_kv"), ("qwen2", "eos_bos_tie"),
     ("qwen2", "nonfinite_append"), ("qwen2", "integer_forward_logits")],
)
def test_cold_response_greedy_trajectory(tmp_path, monkeypatch, family, fault):
    # Generated kilobyte-scale weights: keep the live byte budgets, but make
    # the host pressure label deterministic for this trajectory regression.
    host_memory = benchmark_memory.host_memory

    def test_host_memory():
        host = host_memory()
        return replace(host, pressure="normal") if host.pressure == "warning" else host

    monkeypatch.setattr(benchmark_memory, "host_memory", test_host_memory)
    salt = b"trajectory fixture audit salt!!!"
    prompt = [20, 21, 22, 23]
    compiled, remote = compiled_fixture(tmp_path, family, tie_word_embeddings=False)
    selected, expected_state = _cold_greedy_oracle(compiled, remote, prompt, salt)
    first_selected, second_selected = (_commit(salt, token) for token in selected)
    wrong_token = next(token for token in (2, 3, 4) if token not in selected)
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
        if position and fault == "stale_kv":
            runtime.caches[0].key[position] = runtime.caches[0].key[position - 1]
        if position and fault == "nonfinite_append":
            runtime.caches[0].value[position, 0, 0] = np.nan
        if position and fault == "integer_forward_logits":
            return logits.astype(np.int32)
        if fault in {"missing_feedback", "stale_logits"} and position == 0:
            prefill_logits = logits[-1]
        if fault == "eos_bos_tie":
            logits[-1].fill(-1)
            eos = int(runtime.cfg["eos_token_id"])
            bos = int(runtime.cfg["bos_token_id"])
            logits[-1, eos] = 1
            if runtime.position == len(prompt):
                assert bos < eos
                logits[-1, bos] = 1
        return logits

    def observe_eviction(client, response_id):
        state = client._transformer_conversations.get(response_id)
        if state is not None:
            if fault == "wrong_pending":
                state.pending_token_ids[:] = [wrong_token]
            if fault == "saved_logits":
                state.next_logits.view(np.uint32).flat[0] ^= 1
            if fault == "saved_kv":
                state.snapshot.caches[0].value.view(np.uint32).flat[0] ^= 1
            if fault in {"saved_prior_id", "saved_final_id"}:
                state.token_ids[-2 if fault == "saved_prior_id" else -1] = wrong_token
            saved.append((
                tuple(_commit(salt, token) for token in state.token_ids[len(prompt):]),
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
    elif fault in {"missing_feedback", "stale_logits", "wrong_feedback", "extra_feedback",
                   "position", "cache_length", "post_commit_stale_kv"}:
        decode_step = SemanticDecoderRuntime.decode_step

        def faulty_step(runtime, token, caches, position):
            if fault == "missing_feedback":
                return prefill_logits, caches
            if fault == "wrong_feedback":
                token = wrong_token
            logits, caches = decode_step(runtime, token, caches, position)
            if fault == "stale_logits":
                assert runtime.position == len(prompt) + 1
                assert not np.array_equal(logits, prefill_logits)
                return prefill_logits, caches
            if fault == "extra_feedback":
                return decode_step(runtime, token, caches, position + 1)
            if fault == "position":
                runtime.position += 1
            if fault == "cache_length":
                caches[0].length -= 1
            if fault == "post_commit_stale_kv":
                caches[0].key[4] = caches[0].key[3]
            return logits, caches

        monkeypatch.setattr(SemanticDecoderRuntime, "decode_step", faulty_step)
    elif fault == "final_replay":
        snapshot = SemanticDecoderRuntime.snapshot_for_response

        def replay_pending(runtime, response_id):
            runtime.decode_step(selected[1], runtime.caches, runtime.position)
            return snapshot(runtime, response_id)

        monkeypatch.setattr(SemanticDecoderRuntime, "snapshot_for_response", replay_pending)
    elif fault == "missing_eviction":
        monkeypatch.setattr(RuntimeClient, "evict_response", lambda *_: None)
    elif fault == "report_status":
        loopback = benchmark_cli.run_loopback_benchmark

        def wrong_status(**kwargs):
            report = loopback(**kwargs)
            row, = report["runs"]
            row["tokens"]["output_tokens"] -= 1
            row["generation"]["response_status"] = "completed"
            return report

        monkeypatch.setattr(benchmark_cli, "run_loopback_benchmark", wrong_status)

    target = BenchmarkTarget.response(experiment, scenario=Scenario.cold(max_output_tokens=2),
                                      state_audit=True, local_dispatch=True)
    measured = Measurement(dict(sampling=Sampling(processes=1, timeout_seconds=60, memory_bytes=2 << 30).to_spec(),
                                salt=salt.hex(), directory=str(tmp_path),
                                inputs={"prompt": {"kind": "token_ids", "ids": prompt}}))
    prefill = (0, tuple(_commit(salt, token) for token in prompt))
    decoded = (len(prompt), (first_selected,))
    if fault not in {None, "stale_kv", "eos_bos_tie"}:
        with pytest.raises((LoopbackBenchmarkError, TargetUnavailable),
                           match="owned dashboard operation failed|response_state_audit_incomplete"):
            execute_response(target.to_spec()["parameters"], measured)
        assert measured.oracle["outcome"] == "not_run"
        assert measured.comparison["output_digest"] is None
        assert "response_state_audit" not in measured.details and "report" not in measured.details
        assert measured.samples == []
        assert len(retirements) == 1
        if fault in {"stale_logits", "post_commit_stale_kv", "nonfinite_append", "integer_forward_logits"}:
            assert executions == [prefill, decoded]
            assert saved == []
        if fault in {"saved_logits", "saved_kv", "saved_prior_id", "saved_final_id", "wrong_pending"}:
            assert executions == [prefill, decoded]
            assert len(saved) == 1
        return

    execute_response(target.to_spec()["parameters"], measured)
    assert measured.oracle["outcome"] == "passed"
    report = measured.details["report"]
    assert report["checks"]["passed"]
    row, = report["runs"]
    assert row["status"] == "completed" and row["tokens"]["authoritative"]
    assert row["tokens"]["input_tokens"] == len(prompt)
    generation = row["generation"]

    assert retirements == [True]
    record, = measured.details["response_state_audit"]["bindings"]
    first, second = record["selections"]
    assert not record["failed"]
    assert expected_state[0]["position"] == 4
    assert expected_state[1]["position"] == 5
    assert expected_state[0]["cache_lengths"] == [4, 4]
    assert expected_state[1]["cache_lengths"] == [5, 5]
    for row in (first, second):
        assert set(row) == expected_state[0].keys() | {"selected_token", "rng_before", "rng_after"}
        assert row["rng_before"] == row["rng_after"]
    if fault == "eos_bos_tie":
        assert set(generation) == {"response_status", "output_text_digest"}
        assert generation["response_status"] == "completed"
        assert report["runs"][0]["tokens"]["output_tokens"] == 1
        cfg = compiled._bundle.cfg
        assert first["selected_token"] == _commit(salt, int(cfg["bos_token_id"]))
        assert second["selected_token"] == _commit(salt, int(cfg["eos_token_id"]))
        assert executions == [prefill, (len(prompt), (first["selected_token"],))]
        assert saved == [
            ((first["selected_token"],), (), {key: second[key] for key in expected_state[1]}),
        ]
        return
    assert set(generation) == {"response_status", "incomplete_details", "output_text_digest"}
    assert generation["response_status"] == "incomplete"
    assert generation["incomplete_details"] == {"reason": "max_output_tokens"}
    assert report["runs"][0]["tokens"]["output_tokens"] == 2
    assert first["selected_token"] == first_selected
    assert {key: first[key] for key in expected_state[0]} == expected_state[0]
    assert second["selected_token"] == second_selected
    assert second["position"] == 5 and second["cache_lengths"] == [5, 5]
    assert second["checked_values"] == expected_state[1]["checked_values"]
    assert executions == [prefill, decoded]
    assert saved == [
        ((first_selected, second_selected), (second_selected,),
         {key: second[key] for key in expected_state[1]}),
    ]
    # Continuity cannot prove correctness of a newly appended row already stale
    # at the forward boundary; the independent full-prefix replay catches it.
    assert (second["logits_and_active_kv"] == expected_state[1]["logits_and_active_kv"]) is (fault != "stale_kv")
