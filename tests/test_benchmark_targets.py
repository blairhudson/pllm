from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pllm
from pllm._benchmark_worker import Measurement
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, benchmark_suite
from pllm.profiles import MaskedLinearCpu
from pllm.runtime.benchmark_targets import execute_target


@pytest.fixture
def experiment(tmp_path):
    return pllm.Experiment("targets", MaskedLinearCpu(pllm.Model.tiny()),
        pllm.Deployment.local(root=str(tmp_path / "roles")), pllm.ExecutionBudget(2, 128, 2))


@pytest.fixture
def resource_scope():
    from types import SimpleNamespace
    from pllm._benchmark_contract import BenchmarkResourcePolicy, RESOURCE_AVAILABILITY
    from pllm.runtime import benchmark_resources, host_swap

    policy = BenchmarkResourcePolicy(0, 0, 1 << 30, 0, 0.1, RESOURCE_AVAILABILITY)
    page = 16384
    row = dict(schema="pllm.host_swap_observation.v1", abi=host_swap.ABI,
        counter_source=host_swap.COUNTER_SOURCE, page_size_source=host_swap.PAGE_SOURCE,
        available_estimate_source=RESOURCE_AVAILABILITY, free_source=host_swap.FREE_SOURCE,
        headroom_metric="available_estimate_bytes", page_bytes=page,
        free_count_including_speculative=100000, inactive_count=10000, speculative_count=0,
        free_bytes=100000 * page, available_estimate_bytes=110000 * page,
        physical_total_bytes=200000 * page, swap_used_bytes=0, swapout_pages=0,
        swapout_bytes=0, pageout_bytes_diagnostic=0, pressure="normal")
    return benchmark_resources.ExecutionResourceScope(policy, snapshot=row.copy,
        process_factory=lambda pid: SimpleNamespace(create_time=lambda: 1.0,
            memory_info=lambda: SimpleNamespace(rss=0)))


def measurement(tmp_path, *, inputs=None):
    return Measurement(dict(sampling=Sampling(processes=1).to_spec(), salt="ab" * 32,
                            inputs=inputs or {}, directory=str(tmp_path)))


@pytest.mark.parametrize("digits", [4, 8])
@pytest.mark.parametrize("bits", [16, 24, 32])
def test_digit_gemm_extremes_carries_and_partial_sum_bound(bits, digits):
    from pllm.runtime.benchmark_digit_gemm import DigitGEMM
    # Cross the worst-case block boundary, with -128 and maximal unsigned values.
    width = ((1 << 24) - 1) // (128 * (1 << (digits - 1))) + 1
    weights = np.stack([np.full(width, -128, np.int8), np.full(width, 127, np.int8),
                        np.resize(np.array([-128, 127, 0], np.int8), width)])
    row = np.resize(np.array([0, 1, (1 << bits) - 1, (1 << (bits - 1)), 127, 128], np.uint32), width)
    values = np.stack([row, np.full(width, (1 << bits) - 1, np.uint32)])
    expected = (values.astype(np.int64) @ weights.astype(np.int64).T) % (1 << bits)
    actual = DigitGEMM(weights, digit_bits=digits).modular(values, 1 << bits)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind,options", [
    ("geometry", {}), ("preparation", {}), ("preparation", {"chunk_rows": 3}),
    ("preparation", {"output_columns": 0}), ("preparation", {"output_columns": 3}),
    ("preparation", {"kernel": "digit4"}), ("preparation", {"kernel": "digit8", "chunk_rows": 3}),
    ("preparation", {"storage": "paged"}), ("stage", {}),
    ("artifacts", {"storage": "shared"}), ("artifacts", {"storage": "copied", "operation": "bind"}),
    ("artifacts", {"weights": "checkpoint"}),
    ("state", {}), ("state", {"storage": "sealed_local"}),
    ("state", {"storage": "sealed_local", "operation": "attention"}),
    ("state", {"storage": "sealed_local", "operation": "restart"}),
    ("state", {"storage": "sealed_stream"}),
    ("state", {"storage": "sealed_stream", "operation": "attention"}),
    ("state", {"storage": "sealed_stream", "operation": "restart"}),
    ("projection", {"construction": "layer_kv", "parameters": {"fixed_bytes": 1024, "live_layers": 1}}),
    ("projection", {"construction": "restart", "parameters": {"bootstrap_bytes": 1000, "publication_bytes": 100,
                    "control_bytes": 100, "resumed_bytes": 5, "resumptions": 200}}),
])
def test_targets_use_bounded_real_primitives(experiment, tmp_path, kind, options):
    m = measurement(tmp_path)
    execute_target(getattr(BenchmarkTarget, kind)(experiment, **options), m)
    assert m.admission["admitted"]
    assert m.oracle["outcome"] == "passed"
    assert m.oracle["checked_values"] > 0
    assert len(m.samples) == 1
    assert m.details["timings"]["cpu_seconds"][0] >= 0


def test_sealed_state_binding_corruption_rollback_and_failure(tmp_path):
    from pllm.runtime.benchmark_state_targets import SealedStateFixture
    layout = [{"layer": 0, "kind": "key", "shape": [1, 1, 2, 4]}]
    key = b"x" * 32
    store = SealedStateFixture(tmp_path, key, "binding", layout)
    value = np.arange(8, dtype=np.float32).reshape(1, 1, 2, 4)
    old = store.commit([value], 0)
    with pytest.raises(ValueError, match="injected"):
        store.commit([value + 1], 1, fail_after=0)
    np.testing.assert_array_equal(next(store.read(old)), value)
    new = store.commit([value + 1], 1)
    with pytest.raises(ValueError):
        list(store.read({**new, "revision": 0}))
    with pytest.raises(ValueError):
        list(SealedStateFixture(tmp_path, key, "other-binding", layout).read(new))
    path = tmp_path / "1" / "0"
    sealed = bytearray(path.read_bytes())
    sealed[-1] ^= 1
    path.write_bytes(sealed)
    with pytest.raises(ValueError):
        list(store.read(new))
    assert not list(tmp_path.glob("pending-*"))


def test_native_wide_stage_selects_wrap32(experiment, tmp_path):
    from pllm.sources import _tiny_model_config
    config = {**_tiny_model_config(), "intermediate_size": 4096}
    m = measurement(tmp_path)
    execute_target(BenchmarkTarget.preparation(experiment, role="mlp_down", config=config), m)
    assert m.details["ring"]["wire_bits"] == 32
    assert m.oracle["outcome"] == "passed"


def test_pipeline_aliases_survive_target_serialization(experiment):
    from pllm.preparation import PreparedInventory
    from pllm.state import ClientPrefixReuse
    experiment = experiment.with_params(pipeline=experiment.pipeline.with_params(
        inventory=PreparedInventory(refill="on-demand"),
        cache=ClientPrefixReuse(max_bytes=1 << 20, fixed_input_tokens=128)))
    target = BenchmarkTarget.from_spec(BenchmarkTarget.response(experiment).to_spec())
    alias = target.with_params(pipeline__inventory__stage_window=4)
    explicit = target.with_params(pipeline__components__inventory__stage_window=4)
    assert alias.digest == explicit.digest
    stripped = alias.with_params(pipeline__cache=None)
    assert "cache" not in stripped.to_spec()["parameters"]["model"]["experiment"]["pipeline"]["components"]
    with pytest.raises(ValueError, match="duplicate"):
        target.with_params(pipeline__cache=None, pipeline__components__cache=None)
    with pytest.raises(ValueError, match="overlapping"):
        target.with_params(pipeline__cache=None, pipeline__cache__max_bytes=2 << 20)


def test_isolated_suite_parity_negative_results_and_private_input_redaction(experiment, tmp_path):
    suite = BenchmarkSuite((
        BenchmarkCase("native", BenchmarkTarget.preparation(experiment)),
        BenchmarkCase("digit", BenchmarkTarget.preparation(experiment, kernel="digit4")),
        BenchmarkCase("unsupported", BenchmarkTarget.stage(experiment, execution="transport")),
    ), Sampling(processes=1))
    result = benchmark_suite(suite, output=tmp_path / "evidence.json")
    assert [r.to_dict()["status"] for r in result.results] == ["completed", "completed", "unsupported"]
    assert result.compare("native", "digit", "target.cpu")["status"] == "comparable"
    assert result.compare("native", "unsupported", "target.cpu")["status"] == "unranked"
    from pllm.metrics import BenchmarkRun
    assert BenchmarkRun.load(tmp_path / "evidence.json").digest == result.digest
    private = "never-archive-this-private-value"
    failed = benchmark_suite(BenchmarkSuite((suite.cases[0],), Sampling(processes=1)),
                             inputs={"native": {"private": private}})
    assert private not in json.dumps(failed.to_dict())
    assert failed.results[0].to_dict()["status"] == "unsupported"


@pytest.mark.integration
def test_response_target_uses_existing_roles_and_seven_scoped_metrics(experiment, tmp_path):
    from pllm.metrics import Scenario
    m = measurement(tmp_path, inputs={"prompt": "Hi"})
    m.sampling = Sampling(processes=1, memory_bytes=2 << 30)
    execute_target(BenchmarkTarget.response(experiment, scenario=Scenario.repeat(max_output_tokens=2)), m)
    assert m.oracle["outcome"] == "passed"
    from pllm.runtime.benchmark_response_target import SERVING_METRICS
    metrics = {v["id"]: v for v in m.metrics}
    assert set(SERVING_METRICS) <= set(metrics)
    assert metrics["network.all_link_stream_bytes"]["value"] is None
    assert metrics["network.covered_body_bytes"]["value"] > 0
    assert len(m.details["report"]["runs"]) == 2


@pytest.mark.integration
def test_clipped_softmax_executes_in_protected_prefill_and_decode(experiment, tmp_path, monkeypatch):
    from pllm.metrics import Scenario
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime import semantic_executor

    rows = []
    original = semantic_executor.clipped_exp5_softmax

    def record_scores(scores):
        rows.append(scores.shape[-2])
        return original(scores)

    monkeypatch.setattr(semantic_executor, "clipped_exp5_softmax", record_scores)
    experiment = experiment.with_params(
        pipeline__quantization=SymmetricPerRow(attention_softmax="clipped_exp5_f32"),
    )
    m = measurement(tmp_path, inputs={"prompt": "Hi"})
    m.sampling = Sampling(processes=1, memory_bytes=2 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert any(count > 1 for count in rows)
    assert 1 in rows
    assert m.details["report"]["checks"]["no_online_preparation_requests"]


def test_encrypted_attention_rejects_context_beyond_its_compiled_bound(tmp_path):
    from pllm.profiles import MaskedLinearCpu
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    config = (source / "config.json").read_bytes()
    model = pllm.Model.path(str(source))
    plan = pllm.lower_model(config, batch=1, max_input_tokens=8, max_new_tokens=2)
    composition = MaskedLinearCpu(
        model, quantization=SymmetricPerRow(attention_softmax="ckks_square_normalize"),
    )
    assert plan.runtime_schedule(MaskedLinearCpu(model)) is not None
    with pytest.raises(ValueError, match="at most eight keys"):
        plan.runtime_schedule(composition)


@pytest.mark.integration
@pytest.mark.he
@pytest.mark.parametrize("method", ["bfv_affine_reciprocal", "ckks_repeated_squaring", "ckks_square_normalize"])
def test_encrypted_attention_executes_in_protected_prefill_and_decode(experiment, tmp_path, monkeypatch, method):
    import os

    from pllm.metrics import Scenario
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime import ckks_provider, encrypted_attention
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    pytest.importorskip("_sealapi_cpp")
    phases = []
    sessions = []
    original = encrypted_attention.normalize_first_head
    open_session = ckks_provider.open_session

    def check_session(*args, **kwargs):
        client, provider = open_session(*args, **kwargs)
        assert provider.process.pid != os.getpid()
        sessions.append((client, provider))
        return client, provider

    def check_head(scores, probabilities, selected, binding):
        assert selected == method
        assert len(binding) == 32
        ordinary = probabilities.copy()
        original(scores, probabilities, selected, binding)
        np.testing.assert_array_equal(probabilities[:, 1:], ordinary[:, 1:])
        np.testing.assert_array_equal(probabilities[0, 0][np.isneginf(scores[0, 0])], 0)
        assert np.isfinite(probabilities).all()
        phases.append(scores.shape[-2:])

    monkeypatch.setattr(encrypted_attention, "normalize_first_head", check_head)
    monkeypatch.setattr(ckks_provider, "open_session", check_session)
    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    experiment = experiment.with_params(
        budget=pllm.ExecutionBudget(1, 4, 2),
        pipeline__model=pllm.Model.path(str(source)),
        pipeline__quantization=SymmetricPerRow(attention_softmax=method),
    )
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [20, 21, 22, 23]}})
    m.sampling = Sampling(processes=1, memory_bytes=4 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert len(phases) == 2
    prefill, decode = phases
    assert prefill[0] == prefill[1] > 1
    assert decode == (1, prefill[1] + 1)
    if method.startswith("ckks_"):
        assert len(sessions) == 2
        assert all(client.decryptor is None and provider.process.returncode == 0
                   and provider.setup_bytes and provider.request_bytes and provider.reply_bytes
                   for client, provider in sessions)
    else:
        assert not sessions
    checks = m.details["report"]["checks"]
    assert checks["no_online_preparation_requests"]
    assert checks["no_plaintext_token_ids_sent"]


def test_interleaved_ckks_rejects_context_and_slice_outside_compiled_bounds(tmp_path):
    from pllm.profiles import MaskedLinearCpu
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
    from pllm.state import ClientLocalKv

    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    config = (source / "config.json").read_bytes()
    model = pllm.Model.path(str(source))
    state = ClientLocalKv(interleaved_ckks={"query_heads": [0, 1], "feature_start": 0})
    plan = pllm.lower_model(config, batch=1, max_input_tokens=4, max_new_tokens=2)
    with pytest.raises(ValueError, match="cannot enter full-KV continuation"):
        plan.continuation_schedule(MaskedLinearCpu(model, state=state))
    for input_tokens, start in [(5, 0), (4, 7)]:
        plan = pllm.lower_model(config, batch=1, max_input_tokens=input_tokens, max_new_tokens=2)
        composition = MaskedLinearCpu(
            model, state=ClientLocalKv(interleaved_ckks={"query_heads": [0, 1], "feature_start": start}),
        )
        assert plan.runtime_schedule(MaskedLinearCpu(model)) is not None
        with pytest.raises(ValueError, match="dense FP32 attention slice with at most five keys"):
            plan.runtime_schedule(composition)


@pytest.mark.integration
@pytest.mark.he
def test_interleaved_ckks_carries_state_through_protected_prefill_and_decode(experiment, tmp_path, monkeypatch):
    import os

    from pllm.metrics import Scenario
    from pllm.runtime.ckks_interleaved_cache import ClientInterleavedAttention
    from pllm.runtime.ckks_provider import Connection
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
    from pllm.state import ClientLocalKv

    pytest.importorskip("_sealapi_cpp")
    phases = []
    owners = []
    original = ClientInterleavedAttention.replace_final_row
    exchange = Connection.exchange

    def check_exchange(provider, operation, payload, **header):
        reply = exchange(provider, operation, payload, **header)
        if operation == "evaluate":
            assert provider.process.pid != os.getpid()
            phases.append((provider.process, reply.header["active"], reply.header["ciphertext_counts"]))
        return reply

    def check_replacement(owner, queries, keys, values, output, **kwargs):
        ordinary = output.copy()
        original(owner, queries, keys, values, output, **kwargs)
        unchanged = np.ones(output.shape, dtype=bool)
        unchanged[0, [0, 1], -1, :2] = False
        np.testing.assert_array_equal(output[unchanged], ordinary[unchanged])
        assert np.isfinite(output).all()
        owners.append(owner)

    monkeypatch.setattr(Connection, "exchange", check_exchange)
    monkeypatch.setattr(ClientInterleavedAttention, "replace_final_row", check_replacement)
    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    experiment = experiment.with_params(
        budget=pllm.ExecutionBudget(1, 4, 2),
        pipeline__model=pllm.Model.path(str(source)),
        pipeline__state=ClientLocalKv(interleaved_ckks={"query_heads": [0, 1], "feature_start": 0}),
    )
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [20, 21, 22, 23]}})
    m.sampling = Sampling(processes=1, memory_bytes=4 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert len(phases) == 2
    process = phases[0][0]
    assert phases == [(process, 4, {"key": 2, "value": 2}), (process, 5, {"key": 3, "value": 4})]
    assert process.returncode == 0
    assert len(owners) == 2 and owners[0] is owners[1]
    assert owners[0]._owners is None
    checks = m.details["report"]["checks"]
    assert checks["no_online_preparation_requests"]
    assert checks["no_plaintext_prompt_bytes_sent"]
    assert checks["no_plaintext_token_ids_sent"]


def test_repacked_bfv_embedding_rejects_more_than_eight_prefill_rows(tmp_path):
    from pllm.profiles import MaskedLinearCpu
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    model = pllm.Model.path(str(source))
    composition = MaskedLinearCpu(model, quantization=SymmetricPerRow(embedding_lookup="bfv_pack_lwes"))
    plan = pllm.lower_model((source / "config.json").read_bytes(), batch=1, max_input_tokens=9, max_new_tokens=2)
    assert plan.runtime_schedule(MaskedLinearCpu(model)) is not None
    with pytest.raises(ValueError, match="at most eight rows"):
        plan.runtime_schedule(composition)


@pytest.mark.integration
@pytest.mark.he
def test_repacked_bfv_embedding_executes_in_protected_prefill_and_decode(experiment, tmp_path, monkeypatch):
    from pllm.metrics import Scenario
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime.packed_embedding import client_repacked_rows
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    pytest.importorskip("_sealapi_cpp")
    phases = []

    def check_rows(ids, vocabulary, width, gather, *, binding):
        recovered = client_repacked_rows(ids, vocabulary, width, gather, binding=binding)
        np.testing.assert_array_equal(recovered, gather(ids))
        phases.append(ids.size)
        return recovered

    monkeypatch.setattr("pllm.runtime.packed_embedding.client_repacked_rows", check_rows)
    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    experiment = experiment.with_params(
        budget=pllm.ExecutionBudget(1, 4, 2),
        pipeline__model=pllm.Model.path(str(source)),
        pipeline__quantization=SymmetricPerRow(embedding_lookup="bfv_pack_lwes"),
    )
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [20, 21, 22, 23]}})
    m.sampling = Sampling(processes=1, memory_bytes=4 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert phases == [4, 1]
    checks = m.details["report"]["checks"]
    assert checks["no_online_preparation_requests"]
    assert checks["no_plaintext_prompt_bytes_sent"]
    assert checks["no_plaintext_token_ids_sent"]


def test_coded_reference_rejects_unsupported_stage_geometry(tmp_path):
    from pllm.profiles import MaskedLinearCpu
    from pllm.roles import ClientLinearRoles
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint", hidden_size=32)
    model = pllm.Model.path(str(source))
    plan = pllm.lower_model((source / "config.json").read_bytes(), batch=1, max_input_tokens=4, max_new_tokens=2)
    placement = ClientLinearRoles(layer_roles=((0, "qkv_projection"),), coded_reference_seed="0d" * 32)
    ordinary = ClientLinearRoles(layer_roles=((0, "qkv_projection"),))
    assert plan.runtime_schedule(MaskedLinearCpu(model, placement=ordinary)) is not None
    with pytest.raises(ValueError, match="dimensions in 64"):
        plan.runtime_schedule(MaskedLinearCpu(model, placement=placement))


@pytest.mark.integration
def test_coded_reference_runs_selected_client_stage_in_prefill_and_decode(experiment, tmp_path, monkeypatch):
    from pllm.metrics import Scenario
    from pllm.roles import ClientLinearRoles
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
    from pllm.runtime.transformer_client import ClientBundle

    original = ClientBundle.local_coded_linear
    phases = []

    def check_projection(bundle, stage_id, activation, *, seed):
        result = original(bundle, stage_id, activation, seed=seed)
        np.testing.assert_array_equal(result, bundle.local_linear(stage_id, activation))
        phases.append((stage_id, activation.shape[-2]))
        return result

    monkeypatch.setattr(ClientBundle, "local_coded_linear", check_projection)
    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint", hidden_size=64, head_dim=16)
    experiment = experiment.with_params(
        budget=pllm.ExecutionBudget(1, 4, 2),
        pipeline__model=pllm.Model.path(str(source)),
        pipeline__placement=ClientLinearRoles(
            layer_roles=((0, "qkv_projection"),), coded_reference_seed="0d" * 32,
        ),
    )
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [20, 21, 22, 23]}})
    m.sampling = Sampling(processes=1, memory_bytes=4 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert len(phases) == 2 and phases[0][0] == phases[1][0]
    assert [rows for _, rows in phases] == [4, 1]
    checks = m.details["report"]["checks"]
    assert checks["no_online_preparation_requests"]
    assert checks["no_plaintext_prompt_bytes_sent"]
    assert checks["no_plaintext_token_ids_sent"]


def test_gated_rescale_rejects_more_than_eight_prefill_rows(tmp_path):
    from pllm.profiles import MaskedLinearCpu
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint")
    model = pllm.Model.path(str(source))
    plan = pllm.lower_model((source / "config.json").read_bytes(), batch=1, max_input_tokens=9, max_new_tokens=2)
    pipeline = MaskedLinearCpu(model, quantization=SymmetricPerRow(gated_rescale="shared_q24_to_q12"))
    with pytest.raises(ValueError, match="at most eight rows"):
        plan.runtime_schedule(pipeline)


@pytest.mark.integration
def test_gated_rescale_runs_layer_zero_in_prefill_and_decode(experiment, tmp_path, monkeypatch):
    from pllm.metrics import Scenario
    from pllm.quantization import SymmetricPerRow
    from pllm.runtime import gated_rescale
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint

    original = gated_rescale.rescale_activation
    phases = []

    def check_rescale(activation, binding):
        result = original(activation, binding)
        channels = gated_rescale.CHANNELS
        expected = np.floor(activation[..., :channels].astype(np.float64) * 4096) / 4096
        np.testing.assert_array_equal(result[..., :channels], expected)
        np.testing.assert_array_equal(result[..., channels:], activation[..., channels:])
        phases.append((activation.shape[-2], binding))
        return result

    monkeypatch.setattr(gated_rescale, "rescale_activation", check_rescale)
    source = create_tiny_llama_checkpoint(tmp_path / "checkpoint", num_hidden_layers=2)
    experiment = experiment.with_params(
        budget=pllm.ExecutionBudget(1, 4, 2),
        pipeline__model=pllm.Model.path(str(source)),
        pipeline__quantization=SymmetricPerRow(gated_rescale="shared_q24_to_q12"),
    )
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [20, 21, 22, 23]}})
    m.sampling = Sampling(processes=1, memory_bytes=4 << 30)
    target = BenchmarkTarget.response(
        experiment, scenario=Scenario.cold(max_output_tokens=2), local_dispatch=True,
        expected_input_tokens=4, expected_output_tokens=2,
    )
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    assert [rows for rows, _ in phases] == [4, 1]
    assert len(phases[0][1]) == 32 and phases[0][1] == phases[1][1]
    checks = m.details["report"]["checks"]
    assert checks["no_online_preparation_requests"]
    assert checks["no_plaintext_prompt_bytes_sent"]
    assert checks["no_plaintext_token_ids_sent"]


@pytest.mark.integration
@pytest.mark.parametrize("owner", ["python", "native"])
@pytest.mark.parametrize("history", [False, True])
def test_response_target_research_stage_uses_real_roles_and_restores_adapter(experiment, tmp_path, owner, history):
    from pllm.metrics import Scenario
    from pllm.protocols import MaskedLinear
    from pllm.runtime.model_binding import CompiledRuntimeModel
    original = CompiledRuntimeModel.runtime
    experiment = experiment.with_params(pipeline__linear=MaskedLinear(
        request_encoding="stage_packed", output_encoding="row_residues", prefill_chunk_rows=4))
    first = [{"role": "user", "content": "Hi"}]
    second = first + [{"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Bye"}]
    scenario = Scenario.sequence(count=2, max_output_tokens=2) if history else Scenario.cold(max_output_tokens=2)
    target = BenchmarkTarget.response(experiment, scenario=scenario,
        client_stage={"owner": owner, "role": "mlp_gate_up", "layer": 0})
    assert BenchmarkTarget.from_spec(target.to_spec()).digest == target.digest
    m = measurement(tmp_path, inputs={"prompts": [first, second]} if history else {"prompt": first})
    m.sampling = Sampling(processes=1, memory_bytes=2 << 30)
    execute_target(target, m)
    assert m.oracle["outcome"] == "passed"
    records = m.details["client_stage_research"]["bindings"]
    assert records and sum(row["calls"] for row in records) == 2 * scenario.count
    assert sum(row["rows"] for row in records) > 2
    assert len(m.details["report"]["runs"]) == scenario.count
    assert CompiledRuntimeModel.runtime is original


@pytest.mark.parametrize("inputs", [
    {"prompt": [{"role": "user", "content": "private", "extra": "secret"}]},
    {"prompt": "x" * 16385},
    {"prompts": [[{"role": "user", "content": "private"}]]},
])
def test_response_contexts_reject_before_admission_without_disclosing_input(experiment, tmp_path, inputs):
    from pllm._benchmark_contract import TargetUnavailable
    from pllm.metrics import Scenario
    scenario = Scenario.sequence(count=2) if "prompts" in inputs else Scenario.cold()
    m = measurement(tmp_path, inputs=inputs)
    with pytest.raises(TargetUnavailable, match="^response_input_contract$"):
        execute_target(BenchmarkTarget.response(experiment, scenario=scenario), m)
    assert m.admission["admitted"] is None
    assert m.admission["required_bytes"] is None
    assert "topology_admission" not in m.details


def test_research_stage_selection_is_explicit_bounded_and_retires_on_error(experiment):
    from pllm.runtime.benchmark_client_stage import client_stage_execution
    from pllm.runtime.model_binding import CompiledRuntimeModel
    base = BenchmarkTarget.response(experiment)
    assert "client_stage" not in base.to_spec()["parameters"]
    selection = {"owner": "native", "role": "mlp_gate_up", "layer": 0}
    for change in ({"owner": "automatic"}, {"layer": -1}, {"layer": True}, {"callback": "anything"}):
        with pytest.raises(ValueError):
            BenchmarkTarget.response(experiment, client_stage={**selection, **change})
    original = CompiledRuntimeModel.runtime
    with pytest.raises(RuntimeError, match="injected"):
        with client_stage_execution(selection):
            raise RuntimeError("injected")
    assert CompiledRuntimeModel.runtime is original


@pytest.mark.integration
@pytest.mark.parametrize("rows", [0, 7])
def test_response_mlp_selector_measures_real_execution_and_restores_owners(experiment, tmp_path, rows):
    from pllm.metrics import Scenario
    from pllm.runtime.model_binding import CompiledRuntimeModel
    from pllm.runtime.semantic_executor import SemanticDecoderRuntime
    original, forward = CompiledRuntimeModel.runtime, SemanticDecoderRuntime._forward
    target = BenchmarkTarget.response(experiment, scenario=Scenario.repeat(max_output_tokens=2),
                                      client_mlp={"tile_rows": rows})
    assert BenchmarkTarget.from_spec(target.to_spec()).digest == target.digest
    m = measurement(tmp_path, inputs={"prompt": "Hi there."})
    m.sampling = Sampling(processes=1, memory_bytes=2 << 30)
    execute_target(target, m)
    records = m.details["client_mlp_research"]["bindings"]
    assert sum(row["prefill_calls"] for row in records) == 2
    assert all(row["metadata_python_bytes"] > 0 for row in records)
    assert (sum(row["tiles"] for row in records) > 0) == bool(rows)
    assert CompiledRuntimeModel.runtime is original and SemanticDecoderRuntime._forward is forward
    assert m.oracle["outcome"] == "passed"


# Source-only change: these ordinary regression definitions are intentionally not
# evidence of native execution, model fit, or protocol/security certification.
def _id_budget(inputs=8, outputs=2, requests=2):
    return {"requests": requests, "max_input_tokens": inputs, "max_new_tokens": outputs}


@pytest.mark.parametrize("value", [
    {}, {"kind": "token_ids"}, {"kind": "token_ids", "ids": [], "extra": 1},
    {"kind": "wrong", "ids": [1]}, {"kind": "token_ids", "ids": []},
    {"kind": "token_ids", "ids": [True]}, {"kind": "token_ids", "ids": [-1]},
    {"kind": "token_ids", "ids": [2**32]}, {"kind": "token_ids", "ids": [1.0]},
    {"kind": "token_ids", "ids": (1,)}, {"kind": "token_ids", "ids": [1] * 9},
])
def test_internal_ids_strict_shape_and_budget(value):
    from pllm.runtime.prompt_input import admit_input
    with pytest.raises(ValueError):
        admit_input(value, _id_budget())


def test_internal_ids_authority_and_all_caps_before_capture():
    from pllm.runtime.prompt_input import admit_input
    value = {"kind": "token_ids", "ids": [0, 2**32 - 1]}
    for budget, options in [(None, {}), ({}, {}), (_id_budget(), {"requests": 3}),
                            (_id_budget(), {"output_tokens": 3}),
                            (_id_budget(), {"output_tokens": True})]:
        with pytest.raises(ValueError):
            admit_input(value, budget, **options)
    assert admit_input(value, _id_budget())["ids"] == (0, 2**32 - 1)
    with pytest.raises(ValueError, match="seal"):
        admit_input({"kind": "token_ids", "ids": [0] * 33}, _id_budget(inputs=1024))


def test_local_ids_missing_output_cap_uses_authoritative_budget_not_legacy_default():
    from pllm.runtime.prompt_input import admit_body
    body, _ = admit_body({"input": {"kind": "token_ids", "ids": [1]}}, _id_budget(outputs=2))
    assert body["max_output_tokens"] == 2
    legacy = {"input": "hello"}
    assert admit_body(legacy, None)[0] is legacy


def test_internal_ids_immutable_custody_survives_caller_mutation():
    import copy
    from pllm.runtime.prompt_input import admit_input
    raw = {"kind": "token_ids", "ids": [2, 7]}
    owned = admit_input(raw, _id_budget())
    raw["ids"][:] = [5] * 1000
    assert owned["ids"] == (2, 7)
    assert copy.deepcopy(owned)["ids"] is owned["ids"]
    assert admit_input(owned, _id_budget())["ids"] is owned["ids"]
    with pytest.raises(ValueError):
        admit_input(owned, _id_budget(inputs=1))


def test_internal_ids_no_list_iteration_or_unbounded_copy():
    from pllm.runtime.prompt_input import admit_input
    class HostileList(list):
        def __iter__(self):
            raise AssertionError("must not iterate caller subclasses")
        def __deepcopy__(self, memo):
            raise AssertionError("must not copy caller list")
    with pytest.raises(ValueError):
        admit_input({"kind": "token_ids", "ids": HostileList([1])}, _id_budget())


def test_response_local_flag_roundtrip_and_legacy_canonical(experiment):
    from pllm._benchmark_contract import canonical
    default = BenchmarkTarget.response(experiment)
    explicit_default = BenchmarkTarget.response(experiment, local_dispatch=False)
    assert default.to_spec() == explicit_default.to_spec()
    assert default.digest == explicit_default.digest
    assert b"local_dispatch" not in canonical(default.to_spec())
    local = BenchmarkTarget.response(experiment, local_dispatch=True)
    assert local.to_spec()["parameters"]["local_dispatch"] is True
    assert BenchmarkTarget.from_spec(local.to_spec()).digest == local.digest
    assert local.digest != default.digest
    with pytest.raises(ValueError):
        BenchmarkTarget.response(experiment, local_dispatch=1)


def test_legacy_context_bytes_and_internal_kind_identity():
    import hashlib
    from pllm.runtime.benchmark_context import context_bytes, validate_context
    from pllm.runtime.prompt_input import admit_input
    assert context_bytes("Hi π") == b"Hi \xcf\x80"
    messages = [{"role": "user", "content": "π"}]
    assert context_bytes(validate_context(messages)) == b'[{"content":"\xcf\x80","role":"user"}]'
    salt = b"a" * 32
    expected = hashlib.sha256(b"pllm.benchmark.prompt.v1\0" + salt + b"Hi \xcf\x80").hexdigest()
    assert hashlib.sha256(b"pllm.benchmark.prompt.v1\0" + salt + context_bytes("Hi π")).hexdigest() == expected
    ids = admit_input({"kind": "token_ids", "ids": [1]}, _id_budget())
    assert context_bytes(ids) == b'\xffpllm.benchmark.token_ids.v1\0{"ids":[1],"kind":"token_ids"}'
    assert context_bytes(ids) != context_bytes("1")


def test_controller_preflight_owns_snapshot_and_rejects_factory(experiment, tmp_path):
    from pllm.runtime.response_execution import preflight_response_inputs as preflight_response
    from pllm.metrics import Scenario
    experiment = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    target = BenchmarkTarget.response(experiment, local_dispatch=True,
                                       scenario=Scenario.cold(max_output_tokens=2))
    p = target.to_spec()["parameters"]
    raw = {"prompt": {"kind": "token_ids", "ids": [3]}}
    owned = preflight_response(p, raw)
    raw["prompt"]["ids"].append(True)
    assert owned["prompt"]["ids"] == (3,)
    assert json.loads(json.dumps(owned))["prompt"] == {"kind": "token_ids", "ids": [3]}
    p["model"]["experiment"] = {"factory": "must.not.import", "budget": _id_budget()}
    with pytest.raises(ValueError, match="inline"):
        preflight_response(p, owned)
    p = BenchmarkTarget.response(experiment).to_spec()["parameters"]
    with pytest.raises(ValueError, match="local-only"):
        preflight_response(p, owned)


@pytest.mark.parametrize("resource_path", [False, True])
def test_controller_direct_execute_rejects_before_serialization(experiment, tmp_path, monkeypatch, resource_path):
    from types import SimpleNamespace
    from pllm.metrics import benchmark_runner
    from pllm.metrics import Scenario
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    case = SimpleNamespace(target=BenchmarkTarget.response(selected, local_dispatch=True,
        scenario=Scenario.cold(max_output_tokens=2)))
    def forbidden(*args, **kwargs):
        raise AssertionError("serialization/launch must not run")
    monkeypatch.setattr(benchmark_runner, "canonical", forbidden)
    inputs = {"prompt": {"kind": "token_ids", "ids": [True]}}
    with pytest.raises(ValueError, match="strict unsigned"):
        benchmark_runner._execute(case, Sampling(), inputs, b"a" * 32, tmp_path,
                                  _resources=object() if resource_path else None)


def test_default_http_rejects_raw_and_owned_tags_before_any_json_copy():
    from pllm.runtime.http_gateway import validate_response_body, GatewayError
    from pllm.runtime.prompt_input import admit_input
    raw = {"kind": "token_ids", "ids": [1]}
    for value in (raw, admit_input(raw, _id_budget())):
        with pytest.raises(GatewayError):
            validate_response_body({"model": "m", "input": value})


def test_prepared_internal_ids_skip_render_encode_and_burn_mismatch(monkeypatch):
    from pllm.runtime import responses
    from pllm.runtime.prompt_input import admit_body
    from types import SimpleNamespace
    def forbidden(*args, **kwargs):
        raise AssertionError("ID input must not render/encode")
    monkeypatch.setattr(responses, "_render_prompt", forbidden)
    tokenizer = SimpleNamespace(encode=forbidden)
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": [1, 7]}}, _id_budget())
    prepared = responses._prepare_prompt(body, descriptor={"vocab_size": 8}, tokenizer=tokenizer,
                                        source=("source",), admitted_input=admitted)
    prepared.claim()
    actual_tokenizer, ids = prepared.consume(body, ("source",))
    assert actual_tokenizer is tokenizer and ids is admitted["ids"]
    with pytest.raises(responses.ResponsesError, match="consumed"):
        prepared.consume(body, ("source",))
    for changed in ({**body, "input": "1 7"}, {**body, "input": {"kind": "token_ids", "ids": admitted["ids"][:1]}}):
        owner = responses._prepare_prompt(body, descriptor={"vocab_size": 8}, tokenizer=tokenizer,
                                          source=("source",), admitted_input=admitted)
        with pytest.raises((ValueError, responses.ResponsesError)):
            owner.consume(changed, ("source",))
        with pytest.raises(responses.ResponsesError, match="consumed"):
            owner.consume(body, ("source",))
    owner = responses._prepare_prompt(body, descriptor={"vocab_size": 8}, tokenizer=tokenizer,
                                      source=("source",), admitted_input=admitted)
    with pytest.raises(responses.ResponsesError, match="association"):
        owner.consume(body, ("different",))
    with pytest.raises(responses.ResponsesError, match="consumed"):
        owner.consume(body, ("source",))


def test_prepared_internal_ids_vocabulary_and_metadata_identity():
    from pllm.runtime.responses import _prepare_prompt, _prompt_request
    from pllm.runtime.prompt_input import admit_body
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": [7]},
                                 "metadata": {"task": "a"}}, _id_budget())
    with pytest.raises(ValueError, match="vocabulary"):
        _prepare_prompt(body, descriptor={"vocab_size": 7}, tokenizer=None,
                        source=(), admitted_input=admitted)
    assert _prompt_request(body) != _prompt_request({**body, "metadata": {"task": "b"}})


def test_profile_only_client_rejects_ids_before_source_discovery(monkeypatch):
    from pllm.runtime.client import RuntimeClient
    client = RuntimeClient.__new__(RuntimeClient)
    client._experiment_budget = None
    client._input_experiment = None
    def forbidden(*args, **kwargs):
        raise AssertionError("must not discover a source to learn budget")
    monkeypatch.setattr(client, "_transformer_state", forbidden)
    with pytest.raises(ValueError, match="budget"):
        client._count_response_input_tokens("m", {"kind": "token_ids", "ids": [1]})
    with pytest.raises(ValueError, match="budget"):
        client._prepared_rows_for_response("m", {"kind": "token_ids", "ids": [1]}, 1)


def _test_execution_lease(experiment, *, validate=lambda **kwargs: None, tokenizer=None):
    from types import SimpleNamespace
    from pllm.deployment.execution import ExecutionLease, _LEASE_KEY

    return ExecutionLease(SimpleNamespace(experiment=experiment, validate=validate),
        SimpleNamespace(backend="native", snapshot=None), lambda: 0, None, tokenizer, None,
        _key=_LEASE_KEY)


def test_lease_owner_budget_rejects_before_callbacks_and_retires_empty_owner(experiment):
    calls = []
    lease = _test_execution_lease(experiment.with_params(budget__max_input_tokens=1),
                                  validate=lambda **kwargs: calls.append("callback"))
    reservation = lease._reserve_request()
    assert calls == ["callback"] and lease._request_owner is reservation
    calls.clear()
    body = {"model": "m", "input": {"kind": "token_ids", "ids": [1, 2]},
             "budget": _id_budget(inputs=1000)}
    with pytest.raises(ValueError, match="budget"):
        lease._admit_request(body, reservation=reservation)
    assert calls == []
    assert lease._request_owner is None and lease._request_busy is False
    assert reservation._closed and lease._closed and lease._requests == 0


def test_local_driver_uses_owned_runtime_not_http(monkeypatch):
    from types import SimpleNamespace
    from pllm.runtime import benchmark_cli, response_execution
    events = []
    def local(runtime, **kwargs):
        events.append(kwargs)
        return {}, {"status": "completed"}
    monkeypatch.setattr(response_execution, "run_local", local)
    monkeypatch.setattr(benchmark_cli, "_run_state", lambda value: {})
    monkeypatch.setattr(benchmark_cli, "_report_record", lambda record, **kwargs: record)
    class NoHTTP:
        def post(self, *args, **kwargs):
            raise AssertionError("must not serialize local input into HTTP")
    result = benchmark_cli._run_once(NoHTTP(), None, prompt="hello", max_output_tokens=1,
        timeout_seconds=10, local_runtime=SimpleNamespace())
    assert result["status"] == "completed" and len(events) == 1


def test_research_mlp_selector_failure_cleanup_and_bounds(experiment):
    from pllm.runtime.benchmark_client_mlp import client_mlp_execution
    from pllm.runtime.model_binding import CompiledRuntimeModel
    from pllm.runtime.semantic_executor import SemanticDecoderRuntime
    for bad in (True, -1, 257):
        with pytest.raises(ValueError):
            BenchmarkTarget.response(experiment, client_mlp={"tile_rows": bad})
    original, forward = CompiledRuntimeModel.runtime, SemanticDecoderRuntime._forward
    with pytest.raises(RuntimeError, match="cancel"):
        with client_mlp_execution({"tile_rows": 16}):
            raise RuntimeError("cancel")
    assert CompiledRuntimeModel.runtime is original and SemanticDecoderRuntime._forward is forward


@pytest.mark.parametrize("route", ["dashboard", "local"])
@pytest.mark.parametrize("buffered", [False, True])
def test_shared_real_response_stream_usage_and_retirement(route, buffered):
    import hashlib
    import threading
    from types import SimpleNamespace
    from pllm.runtime.dashboard import DashboardRuntime
    from pllm.runtime.response_execution import run_chat, completed_usage
    calls = []
    capture = SimpleNamespace(temperature=0, first_token_at_ns=None, last_token_at_ns=None,
        first_token_monotonic_ns=None, last_token_monotonic_ns=None, input_tokens=0, output_tokens=0,
        token_usage_authoritative=False)
    events = [{"type": "response.created", "response": {"id": "r"}}]
    if not buffered:
        events.append({"type": "response.output_text.delta", "delta": "out"})
    events.append({"type": "response.completed", "response": {"id": "r", "status": "completed",
        "usage": {"input_tokens": 2, "output_tokens": 3},
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "out"}]}]}})
    class Stream:
        def __iter__(self):
            return iter(events)
        def close(self):
            calls.append("close")
    def create(**body):
        assert body["input"] == "hello" and body["stream"] is True
        calls.append("create")
        return Stream()
    state = {"text": "", "tokens": 0, "first_token_at": None, "last_token_at": None}
    runtime = SimpleNamespace(_active_run=capture, _lock=threading.RLock(), _state=state,
        _client=SimpleNamespace(responses=SimpleNamespace(create=create),
            _core=SimpleNamespace(evict_response=lambda response_id: calls.append("evict:" + response_id))),
        config=SimpleNamespace(model_id="m", temperature=0, capture_output_digest=True),
        _completed_usage=completed_usage, _set=lambda **values: state.update(values),
        _finish_run=lambda *args: pytest.fail("run_chat must not finish the root run"))
    status = (run_chat if route == "local" else DashboardRuntime._run_chat)(runtime, "hello", 3)
    assert status == "completed"
    assert calls == ["create", "close", "evict:r"]
    assert (capture.input_tokens, capture.output_tokens) == (2, 3)
    assert capture.token_usage_authoritative and state["tokens"] == 3
    assert (capture.first_token_monotonic_ns is None) is buffered
    assert state["generation"]["output_text_digest"] == hashlib.sha256(
        json.dumps("out", sort_keys=True).encode()).hexdigest()


def test_shared_stream_original_cancellation_closes_without_terminal_acceptance():
    import threading
    from types import SimpleNamespace
    from pllm.runtime.response_execution import run_chat
    calls = []
    cancellation = KeyboardInterrupt("original cancellation")
    class Stream:
        def __iter__(self):
            raise cancellation
        def close(self):
            calls.append("closed")
    runtime = SimpleNamespace(_active_run=None, _lock=threading.RLock(),
        config=SimpleNamespace(model_id="m", temperature=0, capture_output_digest=False),
        _client=SimpleNamespace(responses=SimpleNamespace(create=lambda **body: Stream())),
        _set=lambda **values: None,
        _finish_run=lambda *args: pytest.fail("cancelled stream cannot be accepted"))
    with pytest.raises(KeyboardInterrupt) as caught:
        run_chat(runtime, "hello", 1)
    assert caught.value is cancellation and calls == ["closed"]


def test_source_vocabulary_rejects_before_model_material_and_detects_mutation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pllm.runtime.client import RuntimeClient
    from pllm.runtime.response_execution import preflight_token_source
    from pllm.runtime.prompt_input import admit_input
    from pllm import model_loader
    config = tmp_path / "config.json"
    config.write_text('{"vocab_size":8}')
    experiment = SimpleNamespace(budget=SimpleNamespace(**_id_budget()),
        pipeline=SimpleNamespace(model=SimpleNamespace(kind="huggingface", source=str(tmp_path))))
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid IDs must not reach material/discovery")
    monkeypatch.setattr(model_loader, "resolve_model", forbidden)
    client = RuntimeClient.__new__(RuntimeClient)
    client._input_experiment = experiment
    client._experiment_budget = experiment.budget
    client.experiment = SimpleNamespace(model="m")
    with pytest.raises(ValueError, match="vocabulary"):
        client._count_response_input_tokens("m", {"kind": "token_ids", "ids": [8]})
    admitted = admit_input({"kind": "token_ids", "ids": [7]}, experiment.budget)
    _, _, recheck = preflight_token_source(experiment, (admitted,))
    recheck()
    config.write_text('{"vocab_size":9}')
    with pytest.raises(ValueError, match="changed"):
        recheck()


def test_http_dispatch_rejects_raw_and_prepared_before_network(monkeypatch):
    from pllm.runtime import benchmark_cli
    from pllm.runtime.responses import _PreparedPromptUse
    class NoHTTP:
        def post(self, *args, **kwargs):
            raise AssertionError("raw/prepared tags must not reach HTTP serialization")
    for prompt in ({"kind": "token_ids", "ids": [1]}, _PreparedPromptUse._empty()):
        with pytest.raises((ValueError, benchmark_cli.LoopbackBenchmarkError)):
            benchmark_cli._run_once(NoHTTP(), None, prompt=prompt, max_output_tokens=1, timeout_seconds=1)


def test_shared_finalizer_retires_sampler_before_staging_and_keeps_buffered_tps_unavailable(monkeypatch):
    import threading
    from types import SimpleNamespace
    from pllm.runtime import response_execution
    from pllm.runtime.dashboard import _RunCapture
    from pllm.runtime.planned_client import _WorkerOutcome
    calls, staged = [], []
    capture = _RunCapture("r", 3, False, 10, {}, 10, 0,
        online_started_at_ns=11, online_started_monotonic_ns=11,
        finished_at_ns=20, finished_monotonic_ns=20,
        input_tokens=2, output_tokens=3, token_usage_authoritative=True)
    def retire(run_id):
        calls.append("retired")
        return {}
    def stage(run):
        assert capture.window_retired
        calls.append("staged")
        staged.append(run.to_dict())
    runtime = SimpleNamespace(_topology=None, _client=None, _lock=threading.RLock(),
        _active_run=capture, _worker=object(), _state={"output_delivery": "buffered_final_ids"},
        _model_fingerprint="a" * 64, config=SimpleNamespace(model_id="m"),
        store=SimpleNamespace(finish_run_window=retire), history=SimpleNamespace(add=stage),
        _capture_online_telemetry=lambda: None, _audit_snapshot=lambda *, _client: {},
        _inventory_totals=lambda inventory: (0, 0), _services_healthy=lambda: True,
        _set=lambda **values: None)
    monkeypatch.setattr(response_execution.time, "sleep", lambda _: None)
    response_execution.finish_run(runtime, capture, "completed", None)
    assert runtime._active_run is capture and runtime._worker is not None
    retired = _WorkerOutcome()
    assert response_execution.execute_run(runtime, capture.run_id, None, capture.max_output_tokens,
        _retired=retired) is retired
    assert calls == ["retired", "staged"] and runtime._active_run is None and runtime._worker is None
    assert staged[0]["tokens"] == {"input_tokens": 2, "output_tokens": 3,
                                    "total_tokens": 5, "authoritative": True}
    assert staged[0]["durations"]["tokens_per_second"] is None
    assert staged[0]["measurement"]["decode_tps_supported"] is False


@pytest.mark.parametrize("consume", [False, True])
def test_active_id_lease_retains_context_until_actual_stream_retirement(experiment, monkeypatch, consume):
    from types import SimpleNamespace
    from pllm.deployment.execution import _LeaseResponses
    from pllm.runtime.client import ResponseStream
    from pllm.runtime.responses import _prepared_prompt_request

    calls = []
    lease, body = _active_id_lease(experiment, monkeypatch, calls)

    def events():
        assert _prepared_prompt_request.get() is prepared and not prepared._closed
        try:
            yield SimpleNamespace(type="response.completed", response={"id": "r"})
        finally:
            calls.append("unwind")

    resource = SimpleNamespace(create=lambda **kwargs: ResponseStream(events(),
        close=lambda: calls.append("provider-close"), terminal=lambda response_id: calls.append("terminal")))
    stream = _LeaseResponses(lease, resource).create(**body)
    prepared = lease._request_owner
    assert prepared in lease._request_reservations and lease._request_busy
    assert calls == [] and not prepared._closed and _prepared_prompt_request.get() is None
    if consume:
        assert next(stream).response["id"] == "r"
    stream.close()
    assert prepared._closed and lease._request_owner is None and not lease._request_busy
    assert calls.count("provider-close") == calls.count("tokenizer-close") == 1
    assert calls.index("provider-close") < calls.index("tokenizer-close")
    assert ("terminal" in calls) is consume


def _active_id_lease(experiment, monkeypatch, calls):
    from types import SimpleNamespace

    lease = _active_request_lease(experiment, monkeypatch,
        tokenizer=lambda: SimpleNamespace(close=lambda: calls.append("tokenizer-close")))
    return lease, {"model": "m", "input": {"kind": "token_ids", "ids": [1]}, "stream": True}


def _active_request_lease(experiment, monkeypatch, *, tokenizer):
    from types import SimpleNamespace
    from pllm.runtime import responses

    metadata = SimpleNamespace(tokenizer=tokenizer, tokenizer_descriptor={"vocab_size": 8},
        manifest={}, original_config={}, source_lock_digest=None)
    lease = _test_execution_lease(experiment, tokenizer=metadata)
    monkeypatch.setattr(type(lease), "default_model", property(lambda self: "m"))
    monkeypatch.setattr(responses, "_prompt_source", lambda *args: ("source",))
    return lease


def test_active_async_id_lease_retains_owner_until_async_stream_close(experiment, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from pllm.deployment.execution import _LeaseResponses
    from pllm.runtime.client import _OwnedAsyncResponseStream
    from pllm.runtime.responses import _prepared_prompt_request

    calls = []
    lease, body = _active_id_lease(experiment, monkeypatch, calls)

    async def events():
        yield SimpleNamespace(type="response.completed", response={"id": "r"})

    async def provider_close():
        calls.append("provider-close")

    async def create(**kwargs):
        assert _prepared_prompt_request.get() is lease._request_owner
        return _OwnedAsyncResponseStream(events(), provider_close, lambda: calls.append("cancel"))

    async def check():
        stream = await _LeaseResponses(lease, SimpleNamespace(create=create)).create(**body)
        prepared = lease._request_owner
        assert prepared in lease._request_reservations and lease._request_busy
        assert calls == [] and not prepared._closed
        await stream.aclose()
        assert prepared._closed and lease._request_owner is None and not lease._request_busy
        assert calls.count("provider-close") == calls.count("tokenizer-close") == 1
        assert calls.index("provider-close") < calls.index("tokenizer-close")

    asyncio.run(check())


def test_response_historical_target_request_and_unicode_digest_bytes(experiment, monkeypatch):
    import hashlib
    from pllm._benchmark_contract import canonical
    target = BenchmarkTarget.response(experiment)
    model = canonical({"config": None, "experiment": experiment.to_spec(),
                       "profile": experiment.pipeline.profile})
    historical = (b'{"kind":"response","parameters":{"backend":"native","model":'
        + model + b',"scenario":{"count":1,"kind":"cold","max_output_tokens":8,'
        b'"name":"request"},"wan":null},"schema":"pllm.benchmark_target.v1"}')
    assert canonical(target.to_spec()) == historical
    assert target.digest == hashlib.sha256(b"pllm.benchmark_target.v1\0" + historical).hexdigest()
    import httpx
    from pllm.runtime import benchmark_cli
    monkeypatch.setattr(benchmark_cli.secrets, "token_hex", lambda size: "a" * 32)
    captured = []
    def transport(request):
        captured.append(request.content)
        return httpx.Response(400)
    with httpx.Client(transport=httpx.MockTransport(transport), base_url="http://127.0.0.1") as client:
        with pytest.raises(benchmark_cli.LoopbackBenchmarkError, match="rejected"):
            benchmark_cli._run_once(client, None, prompt="π", max_output_tokens=2, timeout_seconds=1)
    assert captured == [b'{"prompt":"\xcf\x80","max_output_tokens":2,"request_id":"bench-'
                        + b"a" * 32 + b'"}']
    assert json.dumps("π", sort_keys=True).encode() == b'"\\u03c0"'


@pytest.mark.parametrize("resource_path", [False, True])
@pytest.mark.parametrize("malformed", ["missing", "extra", "container", "nested"])
def test_response_schema_rejects_before_controller_copy_json_build_or_launch(
        experiment, tmp_path, monkeypatch, request, resource_path, malformed):
    from pllm.metrics import benchmark_runner
    from pllm.runtime import client_process_usage
    class NoCopy:
        def __deepcopy__(self, memo):
            pytest.fail("must reject before recursive copy")
    inputs = {"missing": {}, "extra": {"prompt": "hello", "extra": NoCopy()},
        "container": ["hello"], "nested": {"prompt": [
            {"role": "user", "content": "hello", "extra": {"kind": "token_ids", "ids": NoCopy()}}]}}[malformed]
    case = BenchmarkCase("guard", BenchmarkTarget.response(experiment, local_dispatch=True))
    resources = request.getfixturevalue("resource_scope") if resource_path else None
    suite = BenchmarkSuite((case,), Sampling(processes=1,
        resource_policy=resources.policy if resources is not None else None))
    def forbidden(*args, **kwargs):
        pytest.fail("must reject before JSON, build inspection or launch")
    monkeypatch.setattr(benchmark_runner, "canonical", forbidden)
    monkeypatch.setattr(benchmark_runner, "inspect_build", forbidden)
    monkeypatch.setattr(client_process_usage, "client_popen_factory", forbidden)
    with pytest.raises(ValueError, match="response inputs|message"):
        benchmark_runner._execute(case, suite.sampling, inputs, b"a" * 32, tmp_path, _resources=resources)
    with pytest.raises(ValueError, match="response inputs|message") as caught:
        benchmark_runner._benchmark_suite(suite, inputs={"guard": inputs}, _resources=resources)
    if resources is not None:
        assert resources._scopefull.records["setup"].raw_error is caught.value
        assert resources._scopefull.launches is None and resources.monitor_joined


def test_token_kind_rejects_without_user_comparison_hooks():
    from pllm.runtime.prompt_input import admit_input, preflight_response
    class Kind:
        def __eq__(self, other):
            pytest.fail("kind equality hook")
        def __ne__(self, other):
            pytest.fail("kind inequality hook")
    class StrKind(str):
        __eq__ = Kind.__eq__
        __ne__ = Kind.__ne__
    for kind in (Kind(), StrKind("token_ids")):
        value = {"kind": kind, "ids": [1]}
        with pytest.raises(ValueError):
            admit_input(value, _id_budget())
        with pytest.raises(ValueError):
            preflight_response({"scenario": {"kind": "cold"}, "local_dispatch": True}, {"prompt": value},
                experiment_loader=lambda model: pytest.fail("must reject before Experiment normalization"))


def test_token_context_identity_cannot_collide_with_literal_legacy_json_text():
    from pllm.runtime.benchmark_context import context_bytes
    from pllm.runtime.prompt_input import admit_input
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, _id_budget())
    assert context_bytes(admitted) != context_bytes('{"ids":[1],"kind":"token_ids"}')
    with pytest.raises(UnicodeDecodeError):
        context_bytes(admitted).decode("utf-8")
    with pytest.raises(ValueError, match="owned"):
        context_bytes({"kind": "token_ids", "ids": [1]})


def test_legacy_text_sequence_and_message_subclasses_remain_accepted(experiment):
    from pllm.metrics import Scenario
    from pllm.runtime.response_execution import preflight_response_inputs
    from pllm.runtime.prompt_input import admit_benchmark_prompts
    class Rows(list):
        pass
    class Contexts(tuple):
        pass
    messages = Rows([{"role": "user", "content": "π"}])
    sequence = Contexts((messages, "hello"))
    p = BenchmarkTarget.response(experiment, scenario=Scenario.sequence(count=2)).to_spec()["parameters"]
    assert preflight_response_inputs(p, {"prompts": sequence}) == {"prompts": [messages, "hello"]}
    _, admitted, _ = admit_benchmark_prompts("hello", sequence, None, experiment=experiment,
        local_dispatch=False, outputs=2, warmups=0, repetitions=1)
    assert admitted == sequence


def test_inline_profile_conflict_rejects_before_id_capture(experiment, monkeypatch):
    from pllm.runtime import prompt_input
    from pllm.runtime.response_execution import preflight_response_inputs
    p = BenchmarkTarget.response(experiment, local_dispatch=True).to_spec()["parameters"]
    p["model"]["profile"] = "different-profile"
    monkeypatch.setattr(prompt_input, "admit_input", lambda *args, **kwargs: pytest.fail("ID capture ran"))
    with pytest.raises(ValueError, match="profile"):
        preflight_response_inputs(p, {"prompt": {"kind": "token_ids", "ids": [1]}})


@pytest.mark.parametrize("change", ["name", "model", "root"])
def test_complete_experiment_binding_rejects_same_budget_changes(experiment, tmp_path, change):
    from pllm.runtime.prompt_input import admit_input, bind_input, check_input_binding
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, experiment.budget)
    selected = experiment.with_params(deployment__root=str(tmp_path / "worker"))
    binding = bind_input(experiment, selected, admitted)
    assert binding.original_canonical == experiment.canonical_bytes()
    assert binding.selected_canonical == selected.canonical_bytes()
    assert binding.ids is admitted["ids"]
    check_input_binding(admitted, selected, binding)
    changes = {"name": {"name": "different"}, "model": {"pipeline__model": pllm.Model.tiny(model_id="other")},
        "root": {"deployment__root": str(tmp_path / "other")}}
    changed = selected.with_params(**changes[change])
    assert changed.budget == selected.budget
    assert changed.canonical_bytes() != binding.selected_canonical
    with pytest.raises(ValueError, match="association"):
        check_input_binding(admitted, changed, binding)


def test_worker_root_binding_retains_original_budget_and_tuple(experiment, tmp_path):
    from pllm.runtime.prompt_input import admit_input, bind_input, check_input_binding, input_binding_scope
    raw = {"kind": "token_ids", "ids": [1, 2]}
    admitted = admit_input(raw, experiment.budget)
    selected = experiment.with_params(deployment__root=str(tmp_path / "worker"))
    binding = bind_input(experiment, selected, admitted)
    raw["ids"][:] = [True]
    with input_binding_scope(binding):
        rechecked = admit_input(admitted, selected.budget, experiment=selected)
        assert rechecked["ids"] is binding.ids
        with pytest.raises(ValueError, match="association"):
            check_input_binding(admitted, experiment)
    with pytest.raises(ValueError, match="transformation"):
        bind_input(experiment, selected.with_params(budget__max_input_tokens=129), admitted)


@pytest.mark.parametrize("failure", ["shape", "vocabulary", "model", "kind", "metadata", "source"])
def test_existing_prepared_attempt_burns_on_call_time_admission_failure(experiment, monkeypatch, failure):
    import threading
    import weakref
    from types import SimpleNamespace
    from pllm.runtime.client import RuntimeClient
    from pllm.runtime import response_execution, responses
    from pllm.runtime.prompt_input import admit_body
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": [1]},
        "max_output_tokens": 2, "stream": True}, experiment.budget)
    prepared = responses._prepare_prompt(body, descriptor={"vocab_size": 8},
        tokenizer=SimpleNamespace(), source=("source",), admitted_input=admitted)
    client = RuntimeClient.__new__(RuntimeClient)
    client._activity_lock = threading.RLock()
    client._token_input_requests = 0
    client._closing, client._token_input_pending = False, set()
    client._input_events, client._deliveries = set(), weakref.WeakSet()
    client._input_experiment, client._experiment_budget = experiment, experiment.budget
    client.experiment = SimpleNamespace(model="m")
    def preview(*args):
        if failure in {"vocabulary", "source"}:
            raise ValueError("source vocabulary changed" if failure == "vocabulary" else "source association changed")
        pytest.fail("failure must precede source preview")
    monkeypatch.setattr(response_execution, "preflight_token_source", preview)
    changed = dict(body)
    if failure == "shape":
        changed["input"] = {"kind": "token_ids", "ids": [True]}
    elif failure == "model":
        changed["model"] = "other"
    elif failure == "kind":
        changed["input"] = "text instead"
    elif failure == "metadata":
        changed["metadata"] = "invalid"
    token = responses._prepared_prompt_request.set(prepared)
    try:
        with pytest.raises(ValueError):
            client.create(changed)
        with pytest.raises(responses.ResponsesError, match="consumed"):
            prepared.consume(body, ("source",))
        assert not prepared._closed
    finally:
        responses._prepared_prompt_request.reset(token)
        prepared.close()


def test_direct_stream_create_captures_ids_and_metadata_before_first_next(experiment, monkeypatch):
    from contextlib import nullcontext
    import threading
    from types import SimpleNamespace
    from pllm.runtime.client import RuntimeClient
    from pllm.runtime import response_execution
    client = RuntimeClient.__new__(RuntimeClient)
    client._activity_lock, client._token_input_requests = threading.RLock(), 0
    client._closing, client._token_input_pending = False, set()
    client._input_events = set()
    client._initialize_deliveries()
    client._input_experiment, client._experiment_budget = experiment, experiment.budget
    client.experiment, client.decode_cache, client._prepared_queue = SimpleNamespace(model="m"), None, None
    client._begin_foreground = client._end_foreground = lambda: None
    client.tokenizer_scope = nullcontext
    previews, observed = [], []
    monkeypatch.setattr(response_execution, "preflight_token_source", lambda owner, inputs: previews.append(inputs[0]["ids"]))
    def events(body):
        observed.append(body)
        yield SimpleNamespace(type="response.output_text.delta", delta="π")
    client._events = events
    raw = {"kind": "token_ids", "ids": [1, 7]}
    metadata = {"label": "original"}
    stream = client.create({"model": "m", "input": raw, "metadata": metadata, "stream": True,
                            "max_output_tokens": 2})
    assert not observed and previews[0] == (1, 7)
    raw["ids"][:] = [True] * 100
    metadata["label"] = "changed"
    assert next(stream).delta == "π"
    assert observed[0]["input"]["ids"] is previews[0]
    assert observed[0]["metadata"] == {"label": "original"}
    stream.close()
    assert stream._closed and not client._input_events and not client._token_input_pending
    assert client._token_input_requests == 1


@pytest.mark.parametrize("mutation", ["experiment", "source"])
def test_direct_stream_retains_selected_identity_and_source_preview_until_first_next(
        experiment, tmp_path, monkeypatch, mutation):
    import threading
    import weakref
    from types import SimpleNamespace
    from pllm.runtime.client import RuntimeClient
    from pllm.runtime import response_execution
    client = RuntimeClient.__new__(RuntimeClient)
    client._activity_lock, client._token_input_requests = threading.RLock(), 0
    client._closing, client._token_input_pending = False, set()
    client._input_events, client._deliveries = set(), weakref.WeakSet()
    client._input_experiment, client._experiment_budget = experiment, experiment.budget
    client.experiment, client.decode_cache, client._prepared_queue = SimpleNamespace(model="m"), None, None
    client._begin_foreground = client._end_foreground = lambda: None
    client.tokenizer_scope = lambda: pytest.fail("changed source/identity reached tokenizer scope")
    changed = False
    def recheck():
        if changed:
            raise ValueError("source changed after create")
    monkeypatch.setattr(response_execution, "preflight_token_source", lambda owner, contexts: (None, {}, recheck))
    stream = client.create({"model": "m", "input": {"kind": "token_ids", "ids": [1]},
                            "stream": True, "max_output_tokens": 2})
    if mutation == "experiment":
        client._input_experiment = experiment.with_params(deployment__root=str(tmp_path / "other"))
    else:
        changed = True
    with pytest.raises(ValueError, match="association|source changed"):
        next(stream)
    stream.close()


def test_delegated_fallback_returns_same_owned_tuple_and_never_encodes(experiment):
    from contextvars import ContextVar
    from types import SimpleNamespace
    from pllm.runtime.delegated_client import DelegatedClient
    from pllm.runtime.prompt_input import admit_body
    def forbidden(*args, **kwargs):
        pytest.fail("ID input must never render/encode/count via tokenizer")
    tokenizer = SimpleNamespace(encode=forbidden, decode=lambda ids: "output")
    source = SimpleNamespace(contract={"vocabulary": 8}, tokenizer_descriptor={"vocab_size": 8},
        model=experiment.pipeline.model, config_source_bytes=b"{}", source_lock_digest="a" * 64)
    client = DelegatedClient.__new__(DelegatedClient)
    client._declaration, client._experiment_budget = experiment, experiment.budget
    client._tokenizer_owner = ContextVar("test_owner", default=SimpleNamespace(get=lambda value: tokenizer))
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": [1, 7]}}, experiment.budget)
    actual_tokenizer, ids = client._encode(body, source)
    assert ids is admitted["ids"] and actual_tokenizer is tokenizer
    assert tokenizer.decode(ids) == "output"  # Late output decoder is permitted, not input tokenization.


@pytest.mark.parametrize("kind,token_input", [
    ("huggingface", False), ("huggingface", True), ("safetensors", False), ("vllm", False),
])
def test_controlled_native_prepared_source_refuses_before_preview_or_estimator(
        experiment, tmp_path, monkeypatch, kind, token_input):
    from pllm._benchmark_contract import BenchmarkResourcePolicy, RESOURCE_AVAILABILITY, TargetUnavailable
    from pllm.metrics import Scenario
    from pllm.runtime import response_execution
    from pllm.runtime.benchmark_response_target import execute_response
    selected = experiment.with_params(pipeline__model=pllm.Model(
        str(tmp_path / "unopened-source"), kind=kind, model_id="m"))
    target = BenchmarkTarget.response(selected, local_dispatch=True,
        scenario=Scenario.cold(max_output_tokens=2))
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [1]} if token_input else "hello"})
    policy = BenchmarkResourcePolicy(0, 0, 1 << 30, 0, 0.1, RESOURCE_AVAILABILITY)
    m.sampling = Sampling(processes=1, resource_policy=policy)
    def forbidden(*args, **kwargs):
        pytest.fail("source preview/material estimation preceded controlled refusal")
    monkeypatch.setattr(response_execution, "preflight_token_source", forbidden)
    monkeypatch.setattr(pllm.metrics, "benchmark_memory", forbidden)
    m.admit = forbidden
    with pytest.raises(TargetUnavailable) as caught:
        execute_response(target.to_spec()["parameters"], m)
    assert caught.value.code == "source_pre_admission_unavailable"
    assert caught.value.status == "blocked" and caught.value.details == {}
    assert m.details == {} and m.admission["admitted"] is None


@pytest.mark.parametrize("exception", ["no_policy", "other_backend", "no_composition",
    "compiled_gkm_v1", "compiled_replicated_v1", "compiled_fss_v1", "other_runtime", "tiny"])
def test_source_refusal_does_not_intercept_unselected_routes(
        experiment, tmp_path, monkeypatch, exception):
    from types import SimpleNamespace
    from pllm._benchmark_contract import BenchmarkResourcePolicy, RESOURCE_AVAILABILITY
    from pllm.metrics import Scenario
    from pllm.runtime import response_execution
    from pllm.runtime.benchmark_response_target import execute_response
    import pllm.profiles
    selected = experiment if exception == "tiny" else experiment.with_params(
        pipeline__model=pllm.Model.hf(str(tmp_path / "unopened-source"), model_id="m"))
    target = BenchmarkTarget.response(selected, scenario=Scenario.cold(max_output_tokens=2))
    p = target.to_spec()["parameters"]
    if exception == "other_backend":
        p["backend"] = "numpy"
    runtime = exception if exception.startswith("compiled_") else (
        "other_runtime" if exception == "other_runtime" else "masked_transformer_v1")
    monkeypatch.setattr(pllm.profiles, "resolve_runtime_composition", lambda pipeline:
        None if exception == "no_composition" else SimpleNamespace(client_runtime=runtime))
    m = measurement(tmp_path, inputs={"prompt": "hello"})
    policy = BenchmarkResourcePolicy(0, 0, 1 << 30, 0, 0.1, RESOURCE_AVAILABILITY)
    m.sampling = Sampling(processes=1, resource_policy=None if exception == "no_policy" else policy)
    reached_preview = RuntimeError("preview sentinel")
    def preview(*args, **kwargs):
        raise reached_preview
    monkeypatch.setattr(response_execution, "preflight_token_source", preview)
    with pytest.raises(RuntimeError) as caught:
        execute_response(p, m)
    assert caught.value is reached_preview


def test_worker_source_refusal_only_writes_static_minimal_payload(experiment, tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace
    from pllm import _benchmark_worker as worker, _benchmark_build
    from pllm._benchmark_contract import TargetUnavailable
    from pllm.runtime import benchmark_targets
    secret = "private-source-exception-text"
    class Refusal(TargetUnavailable):
        def __str__(self):
            pytest.fail("raw refusal must not be rendered")
        def __repr__(self):
            pytest.fail("raw refusal must not be rendered")
    refusal = Refusal("source_pre_admission_unavailable", status="blocked", details={"secret": secret})
    request = dict(protocol=worker.PROTOCOL, target=BenchmarkTarget.response(experiment).to_spec(),
        sampling=Sampling(processes=1).to_spec(), salt="ab" * 32,
        inputs={"prompt": secret}, directory=str(tmp_path))
    output, closed = [], []
    class Output:
        def write(self, text):
            output.append(text)
        def close(self):
            closed.append(True)
    monkeypatch.setattr(worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(request).encode())))
    monkeypatch.setattr(worker.sys, "stdout", SimpleNamespace(fileno=lambda: 1))
    monkeypatch.setattr(worker.os, "dup", lambda fd: fd)
    monkeypatch.setattr(worker.os, "fdopen", lambda *args: Output())
    monkeypatch.setattr(worker.signal, "signal", lambda *args: None)
    def refuse(*args, **kwargs):
        raise refusal
    def forbidden(*args, **kwargs):
        pytest.fail("refusal must bypass measurement, binding and environment finalizers")
    monkeypatch.setattr(benchmark_targets, "execute_target", refuse)
    monkeypatch.setattr(worker.Measurement, "metric", forbidden)
    monkeypatch.setattr(worker.Measurement, "finalize_workload", forbidden)
    monkeypatch.setattr(worker, "peak_rss", forbidden)
    monkeypatch.setattr(worker.os, "uname", forbidden)
    monkeypatch.setattr(_benchmark_build, "hardware_identity", forbidden)
    worker.main()
    assert closed == [True] and len(output) == 1
    assert json.loads(output[0]) == {"protocol": worker.PROTOCOL, "status": "blocked",
        "failure_code": "source_pre_admission_unavailable"}
    assert secret not in output[0]


def test_minimal_source_refusal_result_defaults_and_complete_blocked_cohort(experiment):
    from pllm.metrics import benchmark_runner
    from pllm._benchmark_worker import PROTOCOL
    from pllm._benchmark_contract import digest
    case = BenchmarkCase("source-refusal", BenchmarkTarget.response(experiment))
    suite = BenchmarkSuite((case,), Sampling(processes=1))
    payload = {"protocol": PROTOCOL, "status": "blocked",
        "failure_code": "source_pre_admission_unavailable"}
    result = benchmark_runner._result(case, suite, 0, "a" * 64, {"digest": digest({}), "attributes": {}}, payload).to_dict()
    assert result["status"] == "blocked"
    assert result["execution"]["failure_code"] == "source_pre_admission_unavailable"
    assert result["execution"]["oracle"]["outcome"] == "not_run"
    assert result["execution"]["fixture"]["kind"] == "none"
    assert result["samples"] == [] and result["execution"]["details"] == {}
    assert next(row for row in result["metrics"] if row["id"] == "target.latency")["value"] is None
    assert "private-source-exception-text" not in json.dumps(result)
    run = benchmark_runner.BenchmarkRun({"schema": "pllm.benchmark_run.v1", "suite": suite.to_spec(),
        "cohort": "a" * 64, "complete": True, "results": [result]})
    assert run.to_dict()["complete"] is True
    assert run.results[0].to_dict()["status"] == "blocked"  # Cohort complete is not trained success.


@pytest.mark.parametrize("sequence", [False, True])
@pytest.mark.parametrize("binding_failure", [False, True])
def test_exact_token_declaration_binds_before_source_preview_and_retains_late_recheck(
        tmp_path, monkeypatch, sequence, binding_failure):
    from pllm.metrics import Scenario
    from pllm.runtime import benchmark_cli, prompt_input, response_execution
    from pllm.runtime.benchmark_response_target import execute_response
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.papers.puma_trained import exact_token_recipe

    # Pinned declaration with a deliberately nonexistent source; no real preview,
    # native admission or checkpoint read is evidence from these ordering doubles.
    recipe = exact_token_recipe(str(tmp_path / "unopened-snapshot"))
    target = recipe["target"]
    inputs = recipe["inputs"]
    if sequence:
        p = target.to_spec()["parameters"]
        candidate = pllm.Experiment.from_spec(p["model"]["experiment"]).with_params(
            pipeline__profile=p["model"]["profile"], budget__requests=2)
        target = BenchmarkTarget.response(candidate, local_dispatch=True,
            scenario=Scenario.sequence(count=2, max_output_tokens=2))
        inputs = {"prompts": [inputs["prompt"], "unchanged text"]}
    p = target.to_spec()["parameters"]
    m = measurement(tmp_path, inputs=inputs)
    m.sampling = recipe["sampling"]
    events, bindings = [], []
    stop = RuntimeError("ordering sentinel")
    bind = prompt_input.bind_input
    retain = prompt_input.retain_source_preview

    def forbidden(*args, **kwargs):
        pytest.fail("declaration preparation must not inspect sources or resolve runtime")

    def capture(original, selected, admitted):
        events.append("bind")
        assert original.canonical_bytes().decode() == p["model"]["_input_identity"]["canonical"]
        assert original.pipeline.profile == p["model"]["_input_identity"]["profile"]
        assert selected.deployment.root == str(m.directory / "roles")
        binding = bind(original, selected, admitted)
        assert binding.source_preview is None
        bindings.append(binding)
        if binding_failure:
            raise stop
        return binding

    def preview(selected, contexts):
        events.append("preview")
        assert len(bindings) == 1 and bindings[0].selected is selected
        assert contexts[0]["ids"] is bindings[0].ids
        assert bindings[0].source_preview is None
        return source_preview

    def attach(binding, source):
        events.append("attach")
        assert source is source_preview
        return retain(binding, source)

    def memory(selected, **kwargs):
        events.append("memory")
        assert selected is bindings[0].selected
        return {"admitted": True}

    def execute(**kwargs):
        events.append("execute")
        binding, = kwargs["_input_bindings"]
        assert binding.selected is kwargs["experiment"] is bindings[0].selected
        assert binding.ids is kwargs["prompt"]["ids"] is bindings[0].ids
        assert binding.source_preview is source_preview
        assert kwargs["local_dispatch"] is True
        if sequence:
            assert kwargs["prompt_sequence"][1] == "unchanged text"
        raise stop

    source_preview = (None, {}, lambda: events.append("recheck"))
    monkeypatch.setattr(prompt_input, "bind_input", capture)
    monkeypatch.setattr(prompt_input, "retain_source_preview", attach)
    monkeypatch.setattr(response_execution, "preflight_token_source", preview)
    monkeypatch.setattr(pllm.metrics, "benchmark_memory", memory)
    monkeypatch.setattr(benchmark_cli, "run_loopback_benchmark", execute)
    monkeypatch.setattr(pllm.Experiment, "resolve", forbidden)
    m.admit = lambda required: events.append("admit")
    m.run = lambda run: [run(None)]
    with monkeypatch.context() as no_source:
        for method in ("open", "stat", "resolve"):
            no_source.setattr(Path, method, forbidden)
        with pytest.raises(RuntimeError) as caught:
            execute_response(p, m)
    assert caught.value is stop
    assert events == (["bind"] if binding_failure else ["bind", "preview", "attach",
        "recheck", "memory", "recheck", "admit", "recheck", "execute"])


def test_token_source_preview_precedes_target_memory_admission(experiment, tmp_path, monkeypatch):
    from pllm.metrics import Scenario
    from pllm.runtime.benchmark_response_target import execute_response
    import pllm.metrics
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported ID source must fail before memory/source material admission")
    monkeypatch.setattr(pllm.metrics, "benchmark_memory", forbidden)
    target = BenchmarkTarget.response(experiment, local_dispatch=True, scenario=Scenario.cold(max_output_tokens=2))
    m = measurement(tmp_path, inputs={"prompt": {"kind": "token_ids", "ids": [1]}})
    m.admit = forbidden
    # Tiny/generated source is deliberately unsupported, not permission to discover/download it.
    from pllm._benchmark_contract import TargetUnavailable
    with pytest.raises(TargetUnavailable):
        execute_response(target.to_spec()["parameters"], m)


def test_changed_selected_lease_identity_rejects_before_body_mutation_or_callbacks(experiment, tmp_path):
    from pllm.runtime.prompt_input import admit_input, bind_input, input_binding_scope
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, experiment.budget)
    selected = experiment.with_params(deployment__root=str(tmp_path / "worker"))
    binding = bind_input(experiment, selected, admitted)
    changed = selected.with_params(deployment__root=str(tmp_path / "different"))
    calls = []
    lease = _test_execution_lease(changed, validate=lambda **kwargs: calls.append("callback"))
    reservation = lease._reserve_request()
    assert calls == ["callback"] and lease._request_owner is reservation
    calls.clear()
    body = {"model": "m", "input": admitted}
    with input_binding_scope(binding), pytest.raises(ValueError, match="association"):
        lease._admit_request(body, reservation=reservation)
    assert body == {"model": "m", "input": admitted} and body["input"] is admitted
    assert calls == [] and lease._request_owner is None and not lease._request_busy
    assert reservation._closed and lease._closed and lease._requests == 0


@pytest.mark.parametrize("resource_path", [False, True])
def test_cancelled_suite_keeps_original_exception_when_finalizers_fail(
        experiment, monkeypatch, request, resource_path):
    import asyncio
    from pllm.metrics import benchmark_runner
    cancellation = asyncio.CancelledError("original object")
    retirement_error = RuntimeError("retirement finalizer failed")
    documents = []
    resources = request.getfixturevalue("resource_scope") if resource_path else None
    def execute(*args, **kwargs):
        raise cancellation
    def checkpoint(path, document):
        documents.append(document["complete"])
        if len(documents) > 1:
            raise RuntimeError("checkpoint cleanup failed")
    def policy_checkpoint(scope, path, document):
        documents.append(document["complete"])
    if resources is not None:
        retire = resources._retire
        def failed_retirement(*, _check):
            retire(_check=_check)
            raise retirement_error
        monkeypatch.setattr(resources, "_retire", failed_retirement)
    monkeypatch.setattr(benchmark_runner, "_execute", execute)
    monkeypatch.setattr(benchmark_runner, "inspect_build", lambda *args, **kwargs: {"digest": "build"})
    monkeypatch.setattr(benchmark_runner, "_checkpoint", checkpoint)
    monkeypatch.setattr(benchmark_runner, "_policy_checkpoint", policy_checkpoint)
    suite = BenchmarkSuite((BenchmarkCase("cancel", BenchmarkTarget.response(experiment)),),
        Sampling(processes=1, resource_policy=resources.policy if resources is not None else None))
    with pytest.raises(asyncio.CancelledError) as caught:
        benchmark_runner._benchmark_suite(suite, inputs={"cancel": {"prompt": "hello"}},
            _resources=resources)
    assert caught.value is cancellation
    if resources is not None:
        entry = resources._scopefull
        assert documents == [False] and entry.primaryraw is cancellation
        assert entry.records["retire"].raw_error is retirement_error
        assert entry.directories.removed and resources.monitor_joined and entry.associationack
    else:
        assert documents == [False, False]
        assert "incomplete checkpoint failed: RuntimeError" in cancellation.__notes__


@pytest.mark.parametrize("partly_consumed", [False, True])
@pytest.mark.parametrize("async_delivery", [False, True])
def test_id_stream_all_cleanup_failures_retain_real_floor_until_successful_close(
        experiment, monkeypatch, partly_consumed, async_delivery):
    _assert_real_lease_floor(experiment, monkeypatch,
        scenario="partial" if partly_consumed else "never", async_delivery=async_delivery)


def test_actual_local_launch_handles_completion_before_launch_returns_and_matches_http(tmp_path, monkeypatch):
    import asyncio
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace
    from anyio.from_thread import start_blocking_portal
    from fastapi.testclient import TestClient
    from pllm.runtime.dashboard import DashboardConfig, create_dashboard_app
    from pllm.runtime.planned_client import _resolve_owned
    from pllm.runtime import response_execution, benchmark_cli
    monkeypatch.setattr(response_execution.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(benchmark_cli.secrets, "token_hex", lambda size: "a" * 32)
    outcomes = []
    for route in ("local", "http"):
        calls = []
        app = create_dashboard_app(DashboardConfig(host="127.0.0.1", port=8000, model_path=None,
            model_id="m", default_max_output_tokens=2, capture_output_digest=True,
            history_path=tmp_path / f"{route}.sqlite"))
        runtime = app.state.dashboard_runtime
        runtime._set(phase="ready")
        runtime._topology = SimpleNamespace(started=True, closed=False, statuses=(),
            requires_preparation=False, is_healthy=lambda: True)
        class Stream:
            def __iter__(self):
                yield {"type": "response.output_text.delta", "delta": "π"}
                yield {"type": "response.completed", "response": {"id": "r", "status": "completed",
                    "usage": {"input_tokens": 2, "output_tokens": 1}, "output": [
                        {"type": "message", "content": [{"type": "output_text", "text": "π"}]}]}}
            def close(self):
                calls.append("stream-close")
        def create(**body):
            assert body["input"] == "hello" and body["stream"] is True
            calls.append("sdk-create")
            return Stream()
        runtime._client = SimpleNamespace(tokenizer_scope=nullcontext, privacy_audit=SimpleNamespace(),
            responses=SimpleNamespace(create=create), _core=SimpleNamespace(evict_response=lambda value: calls.append("evict")))
        launch = runtime._begin_run
        def complete_before_return(*args, **kwargs):
            handle = launch(*args, **kwargs)
            handle[1].join(timeout=5)
            assert not handle[1].is_alive() and runtime._worker is None
            return handle
        if route == "local":
            runtime._begin_run = complete_before_return
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        try:
            # Serve real routes and supervise real run jobs without model startup.
            with start_blocking_portal() as portal:
                async def bind_loop():
                    runtime._asgi_loop = asyncio.get_running_loop()
                    runtime._asgi_thread = threading.get_ident()
                portal.call(bind_loop)
                client.portal = portal
                supervisor = portal.start_task_soon(runtime._supervise_lifecycle)
                try:
                    record = benchmark_cli._run_once(client, SimpleNamespace(poll=lambda: None),
                        prompt="hello", max_output_tokens=1, timeout_seconds=10, temperature=0,
                        capture_output_digest=True, local_runtime=runtime if route == "local" else None)
                    if route == "http":
                        # HTTP can accept the staged row before the job retires.
                        job = runtime._run_workers[record["run_id"]]
                        job.join(timeout=5)
                        assert not job.is_alive()
                finally:
                    runtime._supervisor_stopped = True
                    _resolve_owned(supervisor.result(timeout=5))
            saved = runtime.history.get("bench-" + "a" * 32)
            assert saved is not None and saved["status"] == record["status"] == "completed"
            assert runtime._worker is None and runtime._active_run is None
            assert calls == ["sdk-create", "stream-close", "evict"]
            outcomes.append((record["tokens"]["input_tokens"], record["tokens"]["output_tokens"],
                             record["generation"]["output_text_digest"]))
        finally:
            runtime.history.close()
            client.close()
    assert outcomes[0] == outcomes[1]
    import hashlib
    assert outcomes[0] == (2, 1, hashlib.sha256(b'"\\u03c0"').hexdigest())


def _assert_startup_failure(runtime, failure):
    import asyncio
    from pllm.runtime.dashboard import _launch_primary
    from pllm.runtime.planned_client import _OwnedFatalCapsule, _take_owned_fatal
    with pytest.raises(_OwnedFatalCapsule) as caught:
        asyncio.run(runtime.start())
    assert _launch_primary(_take_owned_fatal(caught.value, True)) is failure
    assert runtime._state["phase"] == "error"
    assert str(failure) in runtime._state["error"]


def test_source_mutation_recheck_precedes_dashboard_startup_material(experiment, monkeypatch):
    from pllm.runtime import dashboard, benchmark_memory, benchmark_failure
    calls = []
    config = dashboard.DashboardConfig("127.0.0.1", 8000, None, "m", 2, experiment=experiment, backend="native")
    runtime = dashboard.DashboardRuntime(config, dashboard.OTelStore())
    failure = ValueError("source changed before material")
    def recheck():
        calls.append("recheck")
        if "memory" in calls:
            raise failure
    def memory(*args, **kwargs):
        calls.append("memory")
        return {}
    runtime._input_preflight = recheck
    monkeypatch.setattr(benchmark_memory, "execution_memory_admission", memory)
    monkeypatch.setattr(benchmark_memory, "require_admission", lambda report: None)
    monkeypatch.setattr(benchmark_failure, "capture_failure", lambda *args, **kwargs: None)
    monkeypatch.setattr(dashboard, "build_roles", lambda *args, **kwargs: pytest.fail("material preceded source recheck"))
    try:
        _assert_startup_failure(runtime, failure)
        assert calls == ["recheck", "memory", "recheck"]
    finally:
        temporary = getattr(runtime, "_temporary", None)
        if temporary is not None:
            temporary.cleanup()


def test_public_response_wrapper_forwards_exact_private_binding_tuple(experiment, monkeypatch):
    from pllm.runtime import benchmark_cli
    from pllm.runtime.prompt_input import admit_input, bind_input
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, experiment.budget)
    bindings = (bind_input(experiment, experiment, admitted),)
    seen = []
    def implementation(**kwargs):
        assert kwargs["_input_bindings"] is bindings
        seen.append(kwargs)
        return {"result": "downstream"}
    monkeypatch.setattr(benchmark_cli, "_run_loopback_benchmark", implementation)
    result = benchmark_cli.run_loopback_benchmark(model="m", model_id="m", tiny=False,
        prompt=admitted, max_output_tokens=2, warmups=0, repetitions=1, timeout_seconds=10,
        experiment=experiment, local_dispatch=True, _input_bindings=bindings)
    assert result == {"result": "downstream"} and seen[0]["prompt"]["ids"] is admitted["ids"]


@pytest.mark.parametrize("inherit", [False, True])
def test_named_local_target_roundtrip_retains_construction_label_before_capture(experiment, tmp_path, inherit):
    from pllm.runtime.response_execution import preflight_response_inputs
    experiment = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    from pllm.metrics import Scenario
    target = BenchmarkTarget.response(experiment, local_dispatch=True, scenario=Scenario.cold(max_output_tokens=2))
    p = BenchmarkTarget.from_spec(target.to_spec()).to_spec()["parameters"]
    original = p["model"]["_input_identity"]
    assert original == {"canonical": experiment.canonical_bytes().decode(), "profile": experiment.pipeline.profile}
    if inherit:
        p["model"]["profile"] = None
    owned = preflight_response_inputs(p, {"prompt": {"kind": "token_ids", "ids": [1]}})
    assert owned.experiment.pipeline.profile == experiment.pipeline.profile
    assert owned.canonical == experiment.canonical_bytes()
    assert "_input_identity" not in BenchmarkTarget.response(experiment).to_spec()["parameters"]["model"]


@pytest.mark.parametrize("change", ["model", "name", "profile"])
def test_local_construction_identity_rejects_substitution_before_capture(experiment, tmp_path, monkeypatch, change):
    from pllm.runtime import prompt_input, response_execution
    experiment = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    p = BenchmarkTarget.response(experiment, local_dispatch=True).to_spec()["parameters"]
    if change == "profile":
        p["model"]["profile"] = "baseline.client_only_cpu"
    elif change == "name":
        p["model"]["experiment"]["name"] = "substituted"
    else:
        p["model"]["experiment"]["pipeline"]["model"]["source"] = str(tmp_path / "other")
    monkeypatch.setattr(prompt_input, "admit_input", lambda *a, **k: pytest.fail("captured IDs before identity gate"))
    with pytest.raises(ValueError, match="construction"):
        response_execution.preflight_response_inputs(p, {"prompt": {"kind": "token_ids", "ids": [1]}})


def test_selected_label_change_rejected_even_when_full_canonical_bytes_match(experiment, tmp_path):
    from pllm.runtime.prompt_input import admit_input, bind_input, check_input_binding
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, experiment.budget)
    selected = experiment.with_params(deployment__root=str(tmp_path / "worker"))
    binding = bind_input(experiment, selected, admitted)
    changed = selected.with_params(pipeline=pllm.Pipeline(
        model=selected.pipeline.model, components=selected.pipeline.components, profile=None))
    assert selected.pipeline.profile is not None and changed.pipeline.profile is None
    assert changed.canonical_bytes() == selected.canonical_bytes()
    with pytest.raises(ValueError, match="association"):
        check_input_binding(admitted, changed, binding)


@pytest.mark.parametrize("local", [False, True])
def test_token_groups_reject_before_loader_capture_preview_or_group_dispatch(experiment, monkeypatch, local):
    from pllm.runtime import prompt_input, benchmark_response_target
    p = BenchmarkTarget.response(experiment, local_dispatch=local, concurrent_requests=2).to_spec()["parameters"]
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported token group reached authority/copy/material")
    monkeypatch.setattr(prompt_input, "admit_input", forbidden)
    inputs = {"prompt": {"kind": "token_ids", "ids": [1]}}
    with pytest.raises(ValueError, match="concurrent"):
        prompt_input.preflight_response(p, inputs, experiment_loader=forbidden)
    from pllm._benchmark_contract import TargetUnavailable
    from types import SimpleNamespace
    with pytest.raises(TargetUnavailable):
        benchmark_response_target.execute_response(p, SimpleNamespace(inputs=inputs, admit=forbidden))


@pytest.mark.parametrize("mutation_phase", ["topology", "client", "preprocess"])
def test_late_startup_preview_change_blocks_every_subsequent_material_step(monkeypatch, mutation_phase):
    from types import SimpleNamespace
    from pllm.runtime import dashboard, benchmark_memory, benchmark_failure
    calls = []
    config = dashboard.DashboardConfig("127.0.0.1", 8000, None, "m", 2)
    runtime = dashboard.DashboardRuntime(config, dashboard.OTelStore())
    failure = ValueError("source changed in " + mutation_phase)
    def forbidden(*args, **kwargs):
        pytest.fail("post-topology changed source reached client/preprocess/discovery")
    def start():
        calls.append("topology")
    def preprocess(*args, **kwargs):
        calls.append("preprocess")
    def client(**kwargs):
        calls.append("client")
        return SimpleNamespace(preprocess=preprocess, privacy_audit=SimpleNamespace())
    def recheck():
        if mutation_phase in calls:
            raise failure
    runtime._input_preflight = recheck
    runtime._discover_model_identity = forbidden
    topology = SimpleNamespace(start=start, statuses=(), requires_preparation=True, client=client)
    monkeypatch.setattr(dashboard, "build_roles", lambda *a, **k: topology)
    monkeypatch.setattr(benchmark_memory, "execution_memory_admission", lambda *a, **k: {
        "selected_backend": "native", "estimate": {"provider_peak_bytes": 1}})
    monkeypatch.setattr(benchmark_memory, "require_admission", lambda value: None)
    monkeypatch.setattr(benchmark_memory, "MemoryWatchdog", lambda *a, **k: SimpleNamespace(start=lambda: None))
    monkeypatch.setattr(benchmark_failure, "capture_failure", lambda *a, **k: None)
    try:
        _assert_startup_failure(runtime, failure)
        expected = ["topology", "client", "preprocess"]
        assert calls == expected[:expected.index(mutation_phase) + 1]
        if mutation_phase == "topology":
            assert runtime._client is None
    finally:
        runtime._temporary.cleanup()


def _prepared_sdk_core(experiment, monkeypatch):
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace
    from pllm.runtime import client as sdk, response_execution

    core = sdk.RuntimeClient.__new__(sdk.RuntimeClient)
    core._activity_lock, core._token_input_requests = threading.RLock(), 0
    core._closing, core._token_input_pending = False, set()
    core._input_events = set()
    core._initialize_deliveries()
    core._input_experiment, core._experiment_budget = experiment, experiment.budget
    core.experiment, core.decode_cache, core._prepared_queue = SimpleNamespace(model="m"), None, None
    core._private_boundary, core.histories = False, {}
    core._begin_foreground = core._end_foreground = lambda: None
    core.tokenizer_scope = nullcontext
    core._response_cache_lock, core._decode_publications = threading.RLock(), {}
    core._decode_pending_responses, core._pending_response_store = set(), {}
    core._token_input_source = lambda model, value: ("source",)
    core._model_manifest = lambda *a, **k: {"metadata": {"client_runtime": "masked_transformer_v1"}}
    core._transformer_state = lambda *a: None
    monkeypatch.setattr(response_execution, "preflight_token_source", lambda *a: None)
    return core


def _prepared_sdk_harness(experiment, monkeypatch, *, ids=(1, 7), vocab_size=8, max_output_tokens=2):
    """Real SDK/attachment/consume/transformer path; only material backend stubbed."""
    from types import SimpleNamespace
    from pllm.runtime import client as sdk, responses
    from pllm.runtime.prompt_input import admit_body

    calls = []
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": list(ids)},
        "max_output_tokens": max_output_tokens, "stream": True}, experiment.budget)
    tokenizer = SimpleNamespace(close=lambda: calls.append("provider-closed"),
        encode=lambda *a, **k: pytest.fail("input encode"), decode=lambda ids: "late output")
    prepared = responses._prepare_prompt(body, descriptor={"vocab_size": vocab_size}, tokenizer=tokenizer,
        source=("source",), admitted_input=admitted)
    claim = prepared.claim
    def counted_claim(*, claimant=None):
        calls.append("claim")
        return claim(claimant=claimant)
    monkeypatch.setattr(prepared, "claim", counted_claim)
    consume = prepared.consume
    def counted_consume(*args, **kwargs):
        calls.append("consume")
        return consume(*args, **kwargs)
    monkeypatch.setattr(prepared, "consume", counted_consume)
    core = _prepared_sdk_core(experiment, monkeypatch)
    def material(body, messages, descriptor, *, cleanup, admitted_prompt, **kwargs):
        assert admitted_prompt[1] is admitted["ids"] and admitted_prompt[2] is prepared
        assert responses._prepared_prompt_request.get() is prepared
        calls.append("material")
        yield sdk.ResponseEvent.from_dict({"type": "response.output_text.delta", "delta": "x"})
        yield sdk.ResponseEvent.from_dict({"type": "response.completed", "response": {
            "id": "r", "model": "m", "status": "completed", "output": [],
            "usage": {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3}}})
    core._owned_transformer_events = material
    return core, body, prepared, admitted, calls


@pytest.mark.parametrize("async_delivery", [False, True])
@pytest.mark.parametrize("never_read", [False, True])
def test_real_sdk_prepared_attachment_claims_once_through_transformer_execution(
        experiment, monkeypatch, async_delivery, never_read):
    import asyncio
    from pllm.runtime import client as sdk, responses
    experiment = experiment.with_params(budget__requests=1)
    core, body, prepared, admitted, calls = _prepared_sdk_harness(experiment, monkeypatch)
    accounting = []
    captured_events = core._captured_events
    def checked_events(captured):
        accounting.append((len(core._token_input_pending), core._token_input_requests))
        assert accounting == [(1, 0)]
        events = captured_events(captured)
        assert isinstance(events, sdk._LocalInputEvents)
        accounting.append((len(core._token_input_pending), core._token_input_requests))
        assert accounting == [(1, 0), (0, 1)]
        return events
    monkeypatch.setattr(core, "_captured_events", checked_events)
    token = responses._prepared_prompt_request.set(prepared)
    try:
        if async_delivery:
            async def check():
                stream = await sdk.AsyncResponsesResource(sdk.ResponsesResource(core)).create(**body)
                assert accounting == [(1, 0), (0, 1)]
                assert core._token_input_requests == 1 and not core._token_input_pending
                if not never_read:
                    events = [event async for event in stream]
                    assert events[-1].type == "response.completed"
                await stream.aclose()
            asyncio.run(check())
        else:
            stream = sdk.ResponsesResource(core).create(**body)
            assert accounting == [(1, 0), (0, 1)]
            assert core._token_input_requests == 1 and not core._token_input_pending
            if not never_read:
                assert list(stream)[-1].type == "response.completed"
            stream.close()
        assert calls.count("claim") == 1 and calls.count("material") == int(not never_read)
        assert calls.count("consume") == int(not never_read)
        assert prepared._used and prepared._closed
        assert core._token_input_requests == 1 and not core._token_input_pending
        with pytest.raises(ValueError):
            prepared.claim()
    finally:
        responses._prepared_prompt_request.reset(token)
        prepared.close()


def _assert_real_lease_floor(experiment, monkeypatch, *, scenario, async_delivery, automatic_success=False):
    import asyncio
    import threading
    from types import SimpleNamespace
    from pllm.deployment import resources
    from pllm.deployment.execution import _LeaseResponses
    from pllm.runtime import client as sdk, responses
    from pllm.runtime.prepared_queue import prepared_cancellation
    from pllm.runtime.prompt_input import admit_body

    core = _prepared_sdk_core(experiment, monkeypatch)
    body, admitted = admit_body({"model": "m", "input": {"kind": "token_ids", "ids": [1, 7]},
        "max_output_tokens": 2, "stream": True}, experiment.budget)
    calls = []
    provider_failures = []
    capacity = resources._ClientCapacity()
    monkeypatch.setattr(capacity, "observe", lambda: resources.ClientResources(1, 1 << 30, 1, 0,
        sum(capacity._owners.values())))
    monkeypatch.setattr(resources, "_capacity", capacity)
    prepared = floor = ledger_token = None
    failing = True
    close_error = "provider retirement failed"
    producer_cancel = asyncio.CancelledError("provider saw the cancellation signal")

    def close_provider():
        charged()
        reject = failing and (not automatic_success or calls.count("provider-fail") == 0)
        calls.append("provider-fail" if reject else "provider-closed")
        if reject:
            failure = RuntimeError(close_error)
            provider_failures.append(failure)
            raise failure

    def tokenizer():
        nonlocal prepared, floor, ledger_token
        prepared = lease._request_owner
        assert prepared in lease._request_reservations and lease._request_busy
        prepared._reserve_metadata(65536)
        floor = prepared._metadata_owner
        ledger_token = floor._token
        real_refund = floor.close

        def refund():
            assert "provider-closed" in calls
            real_refund()
            calls.append("refund")

        monkeypatch.setattr(floor, "close", refund)
        return SimpleNamespace(close=close_provider)

    lease = _active_request_lease(experiment, monkeypatch, tokenizer=tokenizer)
    resource = _LeaseResponses(lease, sdk.ResponsesResource(core))
    entered = threading.Event()

    def material(body, messages, descriptor, *, admitted_prompt, **kwargs):
        assert admitted_prompt[1] is admitted["ids"] and admitted_prompt[2] is prepared
        assert responses._prepared_prompt_request.get() is prepared
        yield sdk.ResponseEvent.from_dict({"type": "response.output_text.delta", "delta": "x"})
        if scenario == "cancel":
            entered.set()
            assert prepared_cancellation.get().event.wait(5)
            raise producer_cancel

    core._owned_transformer_events = material

    def charged():
        assert capacity._owners[ledger_token] == 65536
        assert prepared._metadata_owner is floor and not prepared._closed
        assert lease._request_owner is prepared and lease._request_busy
        assert "refund" not in calls

    if async_delivery:
        async def check():
            nonlocal failing
            adapter = sdk.AsyncResponsesResource(resource)
            stream = await adapter.create(**body)
            charged()
            if scenario != "never":
                assert (await stream.__anext__()).delta == "x"
            if scenario == "cancel":
                pending = asyncio.create_task(stream.__anext__())
                assert await asyncio.to_thread(entered.wait, 5)
                pending.cancel("caller cancelled stream read")
                with pytest.raises(BaseExceptionGroup, match="control-flow collision") as cancelled:
                    await pending
                cancellations, cleanup = cancelled.value.split(asyncio.CancelledError)
                assert any(error is producer_cancel for error in cancellations.exceptions)
                assert any(str(error) == "caller cancelled stream read" for error in cancellations.exceptions)
                assert cleanup is not None and all(type(error) is RuntimeError and str(error) == close_error
                                                   for error in cleanup.exceptions)
                charged()
            with pytest.raises(RuntimeError, match=close_error) as first_close:
                await stream.aclose()
            if automatic_success:
                # Fallback retired the prepared input, but the failed delivery
                # generation still needs an explicit close retry.
                assert first_close.value is provider_failures[0]
                assert calls == ["provider-fail", "provider-closed", "refund"]
                assert ledger_token not in capacity._owners and prepared._closed
                assert resource._delivery_resources_pending()
            else:
                charged()
                failing = False
            # Retry finishes delivery retirement and reports the earlier
            # failure. The next close acknowledges completed retirement.
            with pytest.raises(RuntimeError, match=close_error) as retry:
                await stream.aclose()
            if automatic_success:
                assert retry.value is first_close.value
            assert prepared._closed and ledger_token not in capacity._owners
            assert lease._request_owner is None and not resource._delivery_resources_pending()
            await stream.aclose()
            assert not adapter._deliveries and not adapter._failed_deliveries
        asyncio.run(check())
    else:
        stream = resource.create(**body)
        charged()
        if scenario != "never":
            assert next(stream).delta == "x"
        with pytest.raises(RuntimeError, match=close_error):
            stream.close()
        charged()
        failing = False
        stream.close()
    assert ledger_token not in capacity._owners and floor._closed and prepared._closed
    assert calls.index("refund") > calls.index("provider-closed")
    assert calls.count("refund") == 1
    assert lease._requests == 1 and lease._request_owner is None and not lease._request_busy
    assert not core._input_events and not resource._delivery_resources_pending()


def test_actual_async_adapter_cancel_keeps_real_lease_reservation_until_provider_closes(experiment, monkeypatch):
    _assert_real_lease_floor(experiment, monkeypatch, scenario="cancel", async_delivery=True)


def test_actual_async_second_automatic_close_success_may_refund_after_success(experiment, monkeypatch):
    _assert_real_lease_floor(experiment, monkeypatch, scenario="partial", async_delivery=True, automatic_success=True)


@pytest.mark.parametrize("removed", ["directory", "config"])
@pytest.mark.parametrize("allow_config_only", [False, True])
def test_absolute_hf_disappearance_after_preview_never_enters_hub_resolver(
        experiment, tmp_path, monkeypatch, removed, allow_config_only):
    from pllm import model_loader
    from pllm.runtime.prompt_input import admit_input
    from pllm.runtime.response_execution import preflight_token_source
    root = tmp_path / "local"
    root.mkdir()
    config = root / "config.json"
    config.write_text('{"vocab_size":8}')
    model = pllm.Model.hf(str(root), model_id="m", revision="pinned", local_files_only=False)
    selected = experiment.with_params(pipeline__model=model)
    admitted = admit_input({"kind": "token_ids", "ids": [7]}, selected.budget)
    preflight_token_source(selected, (admitted,))
    if removed == "directory":
        root.rename(tmp_path / "moved")
    else:
        config.unlink()
    monkeypatch.setattr(model_loader, "resolve_huggingface_source",
        lambda *a, **k: pytest.fail("absolute HF failure must never resolve Hub"))
    monkeypatch.setattr(model_loader, "_source_lock",
        lambda *a, **k: pytest.fail("missing local source must fail before lock/material"))
    with pytest.raises(model_loader.ModelLoadError, match="absolute local"):
        model_loader.resolve_model(model, allow_config_only=allow_config_only)


def test_absolute_hf_valid_config_only_path_preserves_original_model_lock_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pllm import model_loader
    root = tmp_path / "local"
    root.mkdir()
    (root / "config.json").write_text('{"vocab_size":8}')
    model = pllm.Model.hf(str(root), model_id="m", revision="pinned", local_files_only=True)
    seen = []
    manifest = SimpleNamespace(metadata={})
    def load(path, **kwargs):
        seen.append(("manifest", path, kwargs))
        return manifest
    def lock(path, original):
        assert original is model
        seen.append(("lock", path, original))
        return "a" * 64, "b" * 64, {"files": [{"path": "config.json", "size": 16}]}
    monkeypatch.setattr(model_loader, "load_hf_directory", load)
    monkeypatch.setattr(model_loader, "_source_lock", lock)
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", lambda *a, **k: pytest.fail("Hub on absolute locator"))
    resolved = model_loader.resolve_model(model, allow_config_only=True)
    assert resolved.model is model and resolved.path == root.resolve()
    assert seen[0][2] == {"model_id": "m", "source_format": "huggingface"}
    assert manifest.metadata["model_spec"] == model.to_spec() and manifest.metadata["config_only"] is True


def test_relative_hf_ordinary_loader_keeps_legacy_hub_dispatch(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pllm import model_loader
    model = pllm.Model.hf("org/model", model_id="m", revision="pinned", local_files_only=True)
    seen = []
    def hub(locator, **kwargs):
        seen.append((locator, kwargs))
        return SimpleNamespace(path=tmp_path, model_id="m")
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", hub)
    monkeypatch.setattr(model_loader, "load_hf_directory", lambda *a, **k: SimpleNamespace(metadata={}))
    monkeypatch.setattr(model_loader, "_source_lock", lambda *a: ("a" * 64, "b" * 64, {"files": []}))
    model_loader.resolve_model(model, token="credential", allow_config_only=False)
    assert seen == [("org/model", {"model_id": "m", "revision": "pinned", "token": "credential",
                                 "cache_dir": None, "local_files_only": True})]


@pytest.mark.parametrize("kind,locator", [("huggingface", "org/model"), ("huggingface", "./local"),
    ("safetensors", "/local/model"), ("vllm", "/local/model"), ("tiny", "qwen2")])
def test_narrow_token_source_policy_rejects_before_capture_or_preview(experiment, monkeypatch, kind, locator):
    from pllm.runtime import prompt_input, response_execution
    model = pllm.Model(locator, kind=kind, model_id="m")
    selected = experiment.with_params(pipeline__model=model)
    p = BenchmarkTarget.response(selected, local_dispatch=True).to_spec()["parameters"]
    monkeypatch.setattr(prompt_input, "admit_input", lambda *a, **k: pytest.fail("unsupported source reached capture"))
    with pytest.raises(ValueError, match="absolute local Hugging Face"):
        response_execution.preflight_response_inputs(p, {"prompt": {"kind": "token_ids", "ids": [1]}})


@pytest.mark.parametrize("caller", ["memory", "topology"])
def test_missing_absolute_hf_actual_caller_paths_never_resolve_hub(experiment, tmp_path, monkeypatch, caller):
    from types import SimpleNamespace
    from pllm import model_loader
    from pllm.runtime import benchmark_memory, servers
    model = pllm.Model.hf(str(tmp_path / "missing"), model_id="m")
    selected = experiment.with_params(pipeline__model=model)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        pressure="normal", available=1 << 30, reserve=0, total=2 << 30, swap_used=0))
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", lambda *a, **k: pytest.fail("missing absolute source reached Hub"))
    if caller == "memory":
        with pytest.raises((model_loader.ModelLoadError, benchmark_memory.BenchmarkMemoryError)):
            benchmark_memory.execution_memory_admission(selected, backend="native", max_input_tokens=2,
                                                       max_output_tokens=2)
    elif caller == "topology":
        monkeypatch.setattr(servers.subprocess, "Popen", lambda *a, **k: pytest.fail("missing source launched a role"))
        topology = None
        try:
            with pytest.raises((model_loader.ModelLoadError, servers.TopologyError, benchmark_memory.BenchmarkMemoryError)):
                topology = servers.build_roles(selected)
                topology.start()
        finally:
            if topology is not None:
                topology.close()


def test_token_shape_hostile_key_subclass_rejected_without_hash_or_comparison_hooks():
    from pllm.runtime.prompt_input import admit_input
    calls = []
    class Key(str):
        def __hash__(self):
            calls.append("hash")
            return super().__hash__()
        def __eq__(self, other):
            calls.append("eq")
            return super().__eq__(other)
        def __ne__(self, other):
            calls.append("ne")
            return super().__ne__(other)
    raw = {"kind": "token_ids", Key("ids"): [1]}
    calls.clear()
    with pytest.raises(ValueError, match="exactly"):
        admit_input(raw, _id_budget())
    assert calls == []


def test_symbolic_directory_token_source_rejected_before_metadata_reader(experiment, tmp_path, monkeypatch):
    from pllm.runtime import tokenizer_admission
    from pllm.runtime.prompt_input import admit_input
    from pllm.runtime.response_execution import preflight_token_source
    root, link = tmp_path / "root", tmp_path / "link"
    root.mkdir()
    link.symlink_to(root, target_is_directory=True)
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(link), model_id="m"))
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, selected.budget)
    monkeypatch.setattr(tokenizer_admission, "_read_named", lambda *a, **k: pytest.fail("symbolic source reached metadata read"))
    with pytest.raises(ValueError, match="absolute existing"):
        preflight_token_source(selected, (admitted,))


@pytest.mark.parametrize("entry", ["direct", "suite"])
@pytest.mark.parametrize("resource_path", [False, True])
def test_controller_actual_ipc_serialization_keeps_owned_ids_after_original_mutation(
        experiment, tmp_path, monkeypatch, request, resource_path, entry):
    from types import SimpleNamespace
    from pllm.metrics import benchmark_runner
    from pllm.runtime import benchmark_memory, client_process_usage
    from pllm._benchmark_contract import digest
    from pllm._benchmark_worker import PROTOCOL
    from pllm.metrics import Scenario
    import psutil
    resources = request.getfixturevalue("resource_scope") if resource_path else None
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    case = BenchmarkCase("snapshot", BenchmarkTarget.response(selected, local_dispatch=True,
        scenario=Scenario.cold(max_output_tokens=2)))
    raw = {"prompt": {"kind": "token_ids", "ids": [1, 7]}}
    dispatch = benchmark_runner._response_dispatch_spec
    serialized, order = [], []
    def mutate_after_preflight(*args):
        spec = dispatch(*args)
        raw["prompt"]["ids"][:] = [True] * 10000
        return spec
    monkeypatch.setattr(benchmark_runner, "_response_dispatch_spec", mutate_after_preflight)
    sample = measurement(tmp_path)
    sample.run(lambda index: None)
    sample.metric("target.latency", sample.samples[0]["duration_seconds"])
    sample.oracle = {"kind": "fixture_completion", "outcome": "passed", "checked_values": 1}
    sample.admission.update(admitted=True, required_bytes=1, host_headroom_bytes=1)
    sample.comparison.update({key: digest({"fixture": key}) for key in sample.comparison})
    reply = json.dumps(dict(protocol=PROTOCOL, status="completed", samples=sample.samples,
        metrics=sample.metrics, oracle=sample.oracle, admission=sample.admission,
        comparison=sample.comparison)).encode()
    def communicate(body, **kwargs):
        serialized.append(json.loads(body))
        return reply, b""
    process = SimpleNamespace(pid=123, returncode=0, communicate=communicate)
    monkeypatch.setattr(client_process_usage, "client_popen_factory", lambda factory: lambda *a, **k: process)
    monkeypatch.setattr(client_process_usage, "finalize_client_payload", lambda *a: order.append("finalize"))
    monkeypatch.setattr(benchmark_runner, "_interpreter", lambda python: "never-executed")
    monkeypatch.setattr(benchmark_runner, "_stop", lambda process: order.append("retire"))
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(children=lambda **kwargs: []))
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(reserve=0, swap_used=0, available=1 << 30))
    monkeypatch.setattr(benchmark_memory, "MemoryWatchdog", lambda *a, **k: SimpleNamespace(start=lambda: None, close=lambda: None))
    if resources is not None:
        # Mock the process boundary while preserving controlled setup and finalizers.
        monkeypatch.setattr(resources, "launch", lambda factory, *a, **k: factory(*a, **k))
        monkeypatch.setattr(resources, "communicate",
            lambda child, body, **kwargs: child.communicate(body, **kwargs))
        retire = resources.retire
        def retire_worker(**kwargs):
            retire(**kwargs)
            order.append("retire")
        monkeypatch.setattr(resources, "retire", retire_worker)
    sampling = Sampling(processes=1, resource_policy=resources.policy if resources is not None else None)
    if entry == "suite":
        def inspect(*args, **kwargs):
            # Suite already admitted/captured input; leave actual _execute and
            # its real envelope serializer in place after this hostile mutation.
            raw["prompt"]["ids"][:] = [True] * 10000
            attributes = {"fixture": "controller-ipc"}
            return {"digest": digest(attributes), "attributes": attributes}
        monkeypatch.setattr(benchmark_runner, "inspect_build", inspect)
        run = benchmark_runner._benchmark_suite(BenchmarkSuite((case,), sampling), inputs={case.name: raw},
            _resources=resources)
        document = run.to_dict()
        assert document["complete"] is True and document["results"][0]["status"] == "completed"
        if resources is not None:
            assert resources.monitor_joined and resources.finished
    else:
        def execute():
            return benchmark_runner._execute(case, sampling, raw, b"a" * 32, tmp_path,
                _resources=resources)
        if resources is None:
            payload = execute()
        else:
            # Direct dispatch borrows the caller's scope; the caller owns handoff.
            scope_entry = resources._scopefull
            try:
                resources.start()
                payload = resources._action(scope_entry.records["result"], execute)
                resources.finish()
                resources._success_handoff()
            except BaseException as error:
                scope_entry.fail(error)
                raise
        assert payload["status"] == "completed"
    assert order == ["retire", "finalize"] and len(serialized) == 1
    assert serialized[0]["inputs"]["prompt"] == {"kind": "token_ids", "ids": [1, 7]}
    assert set(serialized[0]["inputs"]) == {"prompt"}
    from pllm.configuration import Experiment
    transported = serialized[0]["target"]["parameters"]["model"]["experiment"]
    assert Experiment.from_spec(transported).canonical_bytes() == selected.canonical_bytes()
    identity = serialized[0]["target"]["parameters"]["model"]["_input_identity"]
    assert identity == {"canonical": selected.canonical_bytes().decode(), "profile": selected.pipeline.profile}


@pytest.mark.parametrize("update", ["noop", "root", "label"])
def test_local_target_parameter_updates_establish_explicit_identity_and_reject_old_inputs(
        experiment, tmp_path, monkeypatch, update):
    from pllm.metrics import Scenario
    from pllm.runtime.response_execution import preflight_response_inputs
    from pllm.runtime import prompt_input
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    original = BenchmarkTarget.response(selected, local_dispatch=True, scenario=Scenario.cold(max_output_tokens=2))
    old = preflight_response_inputs(original.to_spec()["parameters"], {"prompt": {"kind": "token_ids", "ids": [1]}})
    changes = {"deployment__root": selected.deployment.root}
    if update == "root":
        changes["deployment__root"] = str(tmp_path / "new-root")
    elif update == "label":
        changes["pipeline__profile"] = "new-construction-label"
    target = BenchmarkTarget.from_spec(original.with_params(**changes).to_spec())
    fresh = preflight_response_inputs(target.to_spec()["parameters"], {"prompt": {"kind": "token_ids", "ids": [1]}})
    assert fresh.label == changes.get("pipeline__profile", selected.pipeline.profile)
    if update == "noop":
        assert target.digest == original.digest
        replay = preflight_response_inputs(target.to_spec()["parameters"], old)
        assert replay["prompt"]["ids"] is old["prompt"]["ids"]
    else:
        if update == "label":
            assert fresh.canonical == old.canonical
        monkeypatch.setattr(prompt_input, "admit_input", lambda *a, **k: pytest.fail("recaptured old owned input"))
        with pytest.raises(ValueError, match="changed after input capture"):
            preflight_response_inputs(target.to_spec()["parameters"], old)
        assert old["prompt"]["ids"] == (1,) and old.label == selected.pipeline.profile


def test_genuine_none_construction_profile_roundtrips_and_admits(experiment, tmp_path):
    from pllm.metrics import Scenario
    from pllm.runtime.response_execution import preflight_response_inputs
    selected = experiment.with_params(pipeline=pllm.Pipeline(
        model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"),
        components=experiment.pipeline.components, profile=None))
    target = BenchmarkTarget.response(selected, local_dispatch=True, scenario=Scenario.cold(max_output_tokens=2))
    target = BenchmarkTarget.from_spec(target.with_params(deployment__root=selected.deployment.root).to_spec())
    owned = preflight_response_inputs(target.to_spec()["parameters"], {"prompt": {"kind": "token_ids", "ids": [1]}})
    assert owned.label is None and owned.experiment.pipeline.profile is None
    assert target.to_spec()["parameters"]["model"]["_input_identity"]["profile"] is None


@pytest.mark.parametrize("indexed,complete", [(False, False), (True, False), (False, True), (True, True)])
def test_absolute_hf_full_load_reuses_existing_completeness_gate_before_manifest_or_lock(
        tmp_path, monkeypatch, indexed, complete):
    from types import SimpleNamespace
    from pllm import model_loader
    from pllm.runtime import hf_hub
    root = tmp_path / "local"
    root.mkdir()
    (root / "config.json").write_text('{"vocab_size":8}')
    if indexed:
        (root / "model.safetensors.index.json").write_text('{"weight_map":{"w":"missing.safetensors"}}')
    if complete:
        (root / ("missing.safetensors" if indexed else "model.safetensors")).write_bytes(b"")
    model = pllm.Model.hf(str(root), model_id="m", revision="pinned", local_files_only=False)
    calls = []
    completeness = hf_hub._is_complete_snapshot
    def gate(path, **kwargs):
        calls.append("completeness")
        return completeness(path, **kwargs)
    monkeypatch.setattr(hf_hub, "_is_complete_snapshot", gate)
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", lambda *a, **k: pytest.fail("absolute HF Hub fallback"))
    manifest = SimpleNamespace(metadata={})
    def load(path, **kwargs):
        assert complete
        calls.append("manifest")
        return manifest
    def lock(path, original):
        assert complete and original is model and path == root.resolve()
        calls.append("lock")
        return "a" * 64, "b" * 64, {"files": [{"path": "model.safetensors", "size": 0}]}
    monkeypatch.setattr(model_loader, "load_hf_directory", load)
    monkeypatch.setattr(model_loader, "_source_lock", lock)
    if complete:
        resolved = model_loader.resolve_model(model, allow_config_only=False)
        assert resolved.model is model and manifest.metadata["model_spec"] == model.to_spec()
        assert calls == ["completeness", "manifest", "lock"]
    else:
        with pytest.raises(model_loader.ModelLoadError, match="incomplete"):
            model_loader.resolve_model(model, allow_config_only=False)
        assert calls == ["completeness"]


@pytest.fixture
def recording_private_traces(monkeypatch, caplog):
    import logging
    caplog.set_level(logging.DEBUG)
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON
    provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    exporter._test_tracer_provider = provider
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    try:
        yield exporter
    finally:
        provider.shutdown()


def _assert_private_ids_absent(value, ids=(17, 29)):
    import json
    if isinstance(value, dict):
        assert value.get("kind") != "token_ids" and "ids" not in value
        for item in value.values():
            _assert_private_ids_absent(item, ids)
    elif isinstance(value, (list, tuple)):
        assert tuple(value) != tuple(ids)
        for item in value:
            _assert_private_ids_absent(item, ids)
    elif isinstance(value, str):
        assert value != "token_ids"
        for secret in ('"token_ids"', "'token_ids'", "SENSITIVE_INPUT_MARKER", str(list(ids)), str(tuple(ids)),
                       json.dumps(list(ids), separators=(",", ":"))):
            assert secret not in value


@pytest.mark.parametrize("fail_backend", [False, "ids_only", "tagged"])
def test_actual_local_token_run_keeps_input_private_during_snapshot_and_in_reports(
        experiment, tmp_path, monkeypatch, fail_backend, recording_private_traces, caplog):
    import asyncio
    import hashlib
    import threading
    import time
    from contextlib import ExitStack
    from types import SimpleNamespace
    from anyio.from_thread import start_blocking_portal
    from fastapi.testclient import TestClient
    from pllm.runtime import dashboard, response_execution, benchmark_cli, client as sdk, telemetry
    from pllm.deployment.execution import _LeaseResponses
    from pllm.runtime.prompt_input import bind_input, check_input_binding, retain_source_preview
    root = tmp_path / "local"
    root.mkdir()
    (root / "config.json").write_text('{"vocab_size":32}')
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(tmp_path / "local"), model_id="m"))
    preview = response_execution.preflight_token_source
    core, body, prepared, admitted, calls = _prepared_sdk_harness(selected, monkeypatch,
        ids=(17, 29), vocab_size=32, max_output_tokens=1)
    monkeypatch.setattr(response_execution, "preflight_token_source", preview)
    app = dashboard.create_dashboard_app(dashboard.DashboardConfig("127.0.0.1", 8000, None, "m", 1,
        experiment=selected, capture_output_digest=True, history_path=tmp_path / "privacy.sqlite"))
    runtime = app.state.dashboard_runtime
    runtime._set(phase="ready")
    runtime._topology = SimpleNamespace(started=True, closed=False, statuses=(), requires_preparation=False,
        is_healthy=lambda: True)
    binding = retain_source_preview(bind_input(selected, selected, admitted), preview(selected, (admitted,)))
    runtime._input_bindings = (binding,)
    core.evict_response = lambda value: calls.append("evict")
    # The prepared SDK fixture already owns prompt admission. Supply only the
    # lease seat custody; keep real delivery registration and retirement below.
    def reserve_request(*, _delivery=None):
        from pllm.runtime.client import _authenticate_delivery
        if _delivery is not None:
            assert _delivery.owner._lease is lease
            _authenticate_delivery(_delivery.owner, _delivery)
        with lease._lock:
            assert lease._request_owner is None and not prepared._closed
            lease._request_owner = prepared
            if _delivery is not None:
                assert _delivery.reservation is None
                _delivery.reservation = prepared
        return prepared
    def admit_request(kwargs):
        from pllm.runtime.client import _delivery_context
        delivery = _delivery_context.get()
        if delivery is None:
            reserve_request()
        else:
            assert delivery.owner._lease is lease and delivery.reservation is prepared
        assert lease._request_owner is prepared
        lease._requests += 1
        return prepared
    def finish_request_owner(owner):
        assert owner is prepared
        owner.close_unclaimed()
        with lease._lock:
            assert owner._closed
            assert lease._request_owner is None or lease._request_owner is owner
            lease._request_owner = None
    lease = SimpleNamespace(_lock=threading.Lock(), _delivery_responses=set(),
        _result=SimpleNamespace(experiment=selected), _requests=0,
        _request_owner=None, _state="active", _cleanup_complete=False,
        _reserve_request=reserve_request, _admit_request=admit_request,
        _finish_request_owner=finish_request_owner)
    runtime._client = SimpleNamespace(tokenizer_scope=core.tokenizer_scope, privacy_audit=SimpleNamespace(),
        responses=_LeaseResponses(lease, sdk.ResponsesResource(core)), _core=core)
    entered, release, progressed = threading.Event(), threading.Event(), threading.Event()
    backend, observed, results, errors, run_ids = core._owned_transformer_events, [], [], [], []
    def material(request, messages, descriptor, **kwargs):
        assert request["input"]["ids"] is admitted["ids"]
        assert kwargs["admitted_prompt"][1] is admitted["ids"]
        check_input_binding(request["input"], selected, binding)
        assert request.get("metadata") is None
        observed.append(descriptor.get("metadata", {}))
        run_ids.append(runtime._active_run.run_id)
        entered.set()
        progressed.set()
        assert release.wait(5)
        protocol = telemetry.start_protocol_span("material", 2, 1)
        if fail_backend:
            failure = RuntimeError(repr(list(admitted["ids"])) if fail_backend == "ids_only"
                                   else repr(request["input"]) + " SENSITIVE_INPUT_MARKER")
            protocol.record_exception(failure)
            protocol.end()
            raise failure
        protocol.end()
        yield from backend(request, messages, descriptor, **kwargs)
    core._owned_transformer_events = material
    monkeypatch.setattr(response_execution.time, "sleep", lambda seconds: None)
    unexpected = []
    def run():
        try:
            results.append(benchmark_cli._run_once(client, SimpleNamespace(poll=lambda: None),
                prompt=admitted, max_output_tokens=1, timeout_seconds=10, capture_output_digest=True,
                local_runtime=runtime))
        except benchmark_cli.LoopbackBenchmarkError as error:
            errors.append(error)
        except BaseException as error:
            unexpected.append(error)
        finally:
            progressed.set()
    thread = threading.Thread(target=run)
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    portals = ExitStack()
    supervisor = None
    no_input = _assert_private_ids_absent
    try:
        # Borrow a real request loop without running ASGI lifespan/model startup.
        portal = portals.enter_context(start_blocking_portal())
        async def bind_loop():
            runtime._asgi_loop = asyncio.get_running_loop()
            runtime._asgi_thread = threading.get_ident()
        portal.call(bind_loop)
        client.portal = portal
        supervisor = portal.start_task_soon(runtime._supervise_lifecycle)
        thread.start()
        assert progressed.wait(5), "local benchmark neither entered material nor returned"
        if unexpected:
            raise unexpected[0]
        assert entered.is_set(), errors
        live = client.get("/api/snapshot")
        assert live.status_code == 200
        no_input(live.json())
        assert runtime._state["prompt"] is None
        assert lease._request_owner is prepared
        assert runtime._client.responses in lease._delivery_responses
        release.set()
        thread.join(5)
        if unexpected:
            raise unexpected[0]
        assert not thread.is_alive() and len(run_ids) == 1
        no_input(client.get("/api/snapshot").json())
        saved = runtime.history.get(run_ids[0])
        assert saved is not None
        no_input(saved)
        if fail_backend:
            assert saved["status"] == "failed" and not results and len(errors) == 1
            import traceback
            assert errors[0].__cause__ is None and errors[0].__context__ is None
            no_input("".join(traceback.format_exception(errors[0])))
            assert saved["failure"]["type"] == "private_input_error"
        else:
            assert not errors and len(results) == 1 and saved["status"] == "completed"
            record = results[0]
            assert record["tokens"] == {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3, "authoritative": True}
            report = benchmark_cli.build_loopback_report(model_id="m", tiny=False,
                max_output_tokens=1, warmup_runs=[], runs=[record], capture_output_digest=True)
            assert report["schema_version"] == benchmark_cli.REPORT_SCHEMA
            assert report["configuration"]["model_id"] == "m"
            assert report["configuration"]["max_output_tokens"] == 1
            assert report["runs"] == [record] and report["summary"]["completed_runs"] == 1
            # The terminal response has no output items, even though it streamed a delta.
            assert report["runs"][0]["generation"]["output_text_digest"] == hashlib.sha256(b'""').hexdigest()
            import json
            no_input(report)
            no_input(json.dumps(report, allow_nan=False))
        no_input(observed)
        spans = recording_private_traces.get_finished_spans()
        assert any(span.name == "pllm.chat" for span in spans)
        assert any(span.name == "pllm.prepared_linear" for span in spans)
        for span in spans:
            no_input(span.to_json())
        no_input(caplog.text)
        assert calls.count("claim") == 1 and prepared._closed
        assert lease._requests == 1 and lease._request_owner is None
        assert not runtime._client.responses._delivery_resources_pending()
    finally:
        release.set()
        try:
            if thread.ident is not None:
                thread.join(5)
                assert not thread.is_alive()
        finally:
            runtime._supervisor_stopped = True
            try:
                if supervisor is not None:
                    from pllm.runtime.planned_client import _resolve_owned
                    _resolve_owned(supervisor.result(timeout=5))
            finally:
                client.portal = None
                client.close()
                portals.close()
                runtime.history.close()
                prepared.close()


def test_deferred_preview_success_then_directory_disappearance_at_actual_resolver_never_uses_hub(
        experiment, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pllm import model_loader
    from pllm.runtime.client import RuntimeClient
    from pllm.runtime.prompt_input import admit_input
    root = tmp_path / "local"
    root.mkdir()
    (root / "config.json").write_text('{"vocab_size":8}')
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(root), model_id="m"))
    core = RuntimeClient.__new__(RuntimeClient)
    core._input_experiment, core.experiment = selected, SimpleNamespace(model="m")
    admitted = admit_input({"kind": "token_ids", "ids": [1]}, selected.budget)
    resolver, entered = model_loader.resolve_model, []
    def disappear_after_preview(model, **kwargs):
        # Actual SDK preview/recheck already succeeded before its resolver call.
        assert root.is_dir() and model is selected.pipeline.model
        entered.append(kwargs)
        root.rename(tmp_path / "moved")
        return resolver(model, **kwargs)
    monkeypatch.setattr(model_loader, "resolve_model", disappear_after_preview)
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", lambda *a, **k: pytest.fail("deferred Hub fallback"))
    monkeypatch.setattr(model_loader, "load_hf_directory", lambda *a, **k: pytest.fail("manifest after disappearance"))
    with pytest.raises(model_loader.ModelLoadError, match="absolute local"):
        core._token_input_source("m", admitted)
    assert entered == [{"allow_config_only": True}]


def test_authenticated_attachment_rejects_second_forward_wrong_owner_and_sdk_replay(experiment, monkeypatch):
    from contextvars import copy_context
    from pllm.runtime import responses, client as sdk
    core, body, prepared, admitted, calls = _prepared_sdk_harness(experiment, monkeypatch)
    context = copy_context()
    other = responses._PreparedPromptUse._empty()
    try:
        context.run(responses._attach_prepared_prompt, prepared)
        with pytest.raises(responses.ResponsesError, match="attached"):
            context.run(responses._claim_prepared_for_execution, other)
        assert context.run(responses._claim_prepared_for_execution, prepared) is prepared
        with pytest.raises(responses.ResponsesError, match="attached"):
            context.run(responses._claim_prepared_for_execution, prepared)
    finally:
        prepared.close()
        other.close()
    core, body, prepared, admitted, calls = _prepared_sdk_harness(experiment, monkeypatch)
    token = responses._prepared_prompt_request.set(prepared)
    try:
        stream = sdk.ResponsesResource(core).create(**body)
        with pytest.raises(responses.ResponsesError, match="prepared prompt already attached or retired"):
            sdk.ResponsesResource(core).create(**body)
        assert prepared._claimed and not prepared._used and "material" not in calls
        stream.close()
        assert prepared._used and prepared._closed and "material" not in calls
    finally:
        responses._prepared_prompt_request.reset(token)
        prepared.close()


def test_private_protocol_spans_keep_creation_policy_across_threads_and_legacy_records_errors(
        recording_private_traces, caplog):
    from concurrent.futures import ThreadPoolExecutor
    from opentelemetry.trace import Status, StatusCode
    from pllm.runtime import telemetry
    original = RuntimeError("[17, 29] SENSITIVE_INPUT_MARKER")
    with telemetry.private_input_telemetry():
        span = telemetry.start_protocol_span("private-stage", 7, 3)
    def later():
        assert telemetry._private_input.get() is False
        span.record_exception(original, attributes={"diagnostic": str(original)}, timestamp=29, escaped=True)
        span.set_attribute("diagnostic", str(original))
        span.set_attribute("pllm.inference_client.bytes", 11)
        span.set_status(Status(StatusCode.ERROR, str(original)))
        span.end()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(later).result()
    private, = recording_private_traces.get_finished_spans()
    assert private.attributes["pllm.client_preparation.bytes"] == 7
    assert private.attributes["pllm.inference_client.bytes"] == 11
    assert private.events and private.status.status_code is StatusCode.ERROR
    _assert_private_ids_absent(private.to_json())
    _assert_private_ids_absent(caplog.text)
    recording_private_traces.clear()
    public = telemetry.start_protocol_span("legacy", 7, 3)
    assert not isinstance(public, telemetry._PrivateProtocolSpan)
    public.record_exception(RuntimeError("legacy-text-original-error"))
    public.end()
    legacy, = recording_private_traces.get_finished_spans()
    assert "legacy-text-original-error" in legacy.to_json()


def test_private_preparation_window_preserves_original_failure_and_sanitizes_recording(
        recording_private_traces, caplog):
    from pllm.runtime.preparation_window import run_preparation_window
    from pllm.runtime import telemetry
    original = RuntimeError("[17,29] SENSITIVE_INPUT_MARKER")
    calls = []
    def prepare(item):
        assert telemetry._private_input.get()
        span = telemetry.start_protocol_span("prepare", 9, 0, phase="preparation")
        try:
            raise original
        except RuntimeError as error:
            span.record_exception(error)
            raise
        finally:
            span.end()
    before = telemetry.local_stage_body_snapshot().get(("client", "preparation", "private-unit"), 0)
    with telemetry.private_input_telemetry():
        telemetry.record_protocol_bytes("client", "preparation", 9, "private-unit")
        with pytest.raises(RuntimeError) as caught:
            run_preparation_window([1], width=2, cost=lambda item: 4096, prepare=prepare,
                accept=lambda value: pytest.fail("accepted failed prep"), abort=lambda: calls.append("abort"),
                discard=lambda value: calls.append("discard"), cancelled=lambda: False)
    assert caught.value is original and calls == ["abort"]
    assert telemetry.local_stage_body_snapshot()[("client", "preparation", "private-unit")] == before + 9
    spans = recording_private_traces.get_finished_spans()
    assert spans and spans[0].events
    for span in spans:
        _assert_private_ids_absent(span.to_json())
    _assert_private_ids_absent(caplog.text)


@pytest.mark.parametrize("bridge", ["sender", "refill"])
def test_owned_sender_and_refill_jobs_capture_only_private_policy(bridge, recording_private_traces, caplog):
    import threading
    from contextvars import ContextVar
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from pllm.runtime import client as sdk, telemetry
    owner = ContextVar("test_untransferred_admission_owner", default=None)
    original = RuntimeError("[17, 29] SENSITIVE_INPUT_MARKER")
    def job(*args):
        assert telemetry._private_input.get() and owner.get() is None
        span = telemetry.start_protocol_span(bridge, 4, 2)
        span.record_exception(original)
        span.end()
        raise original
    token = owner.set(object())
    try:
        if bridge == "sender":
            channel = sdk._Channel.__new__(sdk._Channel)
            channel.mode, channel._send_pool = "websocket", None
            channel.socket = SimpleNamespace(send=job, recv=lambda **kwargs: b"r", close=lambda: None)
            channel._connect = lambda: None
            with telemetry.private_input_telemetry(), pytest.raises(RuntimeError) as caught:
                channel.exchange_many([b"x"])
            assert caught.value is original
        else:
            core = sdk.RuntimeClient.__new__(sdk.RuntimeClient)
            core._activity_lock, core._closing, core._foreground_active = threading.RLock(), False, 0
            core.background_inventory_refill, core._background_refill = True, job
            state = SimpleNamespace(privacy_mode="public", prepared_inventory=object(), active_prepared_responses=0,
                prepared_inventory_spare=None, refill_in_progress=False, refill_future=None)
            with ThreadPoolExecutor(max_workers=1) as pool:
                core._provider_executor = pool
                with telemetry.private_input_telemetry():
                    core._schedule_idle_refill_locked("m", state)
                with pytest.raises(RuntimeError) as caught:
                    state.refill_future.result()
                assert caught.value is original
    finally:
        owner.reset(token)
    for span in recording_private_traces.get_finished_spans():
        _assert_private_ids_absent(span.to_json())
    assert recording_private_traces.get_finished_spans()
    _assert_private_ids_absent(caplog.text)


def test_private_http_instrumentation_is_suppressed_but_legacy_errors_are_recorded(
        recording_private_traces, caplog):
    import httpx
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from pllm.runtime import telemetry
    private_error, legacy_error = RuntimeError("[17,29] SENSITIVE_INPUT_MARKER"), RuntimeError("legacy-http-error")
    current = [private_error]
    def handler(request):
        raise current[0]
    client = httpx.Client(transport=httpx.MockTransport(handler))
    HTTPXClientInstrumentor.instrument_client(client, tracer_provider=recording_private_traces._test_tracer_provider)
    try:
        with telemetry.private_input_telemetry(), pytest.raises(RuntimeError) as caught:
            client.get("http://example.invalid/private")
        assert caught.value is private_error and not recording_private_traces.get_finished_spans()
        _assert_private_ids_absent(caplog.text)
        current[0] = legacy_error
        with pytest.raises(RuntimeError) as caught:
            client.get("http://example.invalid/legacy")
        assert caught.value is legacy_error
        spans = recording_private_traces.get_finished_spans()
        assert spans and any("legacy-http-error" in span.to_json() for span in spans)
    finally:
        HTTPXClientInstrumentor.uninstrument_client(client)
        client.close()


def test_legacy_text_group_deferred_absolute_hf_disappearance_fails_before_material(
        experiment, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pllm.configuration import Experiment
    from pllm.metrics import Scenario
    from pllm import metrics, model_loader
    from pllm.runtime import benchmark_response_group, response_execution, servers
    root = tmp_path / "local"
    root.mkdir()
    (root / "config.json").write_text('{"vocab_size":32}')
    selected = experiment.with_params(pipeline__model=pllm.Model.hf(str(root), model_id="m"))
    target = BenchmarkTarget.response(selected, scenario=Scenario.cold(max_output_tokens=2), concurrent_requests=2)
    p = target.to_spec()["parameters"]
    admission = {"admitted": True, "candidates": {"native": {"required_host_bytes": 4096}},
        "estimate": {"concurrent_response_bound": 1, "compiled_input_bound": 128, "max_output_tokens": 2,
            "allocation_slack_percent": 25, "tensor_storage": "full_kv_bounded_live_roots_v2",
            "components": {"client_state_work_bytes": 4096, "client_live_tensor_bytes": 4096}}}
    monkeypatch.setattr(metrics, "benchmark_memory", lambda *args, **kwargs: admission)
    spies = []
    def forbidden(name):
        def call(*args, **kwargs):
            spies.append(name)
            pytest.fail("deferred material/Hub entered: " + name)
        return call
    monkeypatch.setattr(model_loader, "resolve_huggingface_source", forbidden("hub"))
    monkeypatch.setattr(model_loader, "load_hf_directory", forbidden("manifest"))
    monkeypatch.setattr(model_loader, "_source_lock", forbidden("lock"))
    monkeypatch.setattr(servers, "serve_local", forbidden("serve"))
    calls = []
    m = SimpleNamespace(directory=tmp_path / "worker", sampling=SimpleNamespace(memory_bytes=1 << 30,
        timeout_seconds=10), details={}, admit=lambda required: calls.append("admit"), metric=lambda *a, **k: None)
    def run(callback):
        declared = p["model"]
        actual = Experiment.from_spec(declared["experiment"]).with_params(
            pipeline__profile=declared["profile"], deployment__root=str(m.directory / "roles"))
        # Regression setup only: token source preview does not grant group ID support.
        preview = response_execution.preflight_token_source(actual, ({"kind": "token_ids", "ids": [17, 29]},))
        assert preview is not None
        preview[2]()
        root.rename(tmp_path / "moved")
        calls.append("callback")
        return callback(None)
    m.run = run
    with pytest.raises(model_loader.ModelLoadError, match="absolute local"):
        benchmark_response_group.execute_group(p, m, prompt="hello")
    assert calls == ["admit", "callback"] and spies == []
    assert m.details["group_memory_contract"]["required_bytes"] > 0


@pytest.mark.parametrize("available", ["http", "broader", "absent", "missing", "broken", "missing_utils", "broken_enter"])
def test_private_suppression_dependency_compatibility_fails_closed_and_restores_scope(monkeypatch, available):
    import importlib
    import importlib.util
    from contextlib import contextmanager
    from types import SimpleNamespace
    from pllm.runtime import telemetry
    calls = []
    original_spec, original_load = importlib.util.find_spec, importlib.import_module
    @contextmanager
    def suppress():
        if available == "broken_enter":
            raise ImportError("broken lazy transitive import")
        calls.append("enter")
        try:
            yield
        finally:
            calls.append("exit")
    utilities = SimpleNamespace()
    if available in ("http", "broken_enter"):
        utilities.suppress_http_instrumentation = suppress
        utilities.suppress_instrumentation = lambda: pytest.fail("broader helper preferred over HTTP helper")
    elif available == "broader":
        utilities.suppress_instrumentation = suppress
    def spec(name):
        if name not in ("opentelemetry", "opentelemetry.instrumentation"):
            return original_spec(name)
        calls.append(name)
        return None if available == "absent" and name == "opentelemetry.instrumentation" else object()
    def load(name):
        if name != "opentelemetry.instrumentation.utils":
            return original_load(name)
        calls.append("import")
        if available in ("broken", "missing_utils"):
            error = ModuleNotFoundError("broken dependency diagnostics must not be exported")
            error.name = "transitive_dependency" if available == "broken" else "opentelemetry.instrumentation.utils"
            raise error
        return utilities
    monkeypatch.setattr(importlib.util, "find_spec", spec)
    monkeypatch.setattr(importlib, "import_module", load)
    # Public/text paths do not even inspect optional instrumentation dependencies.
    with telemetry.private_input_telemetry(False):
        assert telemetry._private_input.get() is False
    assert calls == []
    if available in ("missing", "broken", "missing_utils", "broken_enter"):
        with pytest.raises(RuntimeError, match="^private input telemetry compatibility unavailable$"):
            with telemetry.private_input_telemetry():
                pytest.fail("private work began without suppression compatibility")
        assert "enter" not in calls and telemetry._private_input.get() is False
    else:
        original = RuntimeError("original-control-flow-only")
        with pytest.raises(RuntimeError) as caught:
            with telemetry.private_input_telemetry():
                assert telemetry._private_input.get() is True
                raise original
        assert caught.value is original and telemetry._private_input.get() is False
        if available != "absent":
            assert calls[-2:] == ["enter", "exit"]
        else:
            assert "import" not in calls


@pytest.mark.parametrize("body_kind,exit_kind", [
    (body, cleanup)
    for body in ("none", "ordinary", "keyboard", "system", "cancelled")
    for cleanup in ("success", "ordinary", "keyboard", "system", "mixed")
] + [("ordinary", "suppress"), ("cancelled", "suppress")])
def test_private_suppression_exit_contract(monkeypatch, body_kind, exit_kind):
    from asyncio import CancelledError
    from pllm.runtime import telemetry
    from pllm.runtime.planned_client import _capture_worker, _owned_recover, _GROUP_CHILDREN
    errors = {"ordinary": RuntimeError, "keyboard": KeyboardInterrupt, "system": SystemExit,
              "cancelled": CancelledError}
    primary = None if body_kind == "none" else errors[body_kind]("caller-owned body")
    cleanup = errors[exit_kind]("private helper diagnostics") if exit_kind in errors else None
    if exit_kind == "mixed":
        keyboard = KeyboardInterrupt("distinct private helper control flow")
        ordinary = RuntimeError("nested private helper diagnostics")
        nested = ExceptionGroup("nested cleanup", [ordinary])
        cleanup = BaseExceptionGroup("mixed cleanup", [keyboard, nested])
        children = _GROUP_CHILDREN.__get__(cleanup, type(cleanup))
        nested_children = _GROUP_CHILDREN.__get__(nested, type(nested))
    calls = []
    class Suppression:
        def __enter__(self):
            assert telemetry._private_input.get() is True
        def __exit__(self, kind, error, traceback):
            assert telemetry._private_input.get() is True
            assert error is primary
            assert kind is (None if primary is None else type(primary))
            assert traceback is (None if primary is None else
                                 BaseException.__traceback__.__get__(primary, type(primary)))
            calls.append("exit")
            if cleanup is not None:
                raise cleanup
            return exit_kind == "suppress"
    monkeypatch.setattr(telemetry, "_private_http_suppression", lambda: Suppression)
    assert telemetry._private_input.get() is False
    def run():
        with telemetry.private_input_telemetry():
            if primary is not None:
                raise primary
    outcome = _capture_worker(run)
    if primary is None and cleanup is None:
        assert outcome.error is None
    else:
        assert outcome.error is not None
        assert outcome._ledger is not None
        expected = primary
        if expected is None:
            expected = outcome._ledger.primary
            assert type(expected) is RuntimeError
            assert BaseException.args.__get__(expected, type(expected)) == (
                "private input telemetry compatibility unavailable",)
            assert expected is not cleanup
        originals = (expected,) if cleanup is None else (expected, cleanup)
        for ledger in (outcome._ledger, _owned_recover(outcome.error)):
            _owned_ledger_assert_originals(ledger, expected, originals)
    if exit_kind == "mixed":
        assert _GROUP_CHILDREN.__get__(cleanup, type(cleanup)) is children
        assert len(children) == 2 and children[0] is keyboard and children[1] is nested
        assert _GROUP_CHILDREN.__get__(nested, type(nested)) is nested_children
        assert len(nested_children) == 1 and nested_children[0] is ordinary
    assert calls == ["exit"]
    assert telemetry._private_input.get() is False


def test_private_suppression_body_traceback_bypasses_attribute_hook(monkeypatch):
    from pllm.runtime import telemetry
    from pllm.runtime.planned_client import _capture_worker, _owned_recover
    hook_calls = []
    class HostileError(RuntimeError):
        def __getattribute__(self, name):
            hook_calls.append(name)
            raise AssertionError("body attribute hook must not run")
    primary = HostileError("caller-owned body")
    calls = []
    class Suppression:
        def __enter__(self):
            assert telemetry._private_input.get() is True
        def __exit__(self, kind, error, traceback):
            assert telemetry._private_input.get() is True
            assert error is primary
            assert kind is HostileError
            assert traceback is BaseException.__traceback__.__get__(primary, type(primary))
            calls.append("exit")
            return True
    monkeypatch.setattr(telemetry, "_private_http_suppression", lambda: Suppression)
    assert telemetry._private_input.get() is False
    def run():
        with telemetry.private_input_telemetry():
            raise primary
    outcome = _capture_worker(run)
    assert outcome.error is not None
    for ledger in (outcome._ledger, _owned_recover(outcome.error)):
        _owned_ledger_assert_originals(ledger, primary, (primary,))
    assert hook_calls == []
    assert calls == ["exit"]
    assert telemetry._private_input.get() is False


@pytest.mark.parametrize("fatal_kind", [KeyboardInterrupt, SystemExit, BaseException])
def test_private_suppression_fatal_entry_restores_scope(monkeypatch, fatal_kind):
    from pllm.runtime import telemetry
    fatal = fatal_kind("caller-owned entry control flow")
    class Suppression:
        def __enter__(self):
            assert telemetry._private_input.get() is True
            raise fatal
        def __exit__(self, *exc_info):
            pytest.fail("failed entry must not call exit")
    monkeypatch.setattr(telemetry, "_private_http_suppression", lambda: Suppression)
    with pytest.raises(fatal_kind) as caught:
        with telemetry.private_input_telemetry():
            pytest.fail("fatal entry must not start body")
    assert caught.value is fatal
    assert telemetry._private_input.get() is False


@pytest.mark.parametrize("fail_inner", [False, True])
def test_private_suppression_nested_false_restoration(monkeypatch, fail_inner):
    from contextvars import ContextVar
    from pllm.runtime import telemetry
    helper_depth = ContextVar("test_private_suppression_depth", default=0)
    calls = []
    class Suppression:
        def __enter__(self):
            self.depth = helper_depth.get() + 1
            self.token = helper_depth.set(self.depth)
            calls.append(("enter", self.depth))
        def __exit__(self, *exc_info):
            helper_depth.reset(self.token)
            calls.append(("exit", self.depth))
            if fail_inner and self.depth == 2:
                raise RuntimeError("private inner helper diagnostics")
    monkeypatch.setattr(telemetry, "_private_http_suppression", lambda: Suppression)
    assert telemetry._private_input.get() is False
    with telemetry.private_input_telemetry():
        def inner():
            with telemetry.private_input_telemetry(False):
                assert telemetry._private_input.get() is True
                assert helper_depth.get() == 2
        if fail_inner:
            with pytest.raises(RuntimeError, match="^private input telemetry compatibility unavailable$"):
                inner()
        else:
            inner()
        assert telemetry._private_input.get() is True
        assert helper_depth.get() == 1
    assert telemetry._private_input.get() is False
    assert helper_depth.get() == 0
    assert calls == [("enter", 1), ("enter", 2), ("exit", 2), ("exit", 1)]


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("recording_kind", [
    "success", "ordinary", "keyboard", "system", "body_keyboard", "body_system",
])
def test_private_span_errors_recording_failure(monkeypatch, private, recording_kind):
    from pllm.runtime import telemetry
    errors = {"ordinary": RuntimeError, "keyboard": KeyboardInterrupt, "system": SystemExit}
    body_fatal = recording_kind.startswith("body_")
    primary = (errors[recording_kind[5:]] if body_fatal else ValueError)("caller-owned body")
    recording = errors[recording_kind]("private recording diagnostics") if recording_kind in errors else None
    span, calls = object(), []
    def record(wrapper, error):
        assert wrapper._span is span and error is None
        calls.append("record")
        if body_fatal:
            pytest.fail("fatal body must bypass recording")
        if recording is not None:
            raise recording
    monkeypatch.setattr(telemetry._PrivateProtocolSpan, "record_exception", record)
    with pytest.raises(BaseException) as caught:
        with telemetry.private_span_errors(span, private):
            raise primary
    fatal_recording = private and recording_kind in ("keyboard", "system")
    assert caught.value is (recording if fatal_recording else primary)
    assert caught.value.__context__ is (primary if fatal_recording else None)
    assert caught.value.__cause__ is None
    assert getattr(caught.value, "__notes__", []) == []
    assert calls == (["record"] if private and not body_fatal else [])


def test_legacy_protocol_span_exact_identity(monkeypatch):
    from opentelemetry import trace
    from pllm.runtime import telemetry
    sentinel, calls = object(), []
    class Tracer:
        def start_span(self, name, *, attributes):
            calls.append((name, attributes))
            return sentinel
    def get_tracer(name):
        assert name == "pllm.protocol"
        return Tracer()
    monkeypatch.setattr(trace, "get_tracer", get_tracer)
    assert telemetry._private_input.get() is False
    assert telemetry.start_protocol_span("legacy-stage", 7, 3, phase="legacy-phase") is sentinel
    assert calls == [("pllm.prepared_linear", {
        "pllm.stage": "legacy-stage", "pllm.phase": "legacy-phase",
        "pllm.client_preparation.bytes": 7, "pllm.client_inference.bytes": 3,
    })]


@pytest.mark.parametrize("error_kind", ["none", "ordinary", "cancelled", "keyboard", "system", "direct"],
                         ids=["none", "ordinary", "cancelled", "keyboard", "system", "direct"])
def test_capture_worker_returns_values_and_original_baseexceptions(error_kind):
    import asyncio
    from pllm.runtime.planned_client import _WorkerOutcome, _capture_worker

    class DirectFailure(BaseException):
        pass

    error_type = {"none": None, "ordinary": RuntimeError, "cancelled": asyncio.CancelledError,
                  "keyboard": KeyboardInterrupt, "system": SystemExit, "direct": DirectFailure}[error_kind]
    original = None if error_type is None else error_type("SENSITIVE_INPUT_MARKER")
    sentinel = object()

    def callback(positional, *, keyword, result=None):
        assert positional is sentinel and keyword is sentinel
        if original is not None:
            raise original
        return result

    outcome = _capture_worker(callback, sentinel, keyword=sentinel)
    assert isinstance(outcome, _WorkerOutcome)
    assert outcome.value is None and outcome.error is original
    if original is None:
        value = _capture_worker(callback, sentinel, keyword=sentinel, result=sentinel)
        assert isinstance(value, _WorkerOutcome)
        assert value.value is sentinel and value.error is None


@pytest.mark.parametrize("error_kind", ["none", "ordinary", "cancelled", "keyboard", "system", "direct"],
                         ids=["none", "ordinary", "cancelled", "keyboard", "system", "direct"])
def test_capture_async_task_returns_original_baseexceptions_as_values(error_kind):
    import asyncio
    from pllm.runtime.planned_client import _WorkerOutcome, _capture_async

    class DirectFailure(BaseException):
        pass

    error_type = {"none": None, "ordinary": RuntimeError, "cancelled": asyncio.CancelledError,
                  "keyboard": KeyboardInterrupt, "system": SystemExit, "direct": DirectFailure}[error_kind]
    original = None if error_type is None else error_type("SENSITIVE_INPUT_MARKER")

    async def body():
        if original is not None:
            raise original
        return None

    async def supervisor():
        task = asyncio.create_task(_capture_async(body()))
        outcome = await task
        assert task.done() and not task.cancelled()
        assert task.exception() is None
        return outcome

    outcome = asyncio.run(supervisor())
    assert isinstance(outcome, _WorkerOutcome)
    assert outcome.value is None and outcome.error is original


def test_worker_outcome_repr_is_content_independent():
    from pllm.runtime.planned_client import _WorkerOutcome

    secret = "SENSITIVE_INPUT_MARKER"

    class HostilePayload:
        def __repr__(self):
            raise AssertionError("private payload repr inspected")

        def __str__(self):
            raise AssertionError("private payload str inspected")

    class HostileFailure(BaseException):
        def __repr__(self):
            raise AssertionError("private failure repr inspected")

        def __str__(self):
            raise AssertionError("private failure str inspected")

    payload = HostilePayload()
    payload.secret = secret
    empty = repr(_WorkerOutcome())
    private_value = repr(_WorkerOutcome(value=payload))
    private_error = repr(_WorkerOutcome(error=HostileFailure(secret)))
    assert empty == private_value == private_error
    assert secret not in empty


def _deferred_close_harness(stream_count=1):
    from contextvars import ContextVar
    from types import SimpleNamespace
    from pllm.runtime.client import _LocalInputEvents, _LocalInputResponseStream

    marker = ContextVar("deferred_cleanup_marker", default=None)
    sentinel = object()
    calls, hooks, fail_once = [], {}, {}

    def cleanup(name):
        assert marker.get() is sentinel
        calls.append(name)
        hook = hooks.get(name)
        if hook is not None:
            hook()
        error = fail_once.pop(name, None)
        if error is not None:
            raise error

    class Iterator:
        def __iter__(self):
            return self

        def __next__(self):
            pytest.fail("closing events must block reads")

        def close(self):
            cleanup("iterator")

    source = SimpleNamespace(close=lambda: cleanup("source"))
    token = marker.set(sentinel)
    try:
        events = _LocalInputEvents(Iterator(), source)
        streams = [_LocalInputResponseStream(events, close=lambda name=name: cleanup(name))
                   for name in ("A", "B", "C")[:stream_count]]
    finally:
        marker.reset(token)
    return SimpleNamespace(events=events, streams=streams, calls=calls, hooks=hooks,
                           fail_once=fail_once, marker=marker)


def test_local_events_deferred_stream_close_after_source_failure():
    from pllm.runtime.planned_client import _capture_worker

    harness = _deferred_close_harness()
    events, stream = harness.events, harness.streams[0]
    original = RuntimeError("source cleanup failed")
    harness.fail_once["source"] = original

    def reenter():
        assert stream.close() is False
        assert not stream._closed

    harness.hooks["source"] = reenter
    outcome = _capture_worker(events.close)
    assert outcome.error is original
    assert harness.calls == ["iterator", "source", "A"]
    assert harness.marker.get() is None
    assert not events.closed and not stream._closed
    assert stream._close is None
    assert isinstance(_capture_worker(next, events).error, StopIteration)
    assert harness.calls == ["iterator", "source", "A"]

    assert _capture_worker(stream.close).error is None
    assert harness.calls == ["iterator", "source", "A", "source"]
    assert events.closed and stream._closed
    assert _capture_worker(events.close).error is None
    assert _capture_worker(stream.close).error is None
    assert harness.calls == ["iterator", "source", "A", "source"]


@pytest.mark.parametrize("failing", ["A", "B", "C"], ids=["A", "B", "C"])
def test_local_events_deferred_callback_chain_attempts_independents_once(failing):
    from pllm.runtime.planned_client import _capture_worker

    harness = _deferred_close_harness(3)
    events = harness.events
    first, second, third = harness.streams
    original = RuntimeError("callback cleanup failed")
    harness.fail_once[failing] = original
    harness.hooks["source"] = first.close
    harness.hooks["A"] = second.close
    harness.hooks["B"] = third.close

    outcome = _capture_worker(events.close)
    assert outcome.error is original
    assert harness.calls == ["iterator", "source", "A", "B", "C"]
    assert harness.marker.get() is None
    assert events.closed
    assert isinstance(_capture_worker(next, events).error, StopIteration)
    for name, stream in zip(("A", "B", "C"), harness.streams):
        assert stream._closed is (name != failing)
        assert (stream._close is not None) is (name == failing)

    assert _capture_worker(events.close).error is None
    assert harness.calls == ["iterator", "source", "A", "B", "C", failing]
    assert all(stream._closed and stream._close is None for stream in harness.streams)
    assert _capture_worker(events.close).error is None
    for stream in harness.streams:
        assert _capture_worker(stream.close).error is None
    assert harness.calls == ["iterator", "source", "A", "B", "C", failing]


@pytest.mark.parametrize("reentry", ["same_stream", "cross_stream"], ids=["same-stream", "cross-stream"])
def test_local_events_retired_stages_retry_callback_only(reentry):
    from pllm.runtime.planned_client import _capture_worker

    harness = _deferred_close_harness(1 if reentry == "same_stream" else 2)
    events, first = harness.events, harness.streams[0]
    selected = harness.streams[-1]
    original = RuntimeError("callback retry required")
    harness.fail_once["A"] = original
    harness.hooks["source"] = first.close

    def reenter():
        assert not first._closed
        result = selected.close()
        if harness.calls.count("A") == 1:
            assert result is False
            assert not selected._closed
        assert harness.calls.count("A") <= 2

    harness.hooks["A"] = reenter
    expected = ["iterator", "source", "A"] + (["B"] if reentry == "cross_stream" else [])
    outcome = _capture_worker(events.close)
    assert outcome.error is original
    assert harness.calls == expected
    assert harness.marker.get() is None
    assert events.closed and not first._closed and first._close is not None
    assert isinstance(_capture_worker(next, events).error, StopIteration)

    assert _capture_worker(first.close).error is None
    assert harness.calls == expected + ["A"]
    assert all(stream._closed and stream._close is None for stream in harness.streams)
    assert _capture_worker(events.close).error is None
    assert _capture_worker(first.close).error is None
    assert harness.calls == expected + ["A"]


def _run_chat_cleanup_harness(*, fault_site=None, secondary=None, primary=None,
                              terminal_status="completed", optional_close="callable"):
    import threading
    from types import SimpleNamespace
    from pllm.runtime.response_execution import completed_usage

    calls = []
    getters = dict.fromkeys(("close_get", "client_get", "core_get", "evict_get"), 0)
    setup_getters = dict.fromkeys(getters, 0)
    operations = {"close_call": 0, "evict_call": 0}
    armed = False
    capture = SimpleNamespace(temperature=0, first_token_at_ns=None, last_token_at_ns=None,
        first_token_monotonic_ns=None, last_token_monotonic_ns=None, input_tokens=0, output_tokens=0,
        token_usage_authoritative=False)

    def lookup(name):
        (getters if armed else setup_getters)[name] += 1
        if armed and fault_site == name:
            raise secondary

    def close():
        operations["close_call"] += 1
        calls.append("close")
        if armed and fault_site == "close_call":
            raise secondary

    def evict(response_id):
        assert response_id == "r"
        operations["evict_call"] += 1
        calls.append("evict:r")
        if armed and fault_site == "evict_call":
            raise secondary

    class Core:
        @property
        def evict_response(self):
            lookup("evict_get")
            return evict

    core = Core()

    class Stream:
        def __iter__(self):
            nonlocal armed
            yield {"type": "response.created", "response": {"id": "r"}}
            # Resume only AFTER run_chat has received and bound the response ID.
            armed = True
            if primary is not None:
                raise primary
            yield {"type": "response." + terminal_status, "response": {
                "id": "r", "status": terminal_status,
                "usage": {"input_tokens": 2, "output_tokens": 3},
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "out"}]}]}}

        @property
        def close(self):
            lookup("close_get")
            return close if optional_close == "callable" else None if optional_close == "none" else 17

    stream = Stream()

    def create(**body):
        assert body["input"] == "hello" and body["stream"] is True
        calls.append("create")
        return stream

    class Client:
        responses = SimpleNamespace(create=create)

        @property
        def _core(self):
            lookup("core_get")
            return core

    client = Client()

    class Runtime(SimpleNamespace):
        @property
        def _client(self):
            lookup("client_get")
            return client

    state = {"text": "", "tokens": 0, "first_token_at": None, "last_token_at": None}
    runtime = Runtime(_active_run=capture, _lock=threading.RLock(), _state=state,
        config=SimpleNamespace(model_id="m", temperature=0, capture_output_digest=True),
        _completed_usage=completed_usage, _set=lambda **values: state.update(values),
        _finish_run=lambda *args: pytest.fail("run_chat must not finish the root run"),
        _finish_legacy_run=lambda *args: pytest.fail("run_chat must not finish a legacy run"))
    return SimpleNamespace(runtime=runtime, capture=capture, state=state, calls=calls,
                           getters=getters, setup_getters=setup_getters, operations=operations)


@pytest.mark.parametrize("fault_site", ["close_get", "close_call", "client_get", "core_get", "evict_get", "evict_call"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit],
                         ids=["ordinary", "keyboard", "system"])
def test_run_chat_cleanup_getters_and_calls_preserve_primary(fault_site, error_type):
    from pllm.runtime.planned_client import _capture_worker
    from pllm.runtime.response_execution import run_chat

    primary = RuntimeError("stream body failed")
    secondary = error_type("cleanup failed")
    harness = _run_chat_cleanup_harness(fault_site=fault_site, secondary=secondary, primary=primary)
    outcome = _capture_worker(run_chat, harness.runtime, "hello", 3)

    def leaves(error):
        if isinstance(error, BaseExceptionGroup):
            return [leaf for child in error.exceptions for leaf in leaves(child)]
        return [error]

    if error_type is RuntimeError:
        assert outcome.error is primary
    else:
        assert isinstance(outcome.error, BaseExceptionGroup)
        members = leaves(outcome.error)
        assert len(members) == 2
        assert any(member is primary for member in members)
        assert any(member is secondary for member in members)
    assert outcome.value is None
    assert harness.setup_getters == {"close_get": 0, "client_get": 1, "core_get": 0, "evict_get": 0}
    assert harness.getters == {"close_get": 1, "client_get": 1,
        "core_get": int(fault_site != "client_get"),
        "evict_get": int(fault_site not in {"client_get", "core_get"})}
    assert harness.operations == {"close_call": int(fault_site != "close_get"),
        "evict_call": int(fault_site not in {"client_get", "core_get", "evict_get"})}
    assert harness.calls == ["create"] + (["close"] if fault_site != "close_get" else []) + (
        ["evict:r"] if fault_site not in {"client_get", "core_get", "evict_get"} else [])


@pytest.mark.parametrize("terminal_status", ["completed", "incomplete", "cancelled", "failed"])
@pytest.mark.parametrize("optional_close", ["none", "noncallable"], ids=["none", "noncallable"])
def test_run_chat_optional_close_returns_terminal_status(terminal_status, optional_close):
    import hashlib
    from pllm.runtime.planned_client import _capture_worker
    from pllm.runtime.response_execution import run_chat

    harness = _run_chat_cleanup_harness(terminal_status=terminal_status, optional_close=optional_close)
    outcome = _capture_worker(run_chat, harness.runtime, "hello", 3)
    assert outcome.error is None and outcome.value == terminal_status
    assert harness.getters == {"close_get": 1, "client_get": 1, "core_get": 1, "evict_get": 1}
    assert harness.operations == {"close_call": 0, "evict_call": 1}
    assert harness.calls == ["create", "evict:r"]
    assert (harness.capture.input_tokens, harness.capture.output_tokens) == (2, 3)
    assert harness.capture.token_usage_authoritative and harness.state["tokens"] == 3
    assert harness.state["generation"]["response_status"] == terminal_status
    assert harness.state["generation"]["output_text_digest"] == hashlib.sha256(
        json.dumps("out", sort_keys=True).encode()).hexdigest()


def _integrated_response_harness(monkeypatch, **cleanup_options):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from pllm.runtime import benchmark_failure, response_execution
    from pllm.runtime.dashboard import _RunCapture

    harness = _run_chat_cleanup_harness(**cleanup_options)
    runtime = harness.runtime
    harness.capture = runtime._active_run = _RunCapture("r", 3, False, 10, {}, 10, 0)
    runtime._topology = None
    runtime._fss = False
    runtime._worker = object()
    runtime._model_fingerprint = "a" * 64
    runtime.config.experiment = None
    client = runtime._client

    @contextmanager
    def tokenizer_scope():
        yield

    client.tokenizer_scope = tokenizer_scope
    client.prepared_inventory_status = lambda model: {}
    harness.counts = {"begin": 0, "finish": 0, "report": 0}
    harness.reports = []

    def begin_run_window(run_id, *, roles):
        assert run_id == "r" and roles == ("client",)
        harness.counts["begin"] += 1

    def finish_run_window(run_id):
        assert run_id == "r"
        harness.counts["finish"] += 1
        return {}

    def finish_run(capture, status, error):
        harness.counts["report"] += 1
        return response_execution.finish_run(runtime, capture, status, error)

    runtime.store = SimpleNamespace(start_protocol_window=lambda: 0,
        begin_run_window=begin_run_window, finish_run_window=finish_run_window,
        snapshot=lambda: {"traffic": {}, "services": {"pllm-preparation": {"cpu_seconds": 0}}})
    runtime._audit_snapshot = lambda **kwargs: {}
    runtime._inventory_totals = lambda inventory: (0, 0)
    runtime._capture_online_telemetry = lambda: None
    runtime._services_healthy = lambda: True
    runtime.history = SimpleNamespace(add=harness.reports.append)
    runtime._set = lambda **values: runtime._state.update(values)
    runtime._execute_scoped_run = lambda *args: response_execution.execute_prepared_run(runtime, *args)
    runtime._run_chat = lambda *args: response_execution.run_chat(runtime, *args)
    runtime._finish_run = finish_run
    monkeypatch.setattr(response_execution.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(benchmark_failure, "capture_failure", lambda *args, **kwargs: None)
    return harness


@pytest.mark.parametrize("statuses,fault_site", [
    ((status,), fault)
    for status in ("cancelled", "completed")
    for fault in ("close_get", "close_call", "tokenizer_exit")
] + [(("cancelled", "completed"), "close_call"),
     (("completed", "cancelled"), "close_call")])
def test_integrated_response_cleanup_uses_latest_terminal_status(monkeypatch, statuses, fault_site):
    from asyncio import CancelledError
    from contextlib import contextmanager
    from pllm.runtime import response_execution
    from pllm.runtime.planned_client import _owned_recover

    cleanup = RuntimeError("response cleanup failed")
    harness = _integrated_response_harness(monkeypatch, terminal_status=statuses[0],
        fault_site=None if fault_site == "tokenizer_exit" else fault_site, secondary=cleanup)
    runtime = harness.runtime
    client = runtime._client
    if fault_site == "tokenizer_exit":
        @contextmanager
        def tokenizer_scope():
            try:
                yield
            finally:
                raise cleanup
        client.tokenizer_scope = tokenizer_scope
    if len(statuses) == 2:
        original_create = client.responses.create

        class Stream:
            def __init__(self, source):
                self.source = source

            def __iter__(self):
                yield from self.source
                yield {"type": "response." + statuses[1], "response": {
                    "id": "r", "status": statuses[1],
                    "usage": {"input_tokens": 2, "output_tokens": 3}, "output": []}}

            @property
            def close(self):
                return self.source.close

        client.responses.create = lambda **body: Stream(original_create(**body))
    previous = response_execution._response_completion_capture.get()
    outcome = response_execution.execute_run(runtime, "r", "hello", 3)
    assert outcome.error is not None
    for ledger in (outcome._ledger, _owned_recover(outcome.error)):
        _owned_ledger_assert_originals(ledger, cleanup, (cleanup,))
        assert not any(isinstance(error, CancelledError) for error in ledger.errors)
    assert len(harness.reports) == 1
    assert harness.reports[0].status == "failed"
    assert harness.state["generation"]["response_status"] == statuses[-1]
    assert harness.counts == {"begin": 1, "finish": 1, "report": 1}
    assert harness.operations == {"close_call": int(fault_site != "close_get"), "evict_call": 1}
    assert harness.getters["close_get"] == 1
    assert harness.calls.count("evict:r") == 1
    assert response_execution._response_completion_capture.get() is previous


@pytest.mark.parametrize("fault_site", ["lock_entry", "state_update"])
@pytest.mark.parametrize("sampler_fails", [False, True], ids=["sampler-success", "sampler-fail"])
def test_integrated_response_finalization_preserves_all_failures(monkeypatch, fault_site, sampler_fails):
    from pllm.runtime import response_execution
    from pllm.runtime.planned_client import _owned_recover

    primary = RuntimeError("response body failed")
    report_error = RuntimeError("report persistence failed")
    publication_error = RuntimeError("final publication failed")
    sampler_error = RuntimeError("sampler retirement failed")
    harness = _integrated_response_harness(monkeypatch, primary=primary)
    runtime = harness.runtime
    armed = False
    publication_attempts = []
    original_lock = runtime._lock

    class Lock:
        def __enter__(self):
            nonlocal armed
            if armed and fault_site == "lock_entry":
                armed = False
                publication_attempts.append("lock_entry")
                raise publication_error
            return original_lock.__enter__()

        def __exit__(self, *args):
            return original_lock.__exit__(*args)

    class State(dict):
        def update(self, *args, **kwargs):
            nonlocal armed
            if armed and fault_site == "state_update":
                armed = False
                publication_attempts.append("state_update")
                raise publication_error
            return super().update(*args, **kwargs)

    runtime._lock = Lock()
    harness.state = runtime._state = State(runtime._state)

    def add_report(run):
        harness.reports.append(run)
        raise report_error

    runtime.history.add = add_report
    original_finish_window = runtime.store.finish_run_window

    def finish_window(run_id):
        result = original_finish_window(run_id)
        if sampler_fails:
            raise sampler_error
        return result

    runtime.store.finish_run_window = finish_window
    real_finish_run = runtime._finish_run

    def finish_run(*args):
        nonlocal armed
        try:
            return real_finish_run(*args)
        finally:
            armed = True

    runtime._finish_run = finish_run
    previous = response_execution._response_completion_capture.get()
    outcome = response_execution.execute_run(runtime, "r", "hello", 3)
    assert outcome.error is not None
    originals = (primary, report_error, publication_error) + ((sampler_error,) if sampler_fails else ())
    for ledger in (outcome._ledger, _owned_recover(outcome.error)):
        _owned_ledger_assert_originals(ledger, primary, originals)
    assert harness.counts == {"begin": 1, "finish": 1, "report": 1}
    assert len(harness.reports) == 1 and harness.reports[0].status == "failed"
    assert publication_attempts == [fault_site] and not armed
    assert harness.capture.report_attempted and harness.capture.window_attempted
    assert harness.capture.window_retired is (not sampler_fails)
    assert harness.operations == {"close_call": 1, "evict_call": 1}
    assert runtime._active_run is harness.capture and runtime._worker is not None
    assert response_execution._response_completion_capture.get() is previous
    assert response_execution.execute_run(runtime, "r", "hello", 3, _retired=outcome) is outcome
    if sampler_fails:
        assert runtime._active_run is harness.capture and runtime._worker is not None
    else:
        assert runtime._active_run is None and runtime._worker is None
    assert harness.counts == {"begin": 1, "finish": 1, "report": 1}


@pytest.mark.parametrize("body_fails", [False, True], ids=["body-success", "body-fail"])
def test_integrated_response_binding_and_reset_then_raise_preserve_failures(monkeypatch, body_fails):
    from contextlib import contextmanager
    from pllm.runtime import prompt_input, response_execution
    from pllm.runtime.planned_client import _owned_recover

    primary = RuntimeError("response body failed") if body_fails else None
    binding_error = RuntimeError("input binding exit failed")
    reset_error = RuntimeError("completion reset failed after restoration")
    harness = _integrated_response_harness(monkeypatch, primary=primary)
    original_var = response_execution._response_completion_capture
    previous = object()
    previous_token = original_var.set(previous)
    counts = {"set": 0, "reset": 0, "binding_exit": 0}

    class CompletionProxy:
        def get(self):
            return original_var.get()

        def set(self, value):
            counts["set"] += 1
            return original_var.set(value)

        def reset(self, token):
            counts["reset"] += 1
            original_var.reset(token)
            raise reset_error

    @contextmanager
    def input_binding_scope(binding):
        assert binding is None
        try:
            yield
        finally:
            counts["binding_exit"] += 1
            raise binding_error

    monkeypatch.setattr(prompt_input, "input_binding_scope", input_binding_scope)
    monkeypatch.setattr(response_execution, "_response_completion_capture", CompletionProxy())
    try:
        outcome = response_execution.execute_run(harness.runtime, "r", "hello", 3)
        assert outcome.error is not None
        expected = primary if body_fails else binding_error
        originals = ((primary,) if body_fails else ()) + (binding_error, reset_error)
        for ledger in (outcome._ledger, _owned_recover(outcome.error)):
            _owned_ledger_assert_originals(ledger, expected, originals)
        assert counts == {"set": 1, "reset": 1, "binding_exit": 1}
        assert original_var.get() is previous
        assert response_execution._response_completion_capture.get() is previous
        assert harness.counts == {"begin": 1, "finish": 1, "report": 1}
        assert len(harness.reports) == 1 and harness.reports[0].status == "failed"
        assert harness.operations == {"close_call": 1, "evict_call": 1}
    finally:
        original_var.reset(previous_token)


class _OwnedOracleMarker:
    def __init__(self, invoked=None):
        self.invoked = invoked

    def __call__(self, argument):
        if self.invoked is not None:
            self.invoked()
        raise AssertionError("unpublished request must not execute")


async def _owned_oracle_until(predicate, timeout=2):
    import asyncio
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "owned operation acknowledgement timed out"
        await asyncio.sleep(0.001)


async def _owned_oracle_settle(task):
    import asyncio
    done, _ = await asyncio.wait((task,), timeout=2)
    assert task in done, "owned operation did not settle within the guard"
    assert not task.cancelled() and task.exception() is None
    return task.result()


class _QueuedOwnedSubmission:
    """Executor stub, not real wrap-chain proof; abandoned drivers never run."""
    def __init__(self, loop, secret, wrapping_error=None, retain_original=False):
        import asyncio
        from contextvars import copy_context

        self.secret = secret
        self.wrapping_error = wrapping_error
        self.retain_original = retain_original
        self.queued, self.submission_contexts, self.observers, self.futures = [], [], [], []
        self.task = None
        self.signals = self.invocations = 0
        fixture = self

        class RecordingFuture(asyncio.Future):
            def add_done_callback(self, callback, *, context=None):
                effective = copy_context() if context is None else context
                fixture.observers.append((callback, effective))
                return super().add_done_callback(callback, context=context)

        self.future_type = RecordingFuture
        self.loop = loop

    def invoked(self):
        self.invocations += 1

    def cancel(self):
        self.signals += 1

    def submit(self, executor, driver, *args):
        from contextvars import copy_context
        assert executor is None
        self.submission_contexts.append(copy_context())
        self.queued.append((driver, args))
        future = self.future_type(loop=self.loop)
        self.futures.append(future)
        if self.wrapping_error is not None:
            if self.retain_original:
                # The queued observer graph, not the caller, owns this root.
                future.boundary_error = self.wrapping_error
            raise self.wrapping_error
        return future

    def assert_neutral_contexts(self):
        assert self.submission_contexts
        assert all(context.get(self.secret, None) is None for context in self.submission_contexts)
        assert all(context.get(self.secret, None) is None for _, context in self.observers)

    async def discard(self):
        import asyncio
        # Only teardown, after release assertions: never start an abandoned driver
        # or claim that discarding this fake queue proves physical retirement.
        if self.task is not None and not self.task.done():
            self.task.cancel("fixture teardown")
        for future in self.futures:
            if not future.done():
                future.cancel()
        if self.task is not None:
            done, _ = await asyncio.wait((self.task,), timeout=2)
            assert self.task in done, "queued fixture teardown did not settle"
        self.task = None
        self.wrapping_error = None
        self.queued.clear()
        await asyncio.sleep(0)


async def _queued_owned_scenario(monkeypatch, *, wrapping_failure=False, retain_original=False):
    import asyncio
    import weakref
    from contextvars import ContextVar
    from pllm.runtime.planned_client import _capture_async, _owned_thread

    loop = asyncio.get_running_loop()
    secret = ContextVar("owned_request_marker", default=None)
    fixture = _QueuedOwnedSubmission(loop, secret,
        RuntimeError("accepted submission wrapping failed") if wrapping_failure else None,
        retain_original=retain_original)
    monkeypatch.setattr(loop, "run_in_executor", fixture.submit)
    request = _OwnedOracleMarker(fixture.invoked)
    argument, context_marker = _OwnedOracleMarker(), _OwnedOracleMarker()
    references = tuple(weakref.ref(marker) for marker in (request, argument, context_marker))
    token = secret.set(context_marker)
    try:
        fixture.task = asyncio.create_task(_capture_async(_owned_thread(request, argument, cancel=fixture.cancel)))
    finally:
        secret.reset(token)
    return references, fixture


async def _assert_queued_payload_released(references, fixture):
    import asyncio
    import gc
    # Drop caller Task/outcome roots, not the optional Future-owned original
    # error. Retain queue, Futures, callbacks and original recorded Contexts.
    fixture.task = None
    fixture.wrapping_error = None
    for _ in range(3):
        await asyncio.sleep(0)
        gc.collect()
    assert fixture.queued
    fixture.assert_neutral_contexts()
    assert fixture.invocations == 0
    for name, reference in zip(("callable", "argument", "caller context"), references):
        assert reference() is None, name + " marker retained"


def _owned_oracle_error_graph(error):
    found, pending, seen = [], [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        pending.append(current.__cause__)
        pending.append(current.__context__)
    return found


async def _owned_wrapping_failure_scenario(monkeypatch, retain_original):
    references, fixture = await _queued_owned_scenario(
        monkeypatch, wrapping_failure=True, retain_original=retain_original)
    try:
        async def inspect():
            outcome = await _owned_oracle_settle(fixture.task)
            original = fixture.wrapping_error
            assert original.args == ("accepted submission wrapping failed",)
            assert outcome.error is not original
            graph = _owned_oracle_error_graph(outcome.error)
            assert sum(error is original for error in graph) == 1
            assert original.__traceback__ is None
            assert outcome.value is None and fixture.signals == 0
            if retain_original:
                assert fixture.futures[0].boundary_error is original

        await inspect()
        # Inspection frame and its outcome/graph have returned. Keep the fake
        # queue, Futures, callbacks and unchanged recorded Contexts rooted.
        await _assert_queued_payload_released(references, fixture)
        if retain_original:
            assert fixture.futures[0].boundary_error.__traceback__ is None
            assert fixture.futures[0].boundary_error.args == (
                "accepted submission wrapping failed",)
    finally:
        await fixture.discard()


async def _owned_neutral_observers_scenario(monkeypatch, parameter):
    import asyncio

    references, fixture = await _queued_owned_scenario(monkeypatch)
    try:
        await _owned_oracle_until(lambda: bool(fixture.observers))
        fixture.assert_neutral_contexts()
        fixture.task.cancel("observer abandonment")

        async def inspect():
            outcome = await _owned_oracle_settle(fixture.task)
            assert isinstance(outcome.error, asyncio.CancelledError)
            assert outcome.error.args == ("observer abandonment",)
            assert fixture.signals == 1

        await inspect()
        assert fixture.observers  # Keep observers strongly rooted during GC.
        await _assert_queued_payload_released(references, fixture)
    finally:
        await fixture.discard()


async def _owned_queued_cancellation_scenario(monkeypatch, cancel_source):
    import asyncio

    references, fixture = await _queued_owned_scenario(monkeypatch)
    try:
        await _owned_oracle_until(lambda: bool(fixture.observers))
        if cancel_source == "caller":
            fixture.task.cancel("queued caller")
        else:
            assert fixture.futures[0].cancel()

        async def inspect():
            outcome = await _owned_oracle_settle(fixture.task)
            assert outcome.value is None
            if cancel_source == "caller":
                assert isinstance(outcome.error, asyncio.CancelledError)
                assert outcome.error.args == ("queued caller",)
                assert fixture.signals == 1 and fixture.task.cancelling() == 1
            else:
                # Wrapper cancellation is a transport value, not caller cancellation.
                assert type(outcome.error) is RuntimeError
                assert outcome.error.args == ("owned executor transport cancelled",)
                assert fixture.task.cancelling() == 0 and fixture.signals == 0

        await inspect()
        await _assert_queued_payload_released(references, fixture)
    finally:
        await fixture.discard()


def _assert_repeated_cancellation(outcome, delivered, secondary=None):
    first, second = delivered
    expected = (first, second) if secondary is None else (first, secondary, second)
    assert outcome._ledger.primary is first
    assert type(outcome.error) is BaseExceptionGroup
    assert all(actual is original for actual, original in zip(outcome.error.exceptions, expected, strict=True))


async def _owned_first_cancellation_scenario(monkeypatch, hook_fails):
    import asyncio
    import threading
    from pllm.runtime.planned_client import _capture_async, _owned_thread

    async def check():
        body_entered, body_release = threading.Event(), threading.Event()
        cleanup_entered, cleanup_release, cleanup_finished = (
            threading.Event(), threading.Event(), threading.Event())
        delivered, holder = [], {}
        polls = signals = 0
        hook_error = RuntimeError("cancel signal failed")
        original_sleep = asyncio.sleep

        async def observed_sleep(delay, result=None):
            nonlocal polls
            if asyncio.current_task() is holder.get("task"):
                if body_entered.is_set():
                    polls += 1
                try:
                    return await original_sleep(delay, result=result)
                except asyncio.CancelledError as error:
                    delivered.append(error)  # Before the library checkpoint catch.
                    raise
            return await original_sleep(delay, result=result)

        def worker():
            body_entered.set()
            try:
                assert body_release.wait(10), "test did not release worker body"
                return "retired"
            finally:
                cleanup_entered.set()
                assert cleanup_release.wait(10), "test did not release worker cleanup"
                cleanup_finished.set()

        def cancel():
            nonlocal signals
            signals += 1
            if hook_fails:
                raise hook_error

        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "sleep", observed_sleep)
            task = asyncio.create_task(_capture_async(_owned_thread(worker, cancel=cancel)))
            holder["task"] = task
            try:
                await _owned_oracle_until(lambda: body_entered.is_set() and polls > 0)
                before = polls
                task.cancel("C1")
                await _owned_oracle_until(lambda: signals == 1 and len(delivered) == 1 and polls > before)
                assert not task.done() and not cleanup_entered.is_set()
                task.cancel("C2")
                await _owned_oracle_until(lambda: len(delivered) == 2)
                assert delivered[0].args == ("C1",) and delivered[1].args == ("C2",)
                assert delivered[0] is not delivered[1]
                assert signals == 1 and not task.done() and not cleanup_entered.is_set()
                body_release.set()
                await _owned_oracle_until(cleanup_entered.is_set)
                before = polls
                await _owned_oracle_until(lambda: polls > before or task.done())
                assert not task.done() and not cleanup_finished.is_set()
                assert not cleanup_release.is_set()
                cleanup_release.set()
                outcome = await _owned_oracle_settle(task)
                assert cleanup_finished.is_set()
                _assert_repeated_cancellation(outcome, delivered, hook_error if hook_fails else None)
                assert (any(error is hook_error for error in _owned_oracle_error_graph(outcome.error))) is hook_fails
            finally:
                body_release.set()
                cleanup_release.set()
                if not task.done():
                    await _owned_oracle_settle(task)

    await check()


async def _owned_real_cleanup_scenario(monkeypatch, mode):
    import asyncio
    import threading
    from pllm.runtime.planned_client import _capture_async, _owned_thread

    async def check():
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor
        wrappers = []
        body_entered, body_release = threading.Event(), threading.Event()
        cleanup_entered, cleanup_release, cleanup_finished = (
            threading.Event(), threading.Event(), threading.Event())
        original = asyncio.CancelledError("worker-only cancellation")
        signals = 0

        def observe_submission(executor, function, *args):
            assert executor is None
            future = submit(executor, function, *args)
            wrappers.append(future)
            return future

        def worker():
            body_entered.set()
            try:
                assert body_release.wait(10), "test did not release worker body"
                if mode == "worker_cancelled":
                    raise original
                return "retired"
            finally:
                cleanup_entered.set()
                assert cleanup_release.wait(10), "test did not release worker cleanup"
                cleanup_finished.set()

        def cancel():
            nonlocal signals
            signals += 1

        with monkeypatch.context() as patch:
            patch.setattr(loop, "run_in_executor", observe_submission)
            task = asyncio.create_task(_capture_async(_owned_thread(worker, cancel=cancel)))
            try:
                await _owned_oracle_until(lambda: body_entered.is_set() and bool(wrappers))
                assert not task.done() and not cleanup_entered.is_set()
                if mode == "caller_and_wrapper":
                    task.cancel("published caller")
                    assert wrappers[0].cancel()
                    await _owned_oracle_until(lambda: signals == 1)
                    assert wrappers[0].cancelled()
                    assert not task.done() and not cleanup_entered.is_set()
                body_release.set()
                await _owned_oracle_until(cleanup_entered.is_set)
                # Yield observations only; the closed gate, not elapsed sleep,
                # proves the real executor worker remains inside finally.
                for _ in range(3):
                    await asyncio.sleep(0)
                assert not task.done() and not cleanup_finished.is_set()
                assert not cleanup_release.is_set()
                cleanup_release.set()
                outcome = await _owned_oracle_settle(task)
                assert cleanup_finished.is_set()
                if mode == "worker_cancelled":
                    assert outcome.error is original and signals == 0
                else:
                    assert signals == 1 and outcome.error is not None
                    assert any(isinstance(error, asyncio.CancelledError)
                               and error.args == ("published caller",)
                               for error in _owned_oracle_error_graph(outcome.error))
            finally:
                body_release.set()
                cleanup_release.set()
                if not task.done():
                    await _owned_oracle_settle(task)

    await check()


def _owned_oracle_child(case, parameter, connection):
    """Only fixed protocol records cross the pipe, never errors or payloads."""
    import asyncio

    scenarios = {
        "wrapping": _owned_wrapping_failure_scenario,
        "observers": _owned_neutral_observers_scenario,
        "queued": _owned_queued_cancellation_scenario,
        "first": _owned_first_cancellation_scenario,
        "cleanup": _owned_real_cleanup_scenario,
    }
    try:
        try:
            with pytest.MonkeyPatch.context() as patch:
                asyncio.run(scenarios[case](patch, parameter))
        except BaseException as error:
            # Native traceback location only: no repr, equality, or error hooks.
            traceback = error.__traceback__
            line = 0
            while traceback is not None:
                line = traceback.tb_lineno
                traceback = traceback.tb_next
            category = "assertion" if isinstance(error, AssertionError) else "error"
            connection.send(("FAIL", case, category, line))
        else:
            # asyncio.run has returned, including default-executor shutdown.
            connection.send(("PASS", case, "shutdown-complete"))
    finally:
        connection.close()


def _owned_oracle_parent_runner(case, parameter, *, target=_owned_oracle_child):
    """Contain this test's child only; timeout is failure, never retirement proof."""
    import multiprocessing
    import time

    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(case, parameter, sender))
    deadline = time.monotonic() + 15
    primary = None
    cleanup_errors = []
    retirement_confirmed = False
    startup_unknown = False
    record = None
    failure = None

    def retire_until(phase_deadline, signal):
        # Fixed phase deadlines bound attempts, not OS cooperation. An
        # interrupted join retries here; it cannot bypass the later kill phase.
        while True:
            try:
                if time.monotonic() >= phase_deadline:
                    return False
                if process.is_alive():
                    signal()
                process.join(max(0, phase_deadline - time.monotonic()))
                if not process.is_alive() and process.exitcode is not None:
                    return True
            except BaseException as error:
                cleanup_errors.append(error)

    try:
        process.start()
        sender.close()
        remaining = max(0, deadline - time.monotonic())
        if receiver.poll(remaining):
            record = receiver.recv()
        else:
            failure = "child receive deadline exceeded (containment failure)"
        process.join(max(0, deadline - time.monotonic()))
        if process.is_alive():
            failure = "child exit deadline exceeded (containment failure)"
        elif time.monotonic() > deadline:
            failure = "overall child deadline exceeded (containment failure)"
        elif process.exitcode != 0:
            failure = "child exited nonzero"
        elif (isinstance(record, tuple) and len(record) == 4
              and record[0] == "FAIL" and record[1] == case
              and record[2] in ("assertion", "error") and type(record[3]) is int):
            failure = f"{case}: controlled {record[2]} failure at line {record[3]}"
        elif record != ("PASS", case, "shutdown-complete"):
            failure = "child reported controlled failure or invalid protocol"
        if failure is not None:
            raise AssertionError(failure)
    except BaseException as error:
        primary = error
    finally:
        try:
            # Public pid, not a post-start assignment, establishes ownership if
            # interruption lands between successful start and the next line.
            try:
                pid = process.pid
            except BaseException as error:
                cleanup_errors.append(error)
                pid = None
            if pid is None:
                # Partial OS spawn without a published pid is unsupported. Do
                # not infer rejection, reap success, or permission to scan PIDs.
                startup_unknown = True
            else:
                termination_deadline = time.monotonic() + 2
                try:
                    retirement_confirmed = retire_until(termination_deadline, process.terminate)
                except BaseException as error:
                    cleanup_errors.append(error)
                if not retirement_confirmed:
                    kill_deadline = time.monotonic() + 2
                    try:
                        retirement_confirmed = retire_until(kill_deadline, process.kill)
                    except BaseException as error:
                        cleanup_errors.append(error)
                if retirement_confirmed:
                    try:
                        process.close()
                    except BaseException as error:
                        cleanup_errors.append(error)
        except BaseException as error:
            cleanup_errors.append(error)
        finally:
            # Endpoint closure is attempted even on startup or cleanup failure.
            # A live/unconfirmed Process handle is deliberately not closed.
            for endpoint in (sender, receiver):
                try:
                    endpoint.close()
                except BaseException as error:
                    cleanup_errors.append(error)

    if startup_unknown:
        status = "UNSUPPORTED_UNKNOWN_STARTUP: no published child pid; retirement unconfirmed"
        if primary is not None:
            BaseException.add_note(primary, status)
            raise primary
        if cleanup_errors:
            BaseException.add_note(cleanup_errors[0], status)
            raise cleanup_errors[0]
        raise AssertionError(status)
    if not retirement_confirmed:
        # Sustained interrupts/refused kill are unsupported, not a universal
        # cleanup guarantee. Preserve the original primary as failure context.
        error = AssertionError("CONTAINMENT_FAILURE: RETIREMENT_UNCONFIRMED")
        if primary is not None:
            raise error from primary
        if cleanup_errors:
            raise error from cleanup_errors[0]
        raise error
    if primary is not None:
        raise primary
    if cleanup_errors:
        raise cleanup_errors[0]


@pytest.mark.parametrize("retain_original", [False, True], ids=["drop-original", "retain-original"])
def test_owned_thread_wrapping_failure_releases_unpublished_request(retain_original):
    _owned_oracle_parent_runner("wrapping", retain_original)


def test_owned_thread_neutral_observers_do_not_retain_request_context():
    _owned_oracle_parent_runner("observers", None)


@pytest.mark.parametrize("cancel_source", ["caller", "wrapper"], ids=["caller", "wrapper"])
def test_owned_thread_queued_cancellation_provenance(cancel_source):
    _owned_oracle_parent_runner("queued", cancel_source)


@pytest.mark.parametrize("hook_fails", [False, True], ids=["hook-ok", "hook-error"])
def test_owned_thread_preserves_first_delivered_cancellation(hook_fails):
    _owned_oracle_parent_runner("first", hook_fails)


@pytest.mark.parametrize("mode", ["caller_and_wrapper", "worker_cancelled"],
                         ids=["caller-and-wrapper", "worker-cancelled"])
def test_owned_thread_waits_for_real_worker_cleanup(mode):
    _owned_oracle_parent_runner("cleanup", mode)


# Owned failure-ledger regressions. Keep these synchronous: even fatal delivery
# stays inside _capture_worker rather than crossing the pytest call boundary.
def _owned_ledger_cycle(outcome, *, primary=None, secondary=()):
    from pllm.runtime.planned_client import _capture_worker, _resolve_owned, _settle_owned

    settled = _settle_owned(outcome, primary=primary, secondary=secondary)
    return _capture_worker(_resolve_owned, settled)


def _owned_ledger_assert_originals(ledger, primary, originals):
    assert ledger is not None
    assert ledger.primary is primary
    assert len(ledger.errors) == len(originals)
    for original in originals:
        assert sum(error is original for error in ledger.errors) == 1
    for generated in ledger.generated:
        assert not any(generated is error for error in ledger.errors)


def _owned_ledger_public_leaves(error):
    from pllm.runtime.planned_client import _GROUP_CHILDREN

    # Deliberately no identity deduplication: duplicate public leaves must count.
    if issubclass(type(error), BaseExceptionGroup):
        return [leaf for child in _GROUP_CHILDREN.__get__(error, type(error))
                for leaf in _owned_ledger_public_leaves(child)]
    return [error]


_owned_ledger_pickle_reductions = []


class _OwnedLedgerCountingReducerError(RuntimeError):
    def __reduce__(self):
        _owned_ledger_pickle_reductions.append(self)
        raise AssertionError("ledger-only error reducer must not run")


def test_owned_repeated_recovery_preserves_originals():
    from pllm.runtime.planned_client import (
        _ERROR_CAUSE, _GROUP_CHILDREN, _WorkerOutcome, _owned_recover,
    )

    primary, secondary, later = ValueError("primary"), RuntimeError("secondary"), OSError("later")
    first_leaf, second_leaf = LookupError("first leaf"), ArithmeticError("second leaf")
    nested = ExceptionGroup("nested", [second_leaf])
    original_group = ExceptionGroup("original", [first_leaf, nested])
    children = _GROUP_CHILDREN.__get__(original_group, type(original_group))
    nested_children = _GROUP_CHILDREN.__get__(nested, type(nested))
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=primary,
                                  secondary=(secondary, original_group))
    first_presentation = _ERROR_CAUSE.__get__(primary, type(primary))
    assert any(first_presentation is group for group in outcome._ledger.generated)
    outcome = _owned_ledger_cycle(outcome)
    assert outcome.error is primary
    _owned_ledger_assert_originals(outcome._ledger, primary, (primary, secondary, original_group))
    recovered = _owned_recover(primary)
    _owned_ledger_assert_originals(recovered, primary, (primary, secondary, original_group))
    assert recovered is not outcome._ledger
    assert any(first_presentation is group for group in recovered.generated)

    outcome = _owned_ledger_cycle(outcome, secondary=(later,))
    assert outcome.error is primary
    for ledger in (outcome._ledger, _owned_recover(primary)):
        _owned_ledger_assert_originals(ledger, primary, (primary, secondary, original_group, later))
        assert any(first_presentation is group for group in ledger.generated)
        current = _ERROR_CAUSE.__get__(primary, type(primary))
        assert any(current is group for group in ledger.generated)
    assert _GROUP_CHILDREN.__get__(original_group, type(original_group)) is children
    assert children[0] is first_leaf and children[1] is nested
    assert _GROUP_CHILDREN.__get__(nested, type(nested)) is nested_children
    assert len(nested_children) == 1 and nested_children[0] is second_leaf


def test_owned_shared_fatal_singleton():
    from asyncio import CancelledError
    from pllm.runtime.planned_client import _GROUP_CHILDREN, _WorkerOutcome, _owned_recover

    cancelled = CancelledError("shared cancellation")
    original_group = BaseExceptionGroup("original", [cancelled])
    children = _GROUP_CHILDREN.__get__(original_group, type(original_group))
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=cancelled, secondary=(original_group,))
    for cycle in range(2):
        if cycle:
            outcome = _owned_ledger_cycle(outcome)
        assert outcome.error is cancelled
        leaves = _owned_ledger_public_leaves(outcome.error)
        assert len(leaves) == 1 and leaves[0] is cancelled
        for ledger in (outcome._ledger, _owned_recover(cancelled)):
            _owned_ledger_assert_originals(ledger, cancelled, (cancelled, original_group))
            assert not ledger.generated
        assert _GROUP_CHILDREN.__get__(original_group, type(original_group)) is children
        assert len(children) == 1 and children[0] is cancelled


def test_owned_distinct_fatal_mixed_group():
    from asyncio import CancelledError
    from pllm.runtime.planned_client import _GROUP_CHILDREN, _WorkerOutcome, _owned_recover

    cancelled, keyboard = CancelledError("cancelled"), KeyboardInterrupt("keyboard")
    original_group = BaseExceptionGroup("original", [cancelled, keyboard])
    children = _GROUP_CHILDREN.__get__(original_group, type(original_group))
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=cancelled, secondary=(original_group,))
    presentations = []
    for cycle in range(2):
        if cycle:
            outcome = _owned_ledger_cycle(outcome)
        presented = outcome.error
        assert type(presented) is BaseExceptionGroup
        assert presented is not original_group
        presentations.append(presented)
        public_children = _GROUP_CHILDREN.__get__(presented, type(presented))
        assert len(public_children) == 1 and public_children[0] is original_group
        leaves = _owned_ledger_public_leaves(presented)
        assert len(leaves) == 2
        assert sum(leaf is cancelled for leaf in leaves) == 1
        assert sum(leaf is keyboard for leaf in leaves) == 1
        for ledger in (outcome._ledger, _owned_recover(presented)):
            _owned_ledger_assert_originals(ledger, cancelled, (cancelled, original_group))
            for historical in presentations:
                assert any(historical is group for group in ledger.generated)
        assert _GROUP_CHILDREN.__get__(original_group, type(original_group)) is children
        assert len(children) == 2 and children[0] is cancelled and children[1] is keyboard


def test_owned_hostile_hooks_untouched():
    from pllm.runtime.planned_client import (
        _ERROR_CAUSE, _ERROR_DICT, _GROUP_CHILDREN, _WorkerOutcome, _owned_records, _owned_recover,
    )

    hooks = {"attribute": 0, "class": 0, "equal": 0}

    class AttributeFailure(RuntimeError):
        def __getattribute__(self, name):
            hooks["attribute"] += 1
            raise AssertionError("instance attribute hook called")

    class ClassFailure(RuntimeError):
        @property
        def __class__(self):
            hooks["class"] += 1
            raise AssertionError("instance class hook called")

    class EqualityFailure(RuntimeError):
        def __eq__(self, other):
            hooks["equal"] += 1
            raise AssertionError("instance equality hook called")

    primary, secondary, leaf = AttributeFailure("primary"), ClassFailure("secondary"), EqualityFailure("leaf")
    original_group = ExceptionGroup("original", [leaf])
    children = _GROUP_CHILDREN.__get__(original_group, type(original_group))
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=primary, secondary=(secondary, original_group))
    for cycle in range(2):
        if cycle:
            outcome = _owned_ledger_cycle(outcome)
        assert outcome.error is primary and type(primary) is AttributeFailure
        for ledger in (outcome._ledger, _owned_recover(primary)):
            _owned_ledger_assert_originals(ledger, primary, (primary, secondary, original_group))
        assert type(_ERROR_DICT.__get__(primary, type(primary))) is dict
        assert _owned_records(primary)
        assert _ERROR_CAUSE.__get__(primary, type(primary)) is not None
        assert _GROUP_CHILDREN.__get__(original_group, type(original_group)) is children
        assert len(children) == 1 and children[0] is leaf
        assert hooks == {"attribute": 0, "class": 0, "equal": 0}


def test_owned_string_slot_first_gap():
    from pllm.runtime.planned_client import (
        _ERROR_DICT, _OWNED_PROVENANCE_KEY, _WorkerOutcome, _owned_records,
    )

    primary, secondary = ValueError("primary"), RuntimeError("secondary")
    native = _ERROR_DICT.__get__(primary, type(primary))
    foreign = [(_OWNED_PROVENANCE_KEY + suffix, object()) for suffix in ("", "_0", "_2")]
    for key, sentinel in foreign:
        dict.__setitem__(native, key, sentinel)
    original_group = ExceptionGroup("original", [LookupError("leaf")])
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=primary, secondary=(secondary, original_group))
    for cycle in range(2):
        if cycle:
            outcome = _owned_ledger_cycle(outcome)
        assert outcome.error is primary
        for key, sentinel in foreign:
            assert dict.__getitem__(native, key) is sentinel
        record = dict.__getitem__(native, _OWNED_PROVENANCE_KEY + "_1")
        assert record.presented is primary
        assert any(record is item for item in _owned_records(primary))
        _owned_ledger_assert_originals(outcome._ledger, primary, (primary, secondary, original_group))
        assert len(native) == 4


def test_owned_ledger_record_immutable():
    from pllm.runtime.planned_client import _ERROR_DICT, _WorkerOutcome, _owned_records

    primary, secondary = ValueError("primary"), RuntimeError("secondary")
    original_group = ExceptionGroup("original", [LookupError("leaf")])
    outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=primary, secondary=(secondary, original_group))
    native = _ERROR_DICT.__get__(primary, type(primary))
    bindings = tuple(dict.items(native))
    record = _owned_records(primary)[0]
    ledger = record.ledger
    for target, fields in ((ledger, ("primary", "errors", "generated", "generation", "history", "external")),
                           (record, ("presented", "ledger"))):
        for field in fields:
            before = getattr(target, field)
            with pytest.raises(TypeError):
                setattr(target, field, object())
            assert getattr(target, field) is before
            with pytest.raises(TypeError):
                delattr(target, field)
            assert getattr(target, field) is before
        with pytest.raises(TypeError):
            setattr(target, "fresh_owned_regression_attribute", object())
        absent = object()
        assert getattr(target, "fresh_owned_regression_attribute", absent) is absent
    assert len(native) == len(bindings)
    for key, value in bindings:
        assert dict.__getitem__(native, key) is value
    assert record.presented is primary and record.ledger is ledger
    _owned_ledger_assert_originals(outcome._ledger, primary, (primary, secondary, original_group))


def test_owned_pickle_inert_record():
    import pickle
    from pllm.runtime.planned_client import (
        _ERROR_CAUSE, _ERROR_DICT, _OwnedFailureLedger, _OwnedProvenance,
        _owned_inert_provenance_marker, _owned_records, _owned_recover, _owned_tag,
    )

    primary = ValueError("pickle primary")
    original_group = ExceptionGroup("private self-containing group", [primary])
    secondary = _OwnedLedgerCountingReducerError("private ledger-only secondary")
    before = len(_owned_ledger_pickle_reductions)
    record = _owned_tag(_OwnedProvenance(
        primary, _OwnedFailureLedger((primary, original_group, secondary), primary)))
    assert record is not None and record.presented is primary
    _owned_ledger_assert_originals(record.ledger, primary, (primary, original_group, secondary))
    assert any(record is item for item in _owned_records(primary))
    assert _ERROR_CAUSE.__get__(primary, type(primary)) is None
    reduced = record.__reduce__()
    assert len(reduced) == 2 and reduced[0] is _owned_inert_provenance_marker
    assert type(reduced[1]) is tuple and len(reduced[1]) == 0
    restored = pickle.loads(pickle.dumps(primary))
    assert type(restored) is ValueError and restored is not primary
    assert BaseException.__dict__["args"].__get__(restored, type(restored)) == ("pickle primary",)
    assert len(_owned_ledger_pickle_reductions) == before
    original_native = _ERROR_DICT.__get__(primary, type(primary))
    restored_native = _ERROR_DICT.__get__(restored, type(restored))
    assert len(restored_native) == len(original_native)
    assert _owned_records(restored) == []
    assert _owned_recover(restored) is None
    assert record.presented is primary
    _owned_ledger_assert_originals(_owned_recover(primary), primary, (primary, original_group, secondary))


class _MaskedOwnedFutureFault:
    """Delegate to a real Future; faults arm only AFTER real pool join."""

    def __init__(self, real, executor, mode):
        self.real, self.executor, self.mode = real, executor, mode
        self.calls = {name: 0 for name in ("done", "cancelled", "exception", "result")}

    def done(self):
        if self.executor.joined:
            self.calls["done"] += 1
            if self.mode == "pending":
                return False  # Explicit negative-contract adapter fault.
            if self.mode == "inspection":
                raise self.executor.inspection_error
        return self.real.done()

    def cancelled(self):
        if self.executor.joined:
            self.calls["cancelled"] += 1
        return self.real.cancelled()

    def exception(self):
        if self.executor.joined:
            self.calls["exception"] += 1
        return self.real.exception()

    def result(self):
        if self.executor.joined:
            self.calls["result"] += 1
        return self.real.result()


class _MaskedOwnedPoolFault:
    def __init__(self, pool, modes, inspection_error=None):
        self.pool, self.modes, self.inspection_error = pool, modes, inspection_error
        self.joined, self.futures = False, []

    def submit(self, function, *args, **kwargs):
        real = self.pool.submit(function, *args, **kwargs)
        future = _MaskedOwnedFutureFault(real, self, self.modes[len(self.futures)])
        self.futures.append(future)
        return future

    def shutdown(self, wait=True):
        result = self.pool.shutdown(wait=wait)
        assert wait is True
        self.joined = True  # Never precedes or substitutes for actual shutdown.
        return result


def _masked_owned_launch(executor, roots, gates, passes, *, published):
    import threading
    from pllm.runtime import masked_wire as wire

    sentinel = object()
    destination = wire._SlotDestination(sentinel)
    slot = wire._FutureSlot(destination)
    roots.append(slot)  # Custody BEFORE any executor submission.
    gate = threading.Event()
    gates.append(gate)
    chunk = wire._IssuedChunk()
    assert chunk.client is None and chunk.payloads is None
    state = {"slot": slot, "destination": destination, "sentinel": sentinel,
             "chunk": chunk, "acquisitions": 0}

    def acquire():
        state["acquisitions"] += 1
        assert gate.wait(5)
        return chunk  # Inert record only; no native client acquisition.

    retirement = wire._RetirementPass()
    passes.append(retirement)
    wire._submit_future_owned(slot, executor, acquire, (), dispatch_lock=threading.Lock(),
                              permitted=lambda: published, retirement_pass=retirement)
    gate.set()
    future = slot.future
    real = future.real if type(future) is _MaskedOwnedFutureFault else future
    real.result(timeout=5)  # Wait on the REAL driver, before arming any fault.
    assert real.done() and slot.submission_state == "known"
    with slot.ticket._condition:
        assert slot.ticket._retired and slot.ticket._published is published
        assert slot.ticket._aborted is not published
        state["ticket_outcome"] = slot.ticket._outcome
    assert state["ticket_outcome"] is not None
    assert state["acquisitions"] == int(published)
    assert slot.destination is destination and destination.value is sentinel
    return state


def _masked_owned_adoption_pass(slot, passes):
    from pllm.runtime import masked_wire as wire
    from pllm.runtime import planned_client as owned

    retirement = wire._RetirementPass()
    passes.append(retirement)
    return retirement.attempt(slot, "adopt", lambda: owned._capture_worker(wire._adopt_future_owned, slot))


def _masked_owned_unpublished_gate(monkeypatch, parameter):
    from concurrent.futures import ThreadPoolExecutor
    from pllm.runtime import masked_wire as wire

    assert parameter == "known-done"
    roots, gates, passes = [], [], []
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        state = _masked_owned_launch(pool, roots, gates, passes, published=False)
        slot, destination = state["slot"], state["destination"]
        future = slot.future
        assert future.done() and not slot.bootstrap_exited
        first = _masked_owned_adoption_pass(slot, passes)
        assert first.error is None and first.value[1] is False
        assert not slot.release_complete and not slot.adoption_committed
        assert slot.future is future and destination.value is state["sentinel"]
        with slot.ticket._condition:
            assert slot.ticket._retired and slot.ticket._aborted and not slot.ticket._published
            assert slot.ticket._outcome is state["ticket_outcome"]
            assert not slot.ticket._consumed
        assert not slot.unpublished_shutdown_observation.started
        shutdown = wire._shutdown_slots_owned(pool, roots)
        assert shutdown.error is None and slot.bootstrap_exited
        second = _masked_owned_adoption_pass(slot, passes)
        assert second.error is None and second.value[1] is True
        assert slot.release_complete and slot.adoption_committed and slot.future is None
        assert destination.value is None and slot.destination is destination
        assert slot.unpublished_shutdown_observation.committed
        with slot.ticket._condition:
            assert slot.ticket._consumed and slot.ticket._outcome is None
        assert state["acquisitions"] == 0 and roots[0] is slot
    finally:
        for gate in gates:
            gate.set()
        monkeypatch.undo()
        pool.shutdown(wait=True)


def _masked_owned_pending_after_shutdown(monkeypatch, publication):
    from concurrent.futures import ThreadPoolExecutor
    from pllm.runtime import masked_wire as wire

    roots, gates, passes = [], [], []
    pool = ThreadPoolExecutor(max_workers=2)
    executor = _MaskedOwnedPoolFault(pool, ("pending", "normal"))
    try:
        state = _masked_owned_launch(executor, roots, gates, passes,
                                     published=publication == "published")
        sibling = _masked_owned_launch(executor, roots, gates, passes, published=True)
        slot, future = state["slot"], state["slot"].future
        assert not executor.joined and future.real.done()
        assert wire._shutdown_slots_owned(executor, roots).error is None
        assert executor.joined and all(item.bootstrap_exited for item in roots)
        captured = _masked_owned_adoption_pass(slot, passes)
        assert captured.error is None
        assert future.calls == {"done": 1, "cancelled": 0, "exception": 0, "result": 0}
        assert not slot.future_settled  # False done() is never settlement proof.
        if publication == "published":
            assert captured.value[1] is False and not slot.release_complete
            assert slot.future is future and not slot.adoption_committed
            assert slot.destination is state["destination"]
            assert slot.destination.value is state["sentinel"]
            assert not slot.unpublished_shutdown_observation.started
            with slot.ticket._condition:
                assert slot.ticket._retired and slot.ticket._published
                assert slot.ticket._outcome is state["ticket_outcome"]
                assert slot.ticket._outcome.value is state["chunk"]
                assert not slot.ticket._consumed
        else:
            assert publication == "unpublished"
            assert captured.value[1] is True and slot.release_complete
            observation = slot.unpublished_shutdown_observation
            assert observation.started and observation.finished and observation.committed
            assert observation.outcome is None and observation.interruption is None
            assert slot.future is None and slot.destination.value is None
            again = _masked_owned_adoption_pass(slot, passes)
            assert again.error is None and again.value[1] is True
            assert future.calls == {"done": 1, "cancelled": 0, "exception": 0, "result": 0}
        independent = _masked_owned_adoption_pass(sibling["slot"], passes)
        assert independent.error is None and independent.value[1] is True
        assert sibling["slot"].release_complete and sibling["slot"].future_settled
        assert sibling["destination"].value is sibling["chunk"]
        assert sibling["acquisitions"] == 1
        if publication == "published":
            assert slot.future is future and slot.destination.value is state["sentinel"]
            assert not slot.release_complete
        # Deliberately broken adapter contract AFTER real join, not fake shutdown.
    finally:
        for gate in gates:
            gate.set()
        monkeypatch.undo()
        pool.shutdown(wait=True)


def _masked_owned_take_commit_retry(monkeypatch, parameter):
    from concurrent.futures import ThreadPoolExecutor
    from pllm.runtime import masked_wire as wire

    assert parameter == "after-real-take"
    roots, gates, passes = [], [], []
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        state = _masked_owned_launch(pool, roots, gates, passes, published=True)
        slot, destination = state["slot"], state["destination"]
        assert wire._shutdown_slots_owned(pool, roots).error is None
        original_take = type(slot.ticket).take_outcome
        original_adopt = destination.adopt
        takes, adoptions = [], []
        failure = RuntimeError("after actual take and clear")

        def take(ticket):
            result = original_take(ticket)
            if ticket is slot.ticket:
                takes.append(result)
                assert result is state["ticket_outcome"]
                with ticket._condition:
                    assert ticket._consumed and ticket._outcome is None
                if len(takes) == 1:
                    raise failure
            return result

        def adopt(outcome):
            original_adopt(outcome)
            adoptions.append((outcome, destination.value))

        monkeypatch.setattr(type(slot.ticket), "take_outcome", take)
        monkeypatch.setattr(destination, "adopt", adopt)
        first = _masked_owned_adoption_pass(slot, passes)
        assert first.error is None and first.value[1] is True
        assert len(takes) == 1 and takes[0] is state["ticket_outcome"]
        assert len(adoptions) == 1 and adoptions[0][1] is state["chunk"]
        assert slot.destination is destination and destination.value is state["chunk"]
        assert slot.release_complete and slot.adoption_committed and slot.future is None
        assert slot.ticket_delivered is None and slot.delivered is None
        nodes = _owned_extended_semantic_history(first.value[0].error, first.value[0]._ledger)
        assert any(node is failure for node in nodes)
        again = _masked_owned_adoption_pass(slot, passes)
        assert again.error is None and again.value[1] is True
        assert len(takes) == 1 and len(adoptions) == 1 and state["acquisitions"] == 1
        assert destination.value is state["chunk"]
        # DEFERRED: consumed=True with outcome STILL PRESENT has no verified
        # bounded interruption seam. Never manufacture Ticket flags to cover it.
    finally:
        for gate in gates:
            gate.set()
        monkeypatch.undo()
        pool.shutdown(wait=True)


def _masked_owned_inspection_custody_retry(monkeypatch, fault):
    from concurrent.futures import ThreadPoolExecutor
    from pllm.runtime import masked_wire as wire
    from pllm.runtime import planned_client as owned

    inspection = RuntimeError("same retained inspection error")
    child = LookupError("inspection history child")
    group = ExceptionGroup("inspection captured history", [child])
    authentic = _owned_ledger_cycle(owned._WorkerOutcome(), primary=inspection, secondary=(group,))
    assert authentic._ledger is not None and owned._owned_records(inspection)
    roots, gates, passes = [], [], []
    pool = ThreadPoolExecutor(max_workers=1)
    executor = _MaskedOwnedPoolFault(pool, ("inspection",), inspection)
    try:
        state = _masked_owned_launch(executor, roots, gates, passes, published=False)
        slot, destination = state["slot"], state["destination"]
        future = slot.future
        assert wire._shutdown_slots_owned(executor, roots).error is None
        assert executor.joined and slot.bootstrap_exited and future.real.done()
        with slot.ticket._condition:
            assert slot.ticket._retired and slot.ticket._aborted and not slot.ticket._published
        observation = slot.unpublished_shutdown_observation
        failure = OSError("separate adoption or history commit failure")
        original_adopt = destination.adopt
        adoptions = {"attempts": 0, "successful": 0}

        class AppendOnceFault(list):
            failed = False

            def append(self, snapshot):
                if (fault != "destination" and not self.failed
                        and snapshot is observation.snapshots[0]):
                    self.failed = True
                    if fault == "append-after":
                        list.append(self, snapshot)
                    raise failure
                return list.append(self, snapshot)

        def adopt(outcome):
            adoptions["attempts"] += 1
            if fault == "destination" and adoptions["attempts"] == 1:
                raise failure
            original_adopt(outcome)
            adoptions["successful"] += 1

        history = AppendOnceFault(slot.observations)
        monkeypatch.setattr(slot, "observations", history)
        monkeypatch.setattr(destination, "adopt", adopt)
        first = _masked_owned_adoption_pass(slot, passes)
        first_pass = passes[-1]
        assert any(item is first for item in first_pass.outcomes.values())
        assert observation.started and observation.finished
        full, snapshot = observation.outcome, observation.snapshots[0]
        assert type(full) is owned._WorkerOutcome and full.error is inspection
        assert type(full._ledger) is owned._OwnedFailureLedger
        assert type(snapshot) is owned._WorkerOutcome and snapshot.error is inspection
        saved = (full.value, full.error, full._ledger)
        assert observation.interruption is None and observation.snapshots[1] is None
        assert future.calls == {"done": 1, "cancelled": 0, "exception": 0, "result": 0}
        assert not slot.future_settled and not slot.release_complete
        assert slot.future is future and slot.destination is destination
        assert destination.value is state["sentinel"]
        if fault == "destination":
            assert first.error is None and first.value[1] is False
            assert observation.committed and sum(item is snapshot for item in slot.observations) == 1
            failure_custody = first.value[0]
            # Aggregate publication failures can also reach this error through provenance.
            separate = [item for item in slot.observations if item._ledger.primary is failure]
            assert len(separate) == 1 and separate[0] is not snapshot and separate[0] is not full
        else:
            assert fault in ("append-before", "append-after")
            assert first.error is failure and history.failed and not observation.committed
            assert sum(item is snapshot for item in slot.observations) == int(fault == "append-after")
            failure_custody = passes[-1].settle(owned._WorkerOutcome())
        failure_nodes = _owned_extended_semantic_history(failure_custody.error, failure_custody._ledger)
        assert any(node is failure for node in failure_nodes)
        retry = _masked_owned_adoption_pass(slot, passes)
        assert retry.error is None and retry.value[1] is True
        assert observation.committed and slot.release_complete and slot.adoption_committed
        assert observation.outcome is full and observation.snapshots[0] is snapshot
        assert all(left is right for left, right in zip((full.value, full.error, full._ledger), saved))
        assert sum(item is snapshot for item in slot.observations) == 1
        assert future.calls == {"done": 1, "cancelled": 0, "exception": 0, "result": 0}
        assert not slot.future_settled and slot.future is None
        assert slot.destination is destination and destination.value is None
        assert adoptions["successful"] == 1
        assert adoptions["attempts"] == (2 if fault == "destination" else 1)
        assert state["acquisitions"] == 0
        assert any(item is first for item in first_pass.outcomes.values())
        if fault == "destination":
            assert sum(item is separate[0] for item in slot.observations) == 1
        for retained in (full, snapshot, slot.settled()):
            physical = _owned_transport_physical_history(retained)
            semantic = _owned_extended_semantic_history(retained.error, retained._ledger)
            for nodes in (physical, semantic):
                assert any(node is inspection for node in nodes)
                assert any(node is group for node in nodes) and any(node is child for node in nodes)
                assert any(type(node) is owned._OwnedFailureLedger for node in nodes)
                assert any(type(node) is owned._OwnedProvenance for node in nodes)
        assert any(node is failure for node in _owned_transport_physical_history(failure_custody))
        again = _masked_owned_adoption_pass(slot, passes)
        assert again.error is None and again.value[1] is True
        assert sum(item is snapshot for item in slot.observations) == 1
        assert future.calls == {"done": 1, "cancelled": 0, "exception": 0, "result": 0}
        assert adoptions["successful"] == 1
    finally:
        for gate in gates:
            gate.set()
        monkeypatch.undo()
        pool.shutdown(wait=True)


def _masked_owned_oracle_child(case, parameter, connection):
    """Fixed report only AFTER hooks restore and actual pool shutdown returns."""
    scenarios = {
        "masked-unpublished-gate": _masked_owned_unpublished_gate,
        "masked-pending-after-shutdown": _masked_owned_pending_after_shutdown,
        "masked-take-commit": _masked_owned_take_commit_retry,
        "masked-inspection-custody": _masked_owned_inspection_custody_retry,
    }
    try:
        try:
            with pytest.MonkeyPatch.context() as patch:
                scenarios[case](patch, parameter)
        except BaseException as error:
            trace = BaseException.__dict__["__traceback__"].__get__(error, type(error))
            line = 0
            while trace is not None:
                line = trace.tb_lineno
                trace = trace.tb_next
            category = "assertion" if issubclass(type(error), AssertionError) else "error"
            connection.send(("FAIL", case, category, line))
        else:
            connection.send(("PASS", case, "shutdown-complete"))
    finally:
        connection.close()


@pytest.mark.parametrize("state", ["known-done"])
def test_masked_unpublished_known_done_requires_real_shutdown(state):
    _owned_oracle_parent_runner("masked-unpublished-gate", state, target=_masked_owned_oracle_child)


@pytest.mark.parametrize("publication", ["unpublished", "published"])
def test_masked_pending_future_after_real_shutdown_is_not_settlement(publication):
    _owned_oracle_parent_runner("masked-pending-after-shutdown", publication, target=_masked_owned_oracle_child)


@pytest.mark.parametrize("fault", ["after-real-take"])
def test_masked_release_commit_retry_after_real_ticket_take(fault):
    _owned_oracle_parent_runner("masked-take-commit", fault, target=_masked_owned_oracle_child)


@pytest.mark.parametrize("fault", ["append-before", "append-after", "destination"])
def test_masked_inspection_failure_custody_commit_retry(fault):
    _owned_oracle_parent_runner("masked-inspection-custody", fault, target=_masked_owned_oracle_child)


def test_owned_foreign_record_ignored_preserved():
    from pllm.runtime.planned_client import (
        _ERROR_CAUSE, _ERROR_DICT, _GROUP_CHILDREN, _OWNED_PROVENANCE_KEY,
        _OwnedFailureLedger, _OwnedProvenance, _WorkerOutcome, _owned_genuine_record,
        _owned_records, _owned_recover, _owned_tag,
    )

    primary, foreign_owner = ValueError("primary"), RuntimeError("foreign owner")
    original_group = ExceptionGroup("private primary group", [primary])
    foreign_group = ExceptionGroup("private foreign group", [foreign_owner])
    foreign_outcome = _owned_ledger_cycle(_WorkerOutcome(), primary=foreign_owner, secondary=(foreign_group,))
    assert foreign_outcome.error is foreign_owner
    foreign_record = _owned_records(foreign_owner)[0]
    foreign_ledger = foreign_record.ledger
    _owned_ledger_assert_originals(foreign_ledger, foreign_owner, (foreign_owner, foreign_group))
    assert foreign_ledger.history
    assert _owned_genuine_record(foreign_record, foreign_owner)
    assert not _owned_genuine_record(foreign_record, primary)
    native = _ERROR_DICT.__get__(primary, type(primary))
    foreign_key = _OWNED_PROVENANCE_KEY + "_0"
    dict.__setitem__(native, foreign_key, foreign_record)
    genuine = _owned_tag(_OwnedProvenance(
        primary, _OwnedFailureLedger((primary, original_group), primary)))
    assert genuine is not None and genuine.presented is primary
    genuine_key = _OWNED_PROVENANCE_KEY + "_1"
    entries = tuple(dict.items(native))
    assert len(entries) == 2
    assert entries[0][0] == foreign_key and entries[0][1] is foreign_record
    assert entries[1][0] == genuine_key and entries[1][1] is genuine
    assert dict.__getitem__(native, foreign_key) is foreign_record
    records = _owned_records(primary)
    assert any(item is genuine for item in records)
    assert not any(item is foreign_record for item in records)
    outcome = _WorkerOutcome(error=primary)
    _owned_ledger_assert_originals(outcome._ledger, primary, (primary, original_group))
    assert _ERROR_CAUSE.__get__(primary, type(primary)) is None

    retagged = _owned_tag(genuine)
    assert retagged is not None and retagged.presented is primary
    assert dict.__getitem__(native, genuine_key) is retagged
    assert dict.__getitem__(native, foreign_key) is foreign_record
    outcome = _owned_ledger_cycle(outcome)
    assert outcome.error is primary
    for ledger in (outcome._ledger, _owned_recover(primary)):
        _owned_ledger_assert_originals(ledger, primary, (primary, original_group))
    assert _ERROR_CAUSE.__get__(primary, type(primary)) is None
    children = _GROUP_CHILDREN.__get__(original_group, type(original_group))
    assert len(children) == 1 and children[0] is primary
    assert dict.__getitem__(native, foreign_key) is foreign_record
    assert foreign_record.presented is foreign_owner and foreign_record.ledger is foreign_ledger
    _owned_ledger_assert_originals(foreign_ledger, foreign_owner, (foreign_owner, foreign_group))


class _OwnedExtendedRequest:
    """Successful payload lifetime is separate from the strongly rooted gates."""

    def __init__(self, state):
        self.state = state

    def __call__(self, argument):
        state = self.state
        state["calls"] += 1
        state["body_entered"].set()
        try:
            assert state["body_release"].wait(8), "worker body gate not released"
            if state["error"] is not None:
                raise state["error"]
            return state["value"]
        finally:
            state["cleanup_entered"].set()
            assert state["cleanup_release"].wait(8), "worker finally gate not released"
            state["cleanup_finished"].set()


async def _owned_extended_start(monkeypatch, *, error=None, clear_caller_context=False):
    import asyncio
    import threading
    import weakref
    from contextvars import ContextVar
    from pllm.runtime import planned_client as owned

    loop = asyncio.get_running_loop()
    submit = loop.run_in_executor
    secret = ContextVar("extended_owned_request", default=None)
    state = {name: threading.Event() for name in (
        "body_entered", "body_release", "cleanup_entered", "cleanup_release", "cleanup_finished")}
    state.update(error=error, value=object(), calls=0, signals=0)

    def observe_submission(executor, function, *args):
        assert executor is None
        state["driver"] = function
        state["ticket"] = function.__self__
        future = submit(executor, function, *args)
        state["future"] = future
        return future

    def cancel():
        state["signals"] += 1

    monkeypatch.setattr(loop, "run_in_executor", observe_submission)
    if clear_caller_context:
        copy = owned.copy_context

        def copy_then_release_caller_binding():
            # Keep the real copied worker Context, not a synthetic transport.
            # The caller explicitly relinquishes its own independent binding;
            # otherwise a still-pending caller Task legitimately roots it.
            context = copy()
            secret.set(None)
            return context

        monkeypatch.setattr(owned, "copy_context", copy_then_release_caller_binding)
    request, argument, marker = _OwnedExtendedRequest(state), _OwnedOracleMarker(), _OwnedOracleMarker()
    state["references"] = tuple(weakref.ref(value) for value in (request, argument, marker))
    token = secret.set(marker)
    try:
        state["task"] = asyncio.create_task(owned._capture_async(
            owned._owned_thread(request, argument, cancel=cancel)))
    finally:
        secret.reset(token)
    return state


async def _owned_extended_release(state):
    state["body_release"].set()
    state["cleanup_release"].set()
    if not state["task"].done():
        await _owned_oracle_settle(state["task"])


def _owned_extended_notification_hook(monkeypatch, state, site, sentinel, *, check_references=False):
    import threading

    ticket = state["ticket"]
    receiver, method = ((ticket._condition, "notify_all") if site == "ready"
                        else (ticket._retirement, "set"))
    original = getattr(receiver, method)
    acknowledged = threading.Event()

    def notify():
        # Body-finally ACK arms this hook, never an assumed notification count.
        if state["cleanup_finished"].is_set():
            assert ticket._payload is None
            assert ticket._retired is False
            if check_references:
                assert all(reference() is None for reference in state["references"])
            acknowledged.set()
            raise sentinel
        return original()

    monkeypatch.setattr(receiver, method, notify)
    return acknowledged


async def _owned_extended_duplicate_driver(monkeypatch, result_kind):
    original = RuntimeError("first worker error") if result_kind == "error" else None
    state = await _owned_extended_start(monkeypatch, error=original)
    try:
        await _owned_oracle_until(state["body_entered"].is_set)
        ticket = state["ticket"]
        duplicate = state["driver"]()
        from pllm.runtime.planned_client import _WorkerOutcome
        assert type(duplicate) is _WorkerOutcome
        assert type(duplicate.error) is RuntimeError
        assert duplicate.error.args == ("owned ticket driver rejected",)
        assert duplicate.value is None
        assert state["calls"] == 1 and ticket._outcome is None
        assert ticket.snapshot()["published"] is True
        assert ticket.snapshot()["retired"] is False
        assert not state["task"].done()
        state["body_release"].set()
        await _owned_oracle_until(state["cleanup_entered"].is_set)
        assert not state["task"].done() and not state["cleanup_finished"].is_set()
        state["cleanup_release"].set()
        outcome = await _owned_oracle_settle(state["task"])
        assert state["cleanup_finished"].is_set() and ticket.snapshot()["retired"]
        assert state["calls"] == 1
        if result_kind == "error":
            assert outcome.error is original and outcome.value is None
        else:
            assert outcome.error is None and outcome.value is state["value"]
    finally:
        await _owned_extended_release(state)


async def _owned_extended_notification_failure(monkeypatch, site):
    state = await _owned_extended_start(monkeypatch)
    sentinel = RuntimeError("final notification failed")
    try:
        await _owned_oracle_until(state["body_entered"].is_set)
        acknowledged = _owned_extended_notification_hook(monkeypatch, state, site, sentinel)
        ticket = state["ticket"]
        # Predicate ACK only: no claim that a Condition waiter is registered.
        assert not state["body_release"].is_set()
        assert ticket.wait_retired(0) is False
        assert not state["task"].done()
        state["body_release"].set()
        await _owned_oracle_until(state["cleanup_entered"].is_set)
        assert not state["task"].done() and ticket.wait_retired(0) is False
        state["cleanup_release"].set()
        outcome = await _owned_oracle_settle(state["task"])
        assert acknowledged.is_set() and state["cleanup_finished"].is_set()
        assert ticket.wait_retired(0) is True
        assert any(error is sentinel for error in _owned_oracle_error_graph(outcome.error))
    finally:
        await _owned_extended_release(state)


async def _owned_extended_reference_clear(monkeypatch, parameter):
    assert parameter == "value"
    state = await _owned_extended_start(monkeypatch, clear_caller_context=True)
    sentinel = RuntimeError("reference-clear notification failed")
    try:
        await _owned_oracle_until(state["body_entered"].is_set)
        assert all(reference() is not None for reference in state["references"])
        acknowledged = _owned_extended_notification_hook(
            monkeypatch, state, "retired", sentinel, check_references=True)
        state["body_release"].set()
        await _owned_oracle_until(state["cleanup_entered"].is_set)
        assert not state["task"].done() and not state["cleanup_finished"].is_set()
        state["cleanup_release"].set()
        outcome = await _owned_oracle_settle(state["task"])
        assert acknowledged.is_set() and state["cleanup_finished"].is_set()
        assert outcome.error is sentinel
        assert all(reference() is None for reference in state["references"])
    finally:
        await _owned_extended_release(state)


async def _owned_extended_final_checkpoint(monkeypatch, parameter):
    import asyncio
    from pllm.runtime import planned_client as owned

    owner, terminal = parameter
    reached, terminal_release = asyncio.Event(), asyncio.Event()
    first_ce = asyncio.CancelledError("first checkpoint cancellation")
    completion_checkpoint = owned._OwnedWaitState.completion_checkpoint
    observations = {"attempts": 0}
    state = None
    value = object()

    async def completion(self):
        original_checkpoint = self.checkpoint

        async def checkpoint(delay):
            observations["attempts"] += 1
            assert delay == 0
            if observations["attempts"] <= 2:
                self.wait_failed = True
                return owned._WAIT_FAILED_BEFOREYIELD
            assert observations["attempts"] == 3
            if owner == "thread":
                assert state["cleanup_finished"].is_set()
                assert state["ticket"].wait_retired(0) is True
            else:
                assert future.done() and future.result() is carrier
            reached.set()
            await terminal_release.wait()
            self.wait_failed = False
            if terminal == "caller_ce":
                self.caller_cancel(first_ce)
                return owned._CALLER_CANCEL_DELIVERED
            return owned._YIELDED

        # Preserve the actual completion retry loop, inject this instance only.
        monkeypatch.setattr(self, "checkpoint", checkpoint)
        try:
            return await completion_checkpoint(self)
        finally:
            self.checkpoint = original_checkpoint

    monkeypatch.setattr(owned._OwnedWaitState, "completion_checkpoint", completion)
    if owner == "thread":
        state = await _owned_extended_start(monkeypatch)
        task = state["task"]
    else:
        future = asyncio.get_running_loop().create_future()
        carrier = owned._WorkerOutcome(value=value)
        future.set_result(carrier)
        observations["signals"] = 0

        def cancel():
            observations["signals"] += 1

        task = asyncio.create_task(owned._capture_async(owned._drain_owned(future, cancel=cancel)))
    try:
        if state is not None:
            await _owned_oracle_until(state["body_entered"].is_set)
            state["body_release"].set()
            await _owned_oracle_until(state["cleanup_entered"].is_set)
            state["cleanup_release"].set()
        await _owned_oracle_until(reached.is_set)
        assert observations["attempts"] == 3 and not task.done()
        assert not terminal_release.is_set()
        terminal_release.set()
        outer = await _owned_oracle_settle(task)
        if owner == "drain":
            assert outer.error is None and type(outer.value) is owned._WorkerOutcome
            outcome = outer.value
            signals = observations["signals"]
        else:
            outcome, signals = outer, state["signals"]
        if terminal == "caller_ce":
            assert outcome.error is first_ce and signals == 1
        else:
            assert outcome.error is None and signals == 0
            assert outcome.value is (state["value"] if state is not None else value)
        assert observations["attempts"] == 3
    finally:
        terminal_release.set()
        if state is not None:
            await _owned_extended_release(state)
        elif not task.done():
            await _owned_oracle_settle(task)


async def _owned_extended_notification_cancellation(monkeypatch, mode):
    import asyncio

    worker_ce = asyncio.CancelledError("worker cancellation")
    state = await _owned_extended_start(monkeypatch, error=worker_ce if mode == "worker_ce" else None)
    sentinel = RuntimeError("retirement notification failed")
    delivered = []
    original_sleep = asyncio.sleep

    async def observed_sleep(delay, result=None):
        if asyncio.current_task() is state["task"]:
            try:
                return await original_sleep(delay, result=result)
            except asyncio.CancelledError as error:
                delivered.append(error)
                raise
        return await original_sleep(delay, result=result)

    monkeypatch.setattr(asyncio, "sleep", observed_sleep)
    try:
        await _owned_oracle_until(state["body_entered"].is_set)
        acknowledged = _owned_extended_notification_hook(monkeypatch, state, "retired", sentinel)
        if mode == "caller_repeated":
            state["task"].cancel("first delivered caller cancellation")
            await _owned_oracle_until(lambda: len(delivered) == 1 and state["signals"] == 1)
            assert not state["task"].done() and not state["cleanup_entered"].is_set()
            state["task"].cancel("second delivered caller cancellation")
            await _owned_oracle_until(lambda: len(delivered) == 2)
            assert delivered[0] is not delivered[1]
            assert delivered[0] is not worker_ce and state["signals"] == 1
        state["body_release"].set()
        await _owned_oracle_until(state["cleanup_entered"].is_set)
        assert not state["task"].done() and not state["cleanup_finished"].is_set()
        state["cleanup_release"].set()
        outcome = await _owned_oracle_settle(state["task"])
        assert acknowledged.is_set() and state["cleanup_finished"].is_set()
        assert state["ticket"].wait_retired(0) is True
        assert any(error is sentinel for error in _owned_oracle_error_graph(outcome.error))
        if mode == "caller_repeated":
            _assert_repeated_cancellation(outcome, delivered, sentinel)
            assert state["signals"] == 1
        else:
            assert outcome.error is worker_ce and state["signals"] == 0 and not delivered
    finally:
        await _owned_extended_release(state)


class _OwnedExtendedQueuedSubmission(_QueuedOwnedSubmission):
    """Additive real-Future lookup faults; queued drivers remain unexecuted."""

    def __init__(self, loop, secret, mode, parameter):
        super().__init__(loop, secret)
        self.mode, self.parameter = mode, parameter
        self.armed = None
        self.getters = dict.fromkeys(("done", "add_done_callback", "cancelled", "exception"), 0)
        self.invokes = dict.fromkeys(self.getters, 0)
        self.returned = 0
        self.roots, self.factory_references = {}, []
        fixture, base = self, self.future_type

        class ExtendedFuture(base):
            def __getattribute__(self, name):
                if name in fixture.getters:
                    fixture.getters[name] += 1
                    if fixture.armed == name:
                        raise fixture.roots["primary"]
                return super().__getattribute__(name)

            def done(self):
                fixture.invokes["done"] += 1
                return super().done()

            def add_done_callback(self, callback, *, context=None):
                fixture.invokes["add_done_callback"] += 1
                return super().add_done_callback(callback, context=context)

            def cancelled(self):
                fixture.invokes["cancelled"] += 1
                return super().cancelled()

            def exception(self):
                fixture.invokes["exception"] += 1
                result = super().exception()
                if fixture.mode == "foreign" and fixture.parameter == "future_exception_return":
                    assert result is fixture.roots["primary"]
                    fixture.returned += 1
                return result

        self.future_type = ExtendedFuture

    def submit(self, executor, driver, *args):
        future = super().submit(executor, driver, *args)
        future.boundary_error = self.roots["primary"]
        if self.mode == "parent_getter":
            self.armed = self.parameter
        if self.mode == "foreign":
            if self.parameter == "submit_raise":
                raise future.boundary_error
            # Keep the dirty original at inspection, without also seeding
            # CPython Future's independent traceback cache for later replay.
            original = future.boundary_error
            traceback, original.__traceback__ = original.__traceback__, None
            try:
                future.set_exception(original)
            finally:
                original.__traceback__ = traceback
        return future


class _OwnedExtendedMarkedFactory:
    def __call__(self, error, argument):
        # Callable and argument have independent identities retained by this
        # traceback frame, not by an error attribute or fixture strong root.
        raise error


def _owned_extended_factory_context_origin(factory, error, argument, secret):
    context_marker = secret.get()
    assert context_marker is not None
    return factory(error, argument)


def _owned_extended_seed_trace(error, fixture):
    import weakref
    from contextvars import Context, ContextVar
    from pllm.runtime import planned_client as owned

    factory, argument, marker = _OwnedExtendedMarkedFactory(), _OwnedOracleMarker(), _OwnedOracleMarker()
    fixture.factory_references.extend(weakref.ref(value) for value in (factory, argument, marker))
    context, secret = Context(), ContextVar("original_factory_context", default=None)
    token = context.run(secret.set, marker)
    try:
        outcome = owned._capture_worker(
            context.run, _owned_extended_factory_context_origin, factory, error, argument, secret)
    finally:
        # The context-origin frame, not an independent Context binding, must
        # retain the marker until redaction. This helper returns before GC.
        context.run(secret.reset, token)
    assert outcome.error is error
    assert owned._ERROR_TB.__get__(error, type(error)) is not None
    return outcome


def _owned_extended_seed_originals(fixture):
    from pllm.runtime import planned_client as owned

    primary = ValueError("neutral original")
    group = ExceptionGroup("private primary history", [primary])
    outcome = _owned_extended_seed_trace(primary, fixture)
    group_outcome = _owned_extended_seed_trace(group, fixture)
    assert group_outcome.error is group
    settled = owned._settle_owned(outcome, secondary=(group,))
    assert settled.error is primary
    fixture.roots.update(primary=primary, group=group)
    originals = [primary, group]
    if fixture.mode == "foreign":
        foreign = RuntimeError("foreign original")
        foreign_group = ExceptionGroup("private foreign history", [foreign])
        foreign_outcome = _owned_extended_seed_trace(foreign, fixture)
        foreign_group_outcome = _owned_extended_seed_trace(foreign_group, fixture)
        assert foreign_group_outcome.error is foreign_group
        foreign_settled = owned._settle_owned(foreign_outcome, secondary=(foreign_group,))
        assert foreign_settled.error is foreign
        originals.extend((foreign, foreign_group))
        foreign_record = owned._owned_records(foreign)[0]
        assert foreign_record.presented is foreign and foreign_record.ledger.history
        assert owned._ERROR_TB.__get__(foreign, type(foreign)) is not None
        fixture.roots.update(foreign=foreign, foreign_group=foreign_group, foreign_record=foreign_record,
                             foreign_ledger=foreign_record.ledger,
                             foreign_children=owned._GROUP_CHILDREN.__get__(foreign_group, type(foreign_group)))
        key = "_pllm_extended_foreign_record"
        dict.__setitem__(owned._ERROR_DICT.__get__(primary, type(primary)), key, foreign_record)
        fixture.roots["foreign_key"] = key
    else:
        meaningful_leaf = LookupError("meaningful original leaf")
        meaningful = ExceptionGroup("meaningful original cause", [meaningful_leaf])
        owned._ERROR_CAUSE.__set__(primary, meaningful)
        fixture.roots.update(meaningful=meaningful, meaningful_leaf=meaningful_leaf,
                             meaningful_children=owned._GROUP_CHILDREN.__get__(meaningful, type(meaningful)))
    fixture.roots["originals"] = tuple(originals)
    fixture.roots["native_bindings"] = tuple(
        (original, tuple(dict.items(owned._ERROR_DICT.__get__(original, type(original)))))
        for original in originals)
    fixture.roots["children"] = owned._GROUP_CHILDREN.__get__(group, type(group))
    # P/G and, on the foreign routes, Q/GQ each have their own raised frames.
    assert all(owned._ERROR_TB.__get__(original, type(original)) is not None for original in originals)
    assert len(fixture.factory_references) == 3 * len(originals)
    assert all(reference() is not None for reference in fixture.factory_references)


def _owned_extended_native_history(root):
    """Independent native/known-record walk, not the implementation's closure."""
    from pllm.runtime import planned_client as owned

    pending, seen, errors = [root], [], []
    while pending:
        current = pending.pop()
        if current is None or any(current is item for item in seen):
            continue
        seen.append(current)
        kind = type(current)
        if issubclass(kind, BaseException):
            errors.append(current)
            pending.append(owned._ERROR_CAUSE.__get__(current, kind))
            pending.append(owned._ERROR_CONTEXT.__get__(current, kind))
            if issubclass(kind, BaseExceptionGroup):
                pending.extend(owned._GROUP_CHILDREN.__get__(current, kind))
            native = owned._ERROR_DICT.__get__(current, kind)
            for key, value in tuple(dict.items(native)):
                if type(value) is owned._OwnedProvenance:
                    pending.append(value)
        elif kind is owned._OwnedProvenance:
            pending.extend((current.presented, current.ledger))
        else:
            assert kind is owned._OwnedFailureLedger
            pending.append(current.primary)
            pending.extend(current.errors)
            pending.extend(current.generated)
            pending.extend(current.external)
            pending.extend(current.history)
    return errors


def _owned_extended_semantic_history(*roots):
    """Independent ownership walk: foreign native slots are not authority.

    Owner qualification applies only when reading an error's native dictionary.
    A record already in ledger history is traversed unconditionally, so hidden
    foreign imports in nested history cannot pass via top-level filtering.
    """
    from pllm.runtime import planned_client as owned

    pending, seen = list(roots), []
    while pending:
        current = pending.pop()
        if current is None or any(current is item for item in seen):
            continue
        seen.append(current)
        kind = type(current)
        if issubclass(kind, BaseException):
            pending.append(owned._ERROR_CAUSE.__get__(current, kind))
            pending.append(owned._ERROR_CONTEXT.__get__(current, kind))
            if issubclass(kind, BaseExceptionGroup):
                pending.extend(owned._GROUP_CHILDREN.__get__(current, kind))
            native = owned._ERROR_DICT.__get__(current, kind)
            for key, record in tuple(dict.items(native)):
                if type(record) is owned._OwnedProvenance and record.presented is current:
                    pending.append(record)
        elif kind is owned._OwnedProvenance:
            pending.extend((current.presented, current.ledger))
        else:
            assert kind is owned._OwnedFailureLedger
            pending.append(current.primary)
            pending.extend(current.errors)
            pending.extend(current.generated)
            pending.extend(current.external)
            pending.extend(current.history)
    return seen


def _owned_extended_assert_semantic_history(fixture, *roots):
    nodes = _owned_extended_semantic_history(*roots)
    assert any(node is fixture.roots["primary"] for node in nodes)
    assert any(node is fixture.roots["group"] for node in nodes)
    if fixture.mode == "foreign":
        assert not any(node is fixture.roots["foreign"] for node in nodes)
        assert not any(node is fixture.roots["foreign_group"] for node in nodes)


def _owned_extended_assert_sanitized(fixture, parent):
    from pllm.runtime import planned_client as owned

    primary, group = fixture.roots["primary"], fixture.roots["group"]
    errors = _owned_extended_native_history(primary)
    # In particular Q/GQ must be reached THROUGH P's foreign native record,
    # not supplied as extra roots that could mask a semantic/physical mixup.
    for original in fixture.roots["originals"]:
        assert any(error is original for error in errors)
    assert not any(error is parent for error in errors)
    # IDs keep no parent/envelope/traceback roots alive across the later GC.
    # All original errors predate these IDs and remain rooted throughout.
    assert all(id(error) not in fixture.parent_error_ids for error in errors)
    assert all(owned._ERROR_TB.__get__(error, type(error)) is None for error in errors)
    native = owned._ERROR_DICT.__get__(primary, type(primary))
    for original, bindings in fixture.roots["native_bindings"]:
        original_native = owned._ERROR_DICT.__get__(original, type(original))
        for key, record in bindings:
            assert dict.__getitem__(original_native, key) is record
        # New unused native slots are permitted: genuine traceback records may
        # migrate to their own original. Their full graphs still face the
        # parent-provenance exclusion and redaction checks above.
    children = owned._GROUP_CHILDREN.__get__(group, type(group))
    assert children is fixture.roots["children"]
    assert len(children) == 1 and children[0] is primary
    if fixture.mode == "foreign":
        foreign = fixture.roots["foreign"]
        foreign_group = fixture.roots["foreign_group"]
        foreign_record = fixture.roots["foreign_record"]
        assert any(error is foreign for error in errors)
        assert any(error is foreign_group for error in errors)
        assert dict.__getitem__(native, fixture.roots["foreign_key"]) is foreign_record
        assert foreign_record.presented is foreign
        assert foreign_record.ledger is fixture.roots["foreign_ledger"]
        foreign_children = owned._GROUP_CHILDREN.__get__(foreign_group, type(foreign_group))
        assert foreign_children is fixture.roots["foreign_children"]
        assert len(foreign_children) == 1 and foreign_children[0] is foreign
        records = owned._owned_records(primary)
        assert records and all(record.presented is primary for record in records)
        assert not any(record is foreign_record for record in records)
        _owned_ledger_assert_originals(owned._owned_recover(primary), primary, (primary, group))
    else:
        meaningful = fixture.roots["meaningful"]
        assert owned._ERROR_CAUSE.__get__(primary, type(primary)) is meaningful
        meaningful_children = owned._GROUP_CHILDREN.__get__(meaningful, type(meaningful))
        assert meaningful_children is fixture.roots["meaningful_children"]
        assert len(meaningful_children) == 1
        assert meaningful_children[0] is fixture.roots["meaningful_leaf"]
    _owned_extended_assert_semantic_history(fixture, primary, owned._owned_recover(primary))


def _owned_extended_assert_aborted(fixture):
    assert fixture.queued and fixture.invocations == 0 and fixture.signals == 0
    ticket = fixture.queued[0][0].__self__
    snapshot = ticket.snapshot()
    assert snapshot["published"] is False and snapshot["started"] is False
    assert ticket._aborted is True and ticket._payload is None


def _owned_extended_assert_envelope(outcome, fixture, parent):
    from pllm.runtime import planned_client as owned

    envelope = outcome.error
    fixture.parent_error_ids.add(id(envelope))
    primary = fixture.roots["primary"]
    assert type(envelope) is ExceptionGroup and envelope is not primary
    children = owned._GROUP_CHILDREN.__get__(envelope, type(envelope))
    assert len(children) == 1 and children[0] is primary
    for cycle in range(2):
        if cycle:
            outcome = _owned_ledger_cycle(outcome)
        assert outcome.error is envelope and outcome._ledger.primary is envelope
        recovered = owned._owned_recover(envelope)
        assert recovered is not None and recovered.primary is envelope
        for ledger in (outcome._ledger, recovered):
            assert any(error is primary for error in ledger.errors)
            assert any(error is fixture.roots["group"] for error in ledger.errors)
            assert any(error is primary for error in ledger.external)
            _owned_extended_assert_semantic_history(fixture, envelope, ledger, primary)
        # A parent record/ledger attached to any original is a failure even if
        # its top-level errors were filtered or its traceback was redacted.
        _owned_extended_assert_sanitized(fixture, parent)
    # Delivered envelope may have a traceback. Only neutral originals must not.


async def _owned_extended_boundary_inspection(fixture):
    import asyncio
    import weakref
    from pllm.runtime import planned_client as owned

    request, argument, marker = _OwnedOracleMarker(fixture.invoked), _OwnedOracleMarker(), _OwnedOracleMarker()
    parent_marker = _OwnedOracleMarker()
    references = tuple(weakref.ref(value) for value in (request, argument, marker, parent_marker))
    parent = RuntimeError("active parent exception")
    parent.private_request_marker = parent_marker
    fixture.parent_error_ids = {id(parent)}
    token = fixture.secret.set(marker)
    try:
        if fixture.mode == "observer_getter":
            fixture.task = asyncio.create_task(owned._capture_async(
                owned._owned_thread(request, argument, cancel=fixture.cancel)))
            await _owned_oracle_until(lambda: bool(fixture.observers))
            observer, context = fixture.observers[0]
            future = fixture.futures[0]
            assert not future.done() and not future.cancelled()
            before_getter = fixture.getters[fixture.parameter]
            before_invoke = fixture.invokes[fixture.parameter]
            try:
                raise parent
            except RuntimeError:
                fixture.armed = fixture.parameter
                try:
                    context.run(observer, future)
                finally:
                    fixture.armed = None
            assert fixture.getters[fixture.parameter] == before_getter + 1
            assert fixture.invokes[fixture.parameter] == before_invoke
            assert len(observer._originals) == 1 and observer._originals[0] is fixture.roots["primary"]
            assert observer._closed is False and observer._sanitize_failed is False
            _owned_extended_assert_sanitized(fixture, parent)
            outcome = await _owned_oracle_settle(fixture.task)
        else:
            # Await inline under the active exception, not a clean separately
            # scheduled Task: the complete neutral method lookup must mask R.
            try:
                raise parent
            except RuntimeError:
                outcome = await owned._capture_async(
                    owned._owned_thread(request, argument, cancel=fixture.cancel))
            if fixture.mode == "parent_getter":
                assert fixture.getters[fixture.parameter] >= 1
                assert fixture.invokes[fixture.parameter] == 0
                fixture.armed = None
            elif fixture.parameter == "future_exception_return":
                assert fixture.getters["exception"] >= 1
                assert fixture.invokes["exception"] >= 1 and fixture.returned >= 1
                assert fixture.futures[0].done() and not fixture.futures[0].cancelled()
        _owned_extended_assert_aborted(fixture)
        _owned_extended_assert_envelope(outcome, fixture, parent)
        _owned_extended_assert_sanitized(fixture, parent)
        assert fixture.futures[0].boundary_error is fixture.roots["primary"]
        if fixture.mode == "foreign":
            physical = _owned_transport_physical_history(fixture.roots["primary"])
            semantic = _owned_extended_semantic_history(outcome.error, outcome._ledger)
            for name in ("foreign", "foreign_group", "foreign_record", "foreign_ledger"):
                assert any(node is fixture.roots[name] for node in physical)
                assert not any(node is fixture.roots[name] for node in semantic)
            assert not any(node is outcome.error for node in physical)
            assert not any(node is parent for node in physical)
            assert all(owned._ERROR_TB.__get__(node, type(node)) is None
                       for node in physical if issubclass(type(node), BaseException))
            parent_physical = _owned_transport_physical_history(outcome._ledger)
            assert any(node is fixture.roots["primary"] for node in parent_physical)
            assert any(node is fixture.roots["foreign"] for node in parent_physical)
        return references
    finally:
        fixture.secret.reset(token)
        fixture.armed = None


async def _owned_extended_boundary_scenario(monkeypatch, parameter, *, mode):
    import asyncio
    from contextvars import ContextVar

    fixture = _OwnedExtendedQueuedSubmission(
        asyncio.get_running_loop(), ContextVar("extended_queued_request", default=None), mode, parameter)
    _owned_extended_seed_originals(fixture)
    monkeypatch.setattr(fixture.loop, "run_in_executor", fixture.submit)
    try:
        # All R/owner/envelope/outcome/inspection frames return before GC.
        references = await _owned_extended_boundary_inspection(fixture)
        await _assert_queued_payload_released(references + tuple(fixture.factory_references), fixture)
        assert all(reference() is None for reference in references + tuple(fixture.factory_references))
        assert fixture.futures[0].boundary_error is fixture.roots["primary"]
        _owned_extended_assert_sanitized(fixture, None)
        _owned_extended_assert_aborted(fixture)
    finally:
        fixture.armed = None
        await fixture.discard()


async def _owned_extended_foreign_record(monkeypatch, route):
    await _owned_extended_boundary_scenario(monkeypatch, route, mode="foreign")


async def _owned_extended_parent_getter(monkeypatch, method):
    await _owned_extended_boundary_scenario(monkeypatch, method, mode="parent_getter")


async def _owned_extended_observer_getter(monkeypatch, method):
    # Prepublication callback masking only; not a postpublication drain claim.
    await _owned_extended_boundary_scenario(monkeypatch, method, mode="observer_getter")


def _owned_extended_oracle_child(case, parameter, connection):
    """Spawn-picklable dispatch; PASS follows asyncio.run executor shutdown."""
    import asyncio

    scenarios = {
        "duplicate_driver": _owned_extended_duplicate_driver,
        "notification_failure": _owned_extended_notification_failure,
        "reference_clear": _owned_extended_reference_clear,
        "final_checkpoint": _owned_extended_final_checkpoint,
        "notification_cancellation": _owned_extended_notification_cancellation,
        "foreign_record": _owned_extended_foreign_record,
        "parent_getter": _owned_extended_parent_getter,
        "observer_getter": _owned_extended_observer_getter,
    }
    try:
        try:
            with pytest.MonkeyPatch.context() as patch:
                asyncio.run(scenarios[case](patch, parameter))
        except BaseException as error:
            trace = BaseException.__dict__["__traceback__"].__get__(error, type(error))
            line = 0
            while trace is not None:
                line = trace.tb_lineno
                trace = trace.tb_next
            category = "assertion" if issubclass(type(error), AssertionError) else "error"
            connection.send(("FAIL", case, category, line))
        else:
            connection.send(("PASS", case, "shutdown-complete"))
    finally:
        connection.close()


@pytest.mark.parametrize("result_kind", ["value", "error"])
def test_owned_thread_duplicate_driver_preserves_first_outcome(result_kind):
    _owned_oracle_parent_runner("duplicate_driver", result_kind, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("site", ["ready", "retired"])
def test_owned_thread_notification_failure_preserves_progress(site):
    _owned_oracle_parent_runner("notification_failure", site, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("result_kind", ["value"])
def test_owned_thread_notification_boundary_releases_value_payload(result_kind):
    _owned_oracle_parent_runner("reference_clear", result_kind, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("owner,terminal", [
    ("thread", "yield"), ("thread", "caller_ce"), ("drain", "yield"), ("drain", "caller_ce"),
])
def test_owned_final_checkpoint_retries_failed_wait(owner, terminal):
    _owned_oracle_parent_runner("final_checkpoint", (owner, terminal), target=_owned_extended_oracle_child)


@pytest.mark.parametrize("mode", ["caller_repeated", "worker_ce"])
def test_owned_thread_notification_failure_preserves_cancellation_identity(mode):
    _owned_oracle_parent_runner("notification_cancellation", mode, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("route", ["submit_raise", "future_exception_return"])
def test_owned_foreign_record_sanitized_without_semantic_import(route):
    _owned_oracle_parent_runner("foreign_record", route, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("method", ["done", "add_done_callback"])
def test_owned_parent_getter_fault_aborts(method):
    _owned_oracle_parent_runner("parent_getter", method, target=_owned_extended_oracle_child)


@pytest.mark.parametrize("method", ["cancelled", "exception"])
def test_owned_observer_getter_fault_is_neutral(method):
    _owned_oracle_parent_runner("observer_getter", method, target=_owned_extended_oracle_child)


def test_owned_history_walk_keeps_first_visit_order_and_rejects_cycles():
    from pllm.runtime import planned_client as owned

    error = RuntimeError()
    shared = owned._OwnedFailureLedger((error,), error)
    left = owned._OwnedFailureLedger((error,), error, history=(shared,))
    right = owned._OwnedFailureLedger((error,), error, history=(shared,))
    custody = owned._OwnedFailureLedger((error,), error)
    root = owned._OwnedFailureLedger((error,), error, history=(left, right), custody=(custody,))

    assert owned._owned_history_nodes((root, left)) == [root, left, shared, right]

    object.__setattr__(custody, "custody", (root,))
    with pytest.raises(owned._OwnedProvenanceUnsupported):
        owned._owned_history_nodes((root,))


def _owned_transport_physical_history(*roots):
    """Extended independent native walk; old ledger walkers stay unchanged."""
    from pllm.runtime import planned_client as owned

    private = (owned._OwnedProvenance, owned._OwnedFailureLedger,
               owned._OwnedTransportProjection)
    pending, seen = list(roots), []
    while pending:
        current = pending.pop()
        if current is None or any(current is node for node in seen):
            continue
        seen.append(current)
        kind = type(current)
        if issubclass(kind, BaseException):
            pending.extend((owned._ERROR_CAUSE.__get__(current, kind),
                            owned._ERROR_CONTEXT.__get__(current, kind)))
            if issubclass(kind, BaseExceptionGroup):
                pending.extend(owned._GROUP_CHILDREN.__get__(current, kind))
            for key, record in tuple(dict.items(owned._ERROR_DICT.__get__(current, kind))):
                if type(record) in private:
                    pending.append(record)
            trace = owned._ERROR_TB.__get__(current, kind)
            while trace is not None:
                frame = trace.tb_frame
                if frame.f_code is owned._resolve_owned.__code__:
                    record = frame.f_locals.get("provenance")
                    if type(record) is owned._OwnedProvenance:
                        pending.append(record)
                trace = trace.tb_next
            if kind is owned._OwnedFatalCapsule:
                pending.append(owned._OwnedFatalCapsule.__dict__["_original"].__get__(current, kind))
        elif kind is owned._OwnedProvenance:
            pending.extend((current.presented, current.ledger))
        elif kind is owned._OwnedFailureLedger:
            pending.extend((current.primary, current.transport))
            for edges in (current.errors, current.generated, current.external, current.history,
                          current.custody, current.consumed):
                pending.extend(edges)
        elif kind is owned._OwnedTransportProjection:
            pending.append(current.primary)
            for edges in (current.originals, current.generated, current.consumed, current.custody):
                pending.extend(edges)
        else:
            assert kind is owned._WorkerOutcome
            pending.extend((current.error, current._ledger))
    return seen


def _owned_transport_snapshot(*roots):
    from pllm.runtime import planned_client as owned

    return tuple((error, owned._ERROR_CAUSE.__get__(error, type(error)),
                  owned._ERROR_CONTEXT.__get__(error, type(error)),
                  owned._ERROR_SUPPRESS.__get__(error, type(error)),
                  owned._GROUP_CHILDREN.__get__(error, type(error))
                  if issubclass(type(error), BaseExceptionGroup) else None,
                  tuple(dict.items(owned._ERROR_DICT.__get__(error, type(error)))))
                 for error in _owned_transport_physical_history(*roots)
                 if issubclass(type(error), BaseException))


def _owned_transport_assert_snapshot(snapshot):
    from pllm.runtime import planned_client as owned

    for error, cause, context, suppress, children, bindings in snapshot:
        assert owned._ERROR_CAUSE.__get__(error, type(error)) is cause
        assert owned._ERROR_CONTEXT.__get__(error, type(error)) is context
        assert owned._ERROR_SUPPRESS.__get__(error, type(error)) is suppress
        if children is not None:
            assert owned._GROUP_CHILDREN.__get__(error, type(error)) is children
        native = owned._ERROR_DICT.__get__(error, type(error))
        assert len(native) == len(bindings)
        for key, record in bindings:
            assert dict.__getitem__(native, key) is record


def _owned_transport_take_history(*, ordinary=False):
    from pllm.runtime import planned_client as owned

    original = owned._WorkerOutcome(error=KeyboardInterrupt("private taken original"))
    capsule = owned._OwnedFatalCapsule(original)
    taken = owned._take_owned_fatal(capsule, trusted_boundary=True)
    assert taken is original
    consumed = (capsule,)  # Created only after the real, successful TAKE above.
    assert capsule._original is None and capsule._consumed is True
    leaf = ValueError("historical ordinary") if ordinary else None
    group = BaseExceptionGroup("historical taken group", [capsule, leaf] if ordinary else [capsule])
    historical = _owned_ledger_cycle(owned._WorkerOutcome(), primary=group)
    return capsule, group, leaf, historical._ledger, consumed


def _owned_transport_clean(projection):
    from pllm.runtime import planned_client as owned

    physical = _owned_transport_physical_history(projection)
    result = owned._sanitize_owned_transport(projection)
    assert type(result) is owned._NeutralBoundaryResult
    assert result.role == "value" and result.value is None
    assert all(owned._ERROR_TB.__get__(node, type(node)) is None
               for node in physical if issubclass(type(node), BaseException))
    return physical


@pytest.mark.parametrize("ordinary", [False, True], ids=["capsule-only", "capsule-and-ordinary"])
def test_transport_consumed_history_does_not_promote_fatal(ordinary):
    from pllm.runtime import planned_client as owned

    capsule, group, leaf, ledger, consumed = _owned_transport_take_history(ordinary=ordinary)
    current = ValueError("current genuine ordinary")
    children = owned._GROUP_CHILDREN.__get__(group, type(group))
    snapshot = _owned_transport_snapshot(current, ledger)
    normalized, projection = owned._project_owned_transport(
        owned._WorkerOutcome(error=current), histories=(ledger,), consumed=consumed)
    assert normalized.error is current and normalized._ledger.primary is current
    assert projection.primary is current
    assert len(projection.consumed) == 1 and projection.consumed[0] is capsule
    assert not any(error is capsule for error in projection.originals)
    assert any(error is group for error in projection.originals)
    assert owned._owned_transport_disposition(normalized).kind == "ordinary"
    physical = _owned_transport_clean(projection)
    assert any(node is ledger for node in physical)
    assert any(node is group for node in physical)
    assert any(node is capsule for node in physical)
    assert owned._GROUP_CHILDREN.__get__(group, type(group)) is children
    assert children[0] is capsule
    if ordinary:
        assert len(children) == 2 and children[1] is leaf
    else:
        assert len(children) == 1
    built = owned._owned_parent_transport_envelope(projection)
    assert built.error is not current and built._ledger.transport is projection
    assert owned._owned_transport_disposition(built).kind == "ordinary"
    _owned_transport_assert_snapshot(snapshot)


@pytest.mark.parametrize("value_kind", ["object", "none", "baseexception-value"])
def test_transport_physical_only_success_preserves_value(value_kind):
    from pllm.runtime import planned_client as owned

    value = {"object": object(), "none": None,
             "baseexception-value": KeyboardInterrupt("successful value, not failure")}[value_kind]
    capsule, group, leaf, ledger, consumed = _owned_transport_take_history()
    snapshot = _owned_transport_snapshot(ledger)
    normalized, projection = owned._project_owned_transport(
        owned._WorkerOutcome(value=value), histories=(ledger,), consumed=consumed)
    assert normalized.value is value and normalized.error is None and normalized._ledger is None
    assert projection.primary is None
    assert len(projection.originals) == 1 and projection.originals[0] is group
    assert any(root is ledger for root in projection.custody)
    assert len(projection.consumed) == 1 and projection.consumed[0] is capsule
    physical = _owned_transport_clean(projection)
    assert any(node is group for node in physical) and any(node is capsule for node in physical)
    assert not any(node is value for node in physical)
    built = owned._owned_parent_transport_envelope(projection, value=normalized.value)
    assert built.value is value and built.error is None and built._ledger is None
    assert owned._owned_transport_disposition(normalized).kind == "ordinary"
    assert owned._owned_transport_disposition(built).kind == "ordinary"
    _owned_transport_assert_snapshot(snapshot)


@pytest.mark.parametrize("fatal_kind", ["interrupt", "exit"])
@pytest.mark.parametrize("cancellation", ["absent", "selected", "secondary"])
def test_transport_selected_cancellation_and_genuine_fatal(fatal_kind, cancellation):
    from asyncio import CancelledError
    from pllm.runtime import planned_client as owned

    fatal = KeyboardInterrupt("genuine interrupt") if fatal_kind == "interrupt" else SystemExit(37)
    ordinary, c1 = ValueError("ordinary child"), CancelledError("C1")
    meaningful = LookupError("meaningful fatal cause")
    context = OSError("meaningful ordinary context")
    owned._ERROR_CAUSE.__set__(fatal, meaningful)
    owned._ERROR_CONTEXT.__set__(ordinary, context)
    group = BaseExceptionGroup("genuine original group", [ordinary, fatal])
    if cancellation == "selected":
        outcome = _owned_ledger_cycle(owned._WorkerOutcome(), primary=c1, secondary=(group,))
    else:
        outcome = _owned_ledger_cycle(owned._WorkerOutcome(), primary=group,
                                      secondary=(c1,) if cancellation == "secondary" else ())
    snapshot = _owned_transport_snapshot(outcome)
    children = owned._GROUP_CHILDREN.__get__(group, type(group))
    normalized, projection = owned._project_owned_transport(outcome, histories=(), consumed=())
    selected = c1 if cancellation == "selected" else group
    assert normalized._ledger.primary is selected and projection.primary is selected
    assert any(error is group for error in projection.originals)
    physical = _owned_transport_clean(projection)
    assert any(node is fatal for node in physical) and any(node is meaningful for node in physical)
    built = owned._owned_parent_transport_envelope(projection)
    assert built.error is not outcome.error and built.error is not group
    assert built._ledger.transport is projection
    expected = "cancel" if cancellation == "selected" else fatal_kind
    for carrier in (normalized, built):
        disposition = owned._owned_transport_disposition(carrier)
        assert disposition.kind == expected
        assert disposition.exit_code == (37 if expected == "exit" else None)
        nodes = _owned_transport_physical_history(carrier)
        assert any(node is group for node in nodes)
        assert any(node is fatal for node in nodes)
        assert any(node is meaningful for node in nodes)
    assert owned._GROUP_CHILDREN.__get__(group, type(group)) is children
    assert len(children) == 2 and children[0] is ordinary and children[1] is fatal
    assert owned._ERROR_CAUSE.__get__(fatal, type(fatal)) is meaningful
    assert owned._ERROR_CONTEXT.__get__(ordinary, type(ordinary)) is context
    _owned_transport_assert_snapshot(snapshot)
    # Fatal objects remain data: never resolve or raise either transport carrier.


@pytest.mark.parametrize("history_kind", ["ledger", "provenance"])
def test_transport_captured_history_authority_survives_tag_change(history_kind):
    from pllm.runtime import planned_client as owned

    primary = ValueError("captured primary")
    old_group = ExceptionGroup("old captured group", [LookupError("old child")])
    _owned_ledger_cycle(owned._WorkerOutcome(error=old_group))
    captured = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(old_group,))
    ledger = captured._ledger
    old_record = owned._owned_records(primary)[0]
    native = owned._ERROR_DICT.__get__(primary, type(primary))
    key = next(key for key, record in tuple(dict.items(native)) if record is old_record)
    # Replace with another authentic helper-created binding, not a forged flag.
    for old_key, record in tuple(dict.items(native)):
        if type(record) is owned._OwnedProvenance and record.presented is primary:
            dict.__delitem__(native, old_key)
    owned._ERROR_TB.__set__(primary, None)
    owned._ERROR_CAUSE.__set__(primary, None)
    current_group = ExceptionGroup("current captured group", [RuntimeError("current child")])
    _owned_ledger_cycle(owned._WorkerOutcome(error=current_group))
    current = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(current_group,))
    current_record = owned._owned_records(primary)[0]
    assert current_record is not old_record
    assert dict.__getitem__(native, key) is current_record
    assert owned._owned_genuine_record(current_record, primary)
    assert current._ledger is not ledger
    history = ledger if history_kind == "ledger" else old_record
    value = object()
    assert owned._ERROR_TB.__get__(old_group, type(old_group)) is not None
    assert owned._ERROR_TB.__get__(current_group, type(current_group)) is not None
    snapshot = _owned_transport_snapshot(history)
    normalized, projection = owned._project_owned_transport(
        owned._WorkerOutcome(value=value), histories=(history,), consumed=())
    if history_kind == "ledger":
        assert normalized.error is primary and normalized._ledger.primary is primary
        assert projection.primary is primary
        assert any(error is old_group for error in projection.originals)
        assert not any(error is current_group for error in projection.originals)
    else:
        assert normalized.value is value and normalized.error is None and normalized._ledger is None
        assert projection.primary is None and projection.originals == ()
    physical = _owned_transport_clean(projection)
    for root in (old_group, current_group, old_record, current_record):
        assert any(node is root for node in physical)
    built = owned._owned_parent_transport_envelope(projection, value=normalized.value)
    if history_kind == "ledger":
        assert built.error is not primary and built._ledger.transport is projection
    else:
        assert built.error is None and built.value is value and built._ledger is None
    assert dict.__getitem__(native, key) is current_record
    _owned_transport_assert_snapshot(snapshot)


@pytest.mark.parametrize("fatal_group", [False, True], ids=["ordinary", "fatal-group"])
def test_transport_envelope_one_way_and_records_inert(fatal_group):
    import pickle
    from pllm.runtime import planned_client as owned

    secret = "transport-private-content-must-not-render"
    primary = ValueError(secret)
    hidden = _OwnedLedgerCountingReducerError(secret)
    child = KeyboardInterrupt(secret) if fatal_group else LookupError(secret)
    group = BaseExceptionGroup(secret, [primary, child])
    outcome = _owned_ledger_cycle(owned._WorkerOutcome(), primary=group if fatal_group else primary,
                                  secondary=(hidden,) if fatal_group else (group, hidden))
    snapshot = _owned_transport_snapshot(outcome)
    normalized, projection = owned._project_owned_transport(outcome, histories=(), consumed=())
    physical = _owned_transport_physical_history(projection)
    assert any(owned._ERROR_TB.__get__(node, type(node)) is not None
               for node in physical if issubclass(type(node), BaseException))
    _owned_transport_clean(projection)
    built = owned._owned_parent_transport_envelope(projection)
    envelope = built.error
    assert issubclass(type(envelope), BaseExceptionGroup)
    assert not any(node is envelope for node in physical)
    assert not any(node is envelope for node in _owned_transport_physical_history(outcome))
    assert not any(node is envelope for node in _owned_transport_physical_history(projection))
    records = owned._owned_records(envelope)
    assert len(records) == 1 and records[0].presented is envelope
    assert records[0].ledger is built._ledger and built._ledger.primary is envelope
    assert built._ledger.transport is projection
    assert any(root is projection for root in built._ledger.custody)
    assert any(node is group for node in _owned_transport_physical_history(built))
    _owned_transport_assert_snapshot(snapshot)
    targets = [(projection, ("primary", "originals", "generated", "consumed", "custody")),
               (built._ledger, ("primary", "errors", "generated", "generation", "history",
                                "external", "custody", "consumed", "transport")),
               (records[0], ("presented", "ledger")),
               (owned._owned_transport_disposition(normalized), ("kind", "exit_code"))]
    before = len(_owned_ledger_pickle_reductions)
    for target, fields in targets:
        assert secret not in repr(target) and "REDACTED" in repr(target)
        for field in fields:
            descriptor = type(target).__dict__[field]
            previous = descriptor.__get__(target, type(target))
            with pytest.raises(TypeError):
                setattr(target, field, object())
            assert descriptor.__get__(target, type(target)) is previous
            with pytest.raises(TypeError):
                delattr(target, field)
            assert descriptor.__get__(target, type(target)) is previous
        with pytest.raises(TypeError):
            setattr(target, "fresh_owned_transport_attribute", object())
        reduced = target.__reduce__()
        assert reduced[0] is owned._owned_inert_provenance_marker and reduced[1] == ()
        # Pickle private REDUCERS only, never a raw fatal exception/group.
        restored = pickle.loads(pickle.dumps(target))
        assert type(restored) is owned._OwnedInertProvenanceMarker
        assert not owned._owned_genuine_record(restored, primary)
        inert_owner = ValueError("inert native owner")
        dict.__setitem__(owned._ERROR_DICT.__get__(inert_owner, type(inert_owner)),
                         owned._OWNED_PROVENANCE_KEY + "_0", restored)
        assert owned._owned_records(inert_owner) == []
        assert owned._owned_recover(inert_owner) is None
        with pytest.raises(owned._OwnedProvenanceUnsupported):
            owned._project_owned_transport(owned._WorkerOutcome(), histories=(restored,), consumed=())
        with pytest.raises(owned._OwnedProvenanceUnsupported):
            owned._project_owned_transport(owned._WorkerOutcome(), histories=(), consumed=(restored,))
        failed = owned._sanitize_owned_transport(restored)
        assert type(failed) is owned._NeutralBoundaryResult
        assert failed.role == "sanitizeFailed" and failed.value is None
        fallback = owned._owned_parent_transport_envelope(restored, value=primary)
        assert fallback.value is None and fallback._ledger is None
        assert type(fallback.error) is RuntimeError
        assert BaseException.__dict__["args"].__get__(fallback.error, RuntimeError) == (
            "owned transport construction failed",)
        assert owned._ERROR_TB.__get__(fallback.error, RuntimeError) is None
        assert owned._ERROR_CAUSE.__get__(fallback.error, RuntimeError) is None
        assert owned._ERROR_CONTEXT.__get__(fallback.error, RuntimeError) is None
        assert not any(node is primary for node in _owned_transport_physical_history(fallback))
    assert len(_owned_ledger_pickle_reductions) == before
    _owned_transport_assert_snapshot(snapshot)
    # Real dirty graph, unsupported native storage: fixed failure exports no root.
    dirty = ValueError("dirty sanitize failure")
    dirty_outcome = _owned_ledger_cycle(owned._WorkerOutcome(), primary=dirty)
    _, dirty_projection = owned._project_owned_transport(dirty_outcome, histories=(), consumed=())
    dict.__setitem__(owned._ERROR_DICT.__get__(dirty, type(dirty)), 1, object())
    assert owned._ERROR_TB.__get__(dirty, type(dirty)) is not None
    failed = owned._sanitize_owned_transport(dirty_projection)
    assert failed.role == "sanitizeFailed" and failed.value is None
    fallback = owned._owned_parent_transport_envelope(dirty_projection, value=dirty)
    assert fallback.value is None and fallback._ledger is None
    assert type(fallback.error) is RuntimeError
    assert BaseException.__dict__["args"].__get__(fallback.error, RuntimeError) == (
        "owned transport construction failed",)
    for descriptor in (owned._ERROR_TB, owned._ERROR_CAUSE, owned._ERROR_CONTEXT):
        assert descriptor.__get__(fallback.error, RuntimeError) is None
    assert not any(node is dirty for node in _owned_transport_physical_history(fallback))


async def _dashboard_transport_completed_owner(monkeypatch, payload):
    """Real neutral driver plus distinct real returned Task; no ASGI/startup."""
    import asyncio
    from types import CoroutineType
    from pllm.runtime import dashboard
    from pllm.runtime import planned_client as owned

    loop = asyncio.get_running_loop()
    previous_factory = loop.get_task_factory()
    observations = {"factory_hits": 0, "callback_calls": 0, "tasks": [],
                    "ingestions": [], "takes": []}
    inspect_result = dashboard._neutral_dashboard_task_result
    take_fatal = owned._take_owned_fatal

    def inspected(task, cache):
        observations["ingestions"].append((task, cache))
        return inspect_result(task, cache)

    def taken(capsule, trusted_boundary):
        result = take_fatal(capsule, trusted_boundary=trusted_boundary)
        observations["takes"].append((capsule, result))
        return result

    async def callback():
        observations["callback_calls"] += 1
        return None  # Payload belongs to the distinct returned Task, not body.

    async def returned_payload():
        return payload

    owner = dashboard._AsyncTaskOwner(callback, args=(), kwargs=None)

    def factory(factory_loop, coroutine, **kwargs):
        # Direct Task construction cannot recurse through this loop's factory.
        actual = asyncio.Task(coroutine, loop=factory_loop, **kwargs)
        observations["tasks"].append(actual)
        if (type(coroutine) is CoroutineType
                and coroutine.cr_code is dashboard._neutral_task_entry.__code__
                and coroutine.cr_frame.f_locals["control"] is owner.control):
            assert observations["factory_hits"] == 0
            observations["factory_hits"] += 1
            second = asyncio.Task(returned_payload(), loop=factory_loop, **kwargs)
            observations["tasks"].append(second)
            observations["actual"], observations["returned"] = actual, second
            return second
        return actual

    def ready():
        with owner.control.lock:
            return owner.control.entered and owner.control.creation_finished

    monkeypatch.setattr(dashboard, "_neutral_dashboard_task_result", inspected)
    monkeypatch.setattr(owned, "_take_owned_fatal", taken)
    loop.set_task_factory(factory)
    try:
        owner.submit()
        await _owned_oracle_until(ready)
        assert await owner.publish_after_checkpoint(waiting=None)
        await _owned_oracle_until(owner.poll_retirement)
        assert observations["factory_hits"] == 1 and observations["callback_calls"] == 1
        assert observations["actual"] is not observations["returned"]
        assert owner.control.task is observations["actual"]
        assert owner.returned_task is observations["returned"]
        assert observations["actual"].done() and observations["returned"].done()
        assert owner.task_retired and not owner.consumed
        return owner, observations
    finally:
        loop.set_task_factory(previous_factory)
        owner.abort_unpublished()
        # Drain both real Tasks even after an assertion; parent runner bounds
        # containment if real retirement cannot complete. No forged completion.
        await asyncio.gather(*observations["tasks"], return_exceptions=True)


def _dashboard_transport_assert_ingestions(owner, observations):
    caches = owner.task_transport_caches
    assert len(caches) == 2 and caches[0] is not caches[1]
    assert len(observations["ingestions"]) == 2
    for task in (observations["actual"], observations["returned"]):
        matching = [cache for cache in caches if cache.task is task]
        assert len(matching) == 1
        calls = [(seen, cache) for seen, cache in observations["ingestions"] if seen is task]
        assert len(calls) == 1 and calls[0][1] is matching[0]
    assert all(cache.task is observations["actual"] or cache.task is observations["returned"]
               for cache in caches)


async def _dashboard_returned_task_transport_scenario(monkeypatch, parameter):
    from pllm.runtime import planned_client as owned

    if parameter == "nested-ordinary":
        original = ValueError("returned nested ordinary")
        extracted = owned._WorkerOutcome(error=original)
        payload = owned._WorkerOutcome(value=extracted)
    elif parameter == "fatal-capsule":
        original = KeyboardInterrupt("returned genuine fatal")
        extracted = owned._WorkerOutcome(error=original)
        payload = owned._OwnedFatalCapsule(extracted)
    else:
        assert parameter == "baseexception-value"
        original = SystemExit(29)
        extracted, payload = None, original
    owner, observations = await _dashboard_transport_completed_owner(monkeypatch, payload)
    _dashboard_transport_assert_ingestions(owner, observations)
    sidecars = (owner.control.body_transport_cache, owner.control.transport_cache,
                *owner.task_transport_caches)
    assert len(sidecars) == 4
    assert owner.control.body_transport_cache.sanitized
    assert owner.control.body_transport_cache.outcome.error is None
    returned_cache = next(cache for cache in owner.task_transport_caches
                          if cache.task is observations["returned"])
    assert returned_cache.raw.value is payload and returned_cache.sanitized
    assert returned_cache.current.error is original
    if extracted is not None:
        assert returned_cache.current is extracted
    assert any(node is original for node in _owned_transport_physical_history(returned_cache.projection))
    if parameter == "fatal-capsule":
        assert len(observations["takes"]) == 1
        assert observations["takes"][0][0] is payload and observations["takes"][0][1] is extracted
        assert len(returned_cache.consumed) == 1 and returned_cache.consumed[0] is payload
    else:
        assert observations["takes"] == [] and returned_cache.consumed == []
    final = owner.take_once()
    assert final is owner.cached_final and final.error is not None
    expected = {"nested-ordinary": "ordinary", "fatal-capsule": "interrupt",
                "baseexception-value": "exit"}[parameter]
    disposition = owned._owned_transport_disposition(final)
    assert disposition.kind == expected
    assert disposition.exit_code == (29 if parameter == "baseexception-value" else None)
    for _ in range(3):
        assert owner.poll_retirement()
        assert await owner.wait(deadline=None) is final
        assert owner.take_once() is None
        current = (owner.control.body_transport_cache, owner.control.transport_cache,
                   *owner.task_transport_caches)
        assert len(current) == len(sidecars)
        assert all(left is right for left, right in zip(current, sidecars))
        _dashboard_transport_assert_ingestions(owner, observations)
    assert len(observations["takes"]) == (1 if parameter == "fatal-capsule" else 0)


async def _dashboard_take_append_failure_scenario(monkeypatch, parameter):
    from pllm.runtime import dashboard
    from pllm.runtime import planned_client as owned

    assert parameter == "consumed-append"
    original = KeyboardInterrupt("private extracted carrier")
    extracted = owned._WorkerOutcome(error=original)
    capsule = owned._OwnedFatalCapsule(extracted)
    incoming = owned._WorkerOutcome(error=capsule)
    cache = dashboard._DashboardTransportCache()
    take_fatal, successful = owned._take_owned_fatal, []

    def taken(value, trusted_boundary):
        result = take_fatal(value, trusted_boundary=trusted_boundary)
        successful.append((value, result))
        return result

    class RaisingAppendList(list):
        attempts = 0

        def append(self, value):
            self.attempts += 1
            assert value is capsule
            raise RuntimeError("deterministic consumed append failure")

    cache.consumed = RaisingAppendList()
    monkeypatch.setattr(owned, "_take_owned_fatal", taken)
    fallback = dashboard._lifecycle_carrier(incoming, cache=cache)
    assert cache.started and not cache.sanitized
    assert cache.current is extracted and cache.raw is incoming
    assert any(node is capsule for node in cache.seen)
    assert len(successful) == 1 and successful[0][0] is capsule and successful[0][1] is extracted
    assert capsule._consumed is True and capsule._original is None
    assert cache.consumed.attempts == 1 and len(cache.consumed) == 0
    assert fallback is cache.outcome and fallback.value is None
    assert type(fallback.error) is RuntimeError
    assert BaseException.__dict__["args"].__get__(fallback.error, RuntimeError) == (
        "owned transport construction failed",)
    for _ in range(3):
        assert dashboard._lifecycle_carrier(incoming, cache=cache) is fallback
        exported = dashboard._export_dashboard_outcome(incoming, cache=cache)
        assert type(exported) is owned._NeutralBoundaryResult
        assert exported.role == "sanitizeFailed" and exported.value is None
        assert cache.current is extracted and cache.raw is incoming
        assert not cache.sanitized and cache.consumed.attempts == 1
        assert len(successful) == 1
    # This deterministic append fault is not an arbitrary interruption claim.


async def _dashboard_runtime_transport_custody_scenario(monkeypatch, parameter):
    from pllm.runtime import dashboard
    from pllm.runtime import planned_client as owned

    config = dashboard.DashboardConfig(host="127.0.0.1", port=0, model_path=None,
        model_id="transport-fixture", default_max_output_tokens=1)
    runtime = dashboard.DashboardRuntime(config, dashboard.OTelStore())
    assert config.experiment is None and config.startup_inventory_rows is None
    assert config.history_path is None and runtime.history is None
    assert runtime._topology is None and runtime._client is None and runtime._worker is None
    owner, observations = await _dashboard_transport_completed_owner(
        monkeypatch, owned._WorkerOutcome(value="ordinary returned success"))
    _dashboard_transport_assert_ingestions(owner, observations)
    with runtime._lock:
        assert not runtime._loop_jobs
        runtime._loop_jobs.append(owner)  # Real private registration protocol.
    sidecars = (owner.control.body_transport_cache, owner.control.transport_cache,
                *owner.task_transport_caches)
    assert len(sidecars) == 4 and runtime._transport_custody == []

    def assert_adopted():
        for cache in sidecars:
            assert sum(cache is item for item in runtime._transport_custody) == 1
            assert cache.custody_root is runtime._transport_custody

    released, release = [], runtime._release_empty_transport_poll

    def observe_release(cache, outcome):
        assert any(cache is item for item in runtime._transport_custody)
        # Observe the REAL pump's caller before delegating its prune decision.
        if outcome.error is not None:
            assert any(outcome is item for item in runtime._lifecycle_outcomes)
        assert_adopted()
        empty = (cache.sanitized and not cache.histories and not cache.consumed
                 and cache.projection is not None and cache.projection.primary is None
                 and not cache.projection.originals and not cache.projection.generated
                 and not cache.projection.consumed and not cache.projection.custody
                 and cache.normalized is not None and cache.normalized.error is None
                 and cache.outcome is outcome and outcome.error is None)
        released.append((cache, outcome, empty))
        release(cache, outcome)
        if empty:
            assert not any(cache is item for item in runtime._transport_custody)
            assert cache.custody_root is None
        else:
            assert any(cache is item for item in runtime._transport_custody)

    monkeypatch.setattr(runtime, "_release_empty_transport_poll", observe_release)
    if parameter == "partial-adoption":
        class FailSecondAppend(list):
            attempts = 0
            failed = False

            def append(self, cache):
                self.attempts += 1
                if self.attempts == 2:
                    self.failed = True
                    raise RuntimeError("second custody append failed once")
                return list.append(self, cache)

        runtime._transport_custody = FailSecondAppend(runtime._transport_custody)
        with pytest.raises(RuntimeError, match="second custody append failed once"):
            runtime._retain_async_transport(owner)
        assert runtime._transport_custody.failed
        assert len(runtime._transport_custody) == 1
        assert runtime._transport_custody[0] is sidecars[0]
        assert any(owner is item for item in runtime._loop_jobs)
        assert not owner.consumed
        retained_by_owner = (owner.control.body_transport_cache, owner.control.transport_cache,
                             *owner.task_transport_caches)
        assert all(left is right for left, right in zip(retained_by_owner, sidecars))
        for cache in sidecars[1:]:
            assert not any(cache is item for item in runtime._transport_custody)
            assert any(cache is item for item in retained_by_owner)
        runtime._retain_async_transport(owner)
        assert_adopted()
        assert len(runtime._transport_custody) == len(sidecars)
        runtime._retain_async_transport(owner)
        assert len(runtime._transport_custody) == len(sidecars)
        assert_adopted()
    elif parameter == "owner-remove":
        class FailFirstRemove(list):
            attempts = 0

            def remove(self, value):
                self.attempts += 1
                assert value is owner and any(owner is item for item in self)
                assert_adopted()  # Custody transfer precedes even first removal.
                assert owner.consumed and owner.cached_final is not None
                assert sum(owner.cached_final is item for item in runtime._lifecycle_outcomes) == 1
                if self.attempts == 1:
                    raise RuntimeError("owner removal failed once")
                return list.remove(self, value)

        with runtime._lock:
            runtime._loop_jobs = FailFirstRemove(runtime._loop_jobs)
    else:
        assert parameter == "empty-prune"
    retired = await runtime._retire_lifecycle(take=True)
    assert owner.consumed and owner.cached_final is not None
    assert not any(owner is item for item in runtime._loop_jobs)
    assert_adopted()
    _dashboard_transport_assert_ingestions(owner, observations)
    assert observations["takes"] == []
    assert any(empty for cache, outcome, empty in released)
    if parameter == "owner-remove":
        assert runtime._loop_jobs.attempts == 2
        assert retired.error is not None
        assert sum(outcome.error is not None for cache, outcome, empty in released) == 1
        failure_cache = next(cache for cache, outcome, empty in released if outcome.error is not None)
        assert any(failure_cache is item for item in runtime._transport_custody)
    else:
        assert retired.error is None
        assert len(runtime._transport_custody) == len(sidecars)
    assert owner.poll_retirement()
    assert await owner.wait(deadline=None) is owner.cached_final
    assert owner.take_once() is None
    runtime._retain_async_transport(owner)
    assert_adopted()
    _dashboard_transport_assert_ingestions(owner, observations)

    if parameter == "empty-prune":
        # Separate, authentically ingested nonempty caches must NEVER prune.
        consumed_capsule = owned._OwnedFatalCapsule(owned._WorkerOutcome())
        consumed_cache = runtime._new_transport_cache()
        consumed_outcome = dashboard._lifecycle_carrier(
            owned._WorkerOutcome(value=consumed_capsule), cache=consumed_cache)
        assert consumed_cache.sanitized and consumed_outcome.error is None
        assert consumed_cache.histories == []
        assert len(consumed_cache.consumed) == 1 and consumed_cache.consumed[0] is consumed_capsule
        assert consumed_cache.projection.primary is None
        assert consumed_cache.projection.originals == ()
        failure_cache = runtime._new_transport_cache()
        failure_outcome = dashboard._lifecycle_carrier(
            owned._WorkerOutcome(error=ValueError("retained failure")), cache=failure_cache)
        assert failure_cache.sanitized and failure_outcome.error is not None
        historical_capsule = owned._OwnedFatalCapsule(owned._WorkerOutcome())
        historical_group = BaseExceptionGroup("retained physical history", [historical_capsule])
        historical = _owned_ledger_cycle(owned._WorkerOutcome(), primary=historical_capsule,
                                        secondary=(historical_group,))
        assert historical._ledger is not None
        history_cache = runtime._new_transport_cache()
        history_outcome = dashboard._lifecycle_carrier(
            owned._WorkerOutcome(error=historical_capsule), cache=history_cache)
        assert history_cache.sanitized and history_outcome.error is None
        assert history_cache.histories
        assert any(error is historical_group for error in history_cache.projection.originals)
        assert any(node is historical_group
                   for node in _owned_transport_physical_history(history_cache.projection))
        assert len(observations["takes"]) == 2
        assert observations["takes"][0][0] is consumed_capsule
        assert observations["takes"][1][0] is historical_capsule
        assert consumed_capsule._original is None and historical_capsule._original is None
        for cache, outcome in ((consumed_cache, consumed_outcome), (failure_cache, failure_outcome),
                               (history_cache, history_outcome)):
            release(cache, outcome)
            assert sum(cache is item for item in runtime._transport_custody) == 1
            assert cache.custody_root is runtime._transport_custody
        assert_adopted()


def _dashboard_transport_oracle_child(case, parameter, connection):
    """New bounded-child dispatch only; no old oracle cases changed."""
    import asyncio

    scenarios = {
        "dashboard-returned-task": _dashboard_returned_task_transport_scenario,
        "dashboard-take-append": _dashboard_take_append_failure_scenario,
        "dashboard-runtime-custody": _dashboard_runtime_transport_custody_scenario,
    }
    try:
        try:
            with pytest.MonkeyPatch.context() as patch:
                asyncio.run(scenarios[case](patch, parameter))
        except BaseException as error:
            trace = BaseException.__dict__["__traceback__"].__get__(error, type(error))
            line = 0
            while trace is not None:
                line = trace.tb_lineno
                trace = trace.tb_next
            category = "assertion" if issubclass(type(error), AssertionError) else "error"
            connection.send(("FAIL", case, category, line))
        else:
            connection.send(("PASS", case, "shutdown-complete"))
    finally:
        connection.close()


@pytest.mark.parametrize("payload", ["nested-ordinary", "fatal-capsule", "baseexception-value"])
def test_dashboard_returned_task_transport_ingested_once(payload):
    _owned_oracle_parent_runner("dashboard-returned-task", payload, target=_dashboard_transport_oracle_child)


@pytest.mark.parametrize("fault", ["consumed-append"])
def test_dashboard_take_append_failure_keeps_extracted_carrier(fault):
    _owned_oracle_parent_runner("dashboard-take-append", fault, target=_dashboard_transport_oracle_child)


@pytest.mark.parametrize("route", ["partial-adoption", "owner-remove", "empty-prune"])
def test_dashboard_runtime_transport_custody_retry_and_prune(route):
    _owned_oracle_parent_runner("dashboard-runtime-custody", route, target=_dashboard_transport_oracle_child)


@pytest.mark.parametrize("kind", ["captured-failure", "owner-valued-failure", "baseexception-value"])
def test_owned_outcome_view_snapshot_detached_restore_identity(kind):
    from pllm.runtime import planned_client as owned

    if kind == "baseexception-value":
        payload = KeyboardInterrupt("successful BaseException value, never resolved")
        owner = owned._capture_worker(lambda: payload)
        assert owner.value is payload and owner.error is None and owner._ledger is None
    else:
        primary, secondary = ValueError("captured primary"), RuntimeError("captured secondary")
        group = ExceptionGroup("captured original group", [LookupError("captured child")])
        owner = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(secondary, group))
        assert owner.error is primary and type(owner._ledger) is owned._OwnedFailureLedger
        _owned_ledger_assert_originals(owner._ledger, primary, (primary, secondary, group))
        assert owner._ledger.history and owner._ledger.generated
        if kind == "owner-valued-failure":
            # A real captured failure, followed by the owner's value assignment;
            # not a synthetic positive value+error constructor bypass.
            owner.value = ["owner-boundary value"]
        else:
            assert owner.value is None
    saved = (owner.value, owner.error, owner._ledger)
    native_before = _owned_transport_snapshot(owner)
    view = owned._owned_outcome_snapshot(owner)
    assert type(view) is owned._OwnedOutcomeView
    assert all(left is right for left, right in zip((view.value, view.error, view._ledger), saved))
    first, second = owned._owned_outcome_restore(view), owned._owned_outcome_restore(view)
    assert type(first) is owned._WorkerOutcome and type(second) is owned._WorkerOutcome
    assert first is not owner and second is not owner and first is not second
    for restored in (first, second):
        assert all(left is right for left, right in zip(
            (restored.value, restored.error, restored._ledger), saved))
    _owned_transport_assert_snapshot(native_before)
    replacement = _owned_ledger_cycle(owned._WorkerOutcome(), primary=OSError("later owner failure"))
    owner.value, owner.error, owner._ledger = object(), replacement.error, replacement._ledger
    later = owned._owned_outcome_snapshot(owner)
    assert later is not view
    assert later.value is owner.value and later.error is owner.error and later._ledger is owner._ledger
    assert all(left is not right for left, right in zip(
        (later.value, later.error, later._ledger), saved))
    first.value, first.error, first._ledger = object(), None, None
    assert all(left is right for left, right in zip((view.value, view.error, view._ledger), saved))
    assert all(left is right for left, right in zip((second.value, second.error, second._ledger), saved))
    third = owned._owned_outcome_restore(view)
    assert third is not owner and third is not first and third is not second
    assert all(left is right for left, right in zip((third.value, third.error, third._ledger), saved))
    # Reference immutability is not a deep freeze of either payload or errors.
    error_payload = saved[0] if kind == "baseexception-value" else saved[1]
    BaseException.__dict__["args"].__set__(error_payload, ("payload still mutable",))
    observed_error = view.value if kind == "baseexception-value" else view.error
    assert observed_error is error_payload
    assert BaseException.__dict__["args"].__get__(observed_error, type(observed_error)) == (
        "payload still mutable",)
    if kind == "owner-valued-failure":
        saved[0].append("later payload mutation")
        assert view.value is saved[0] and len(view.value) == 2
    # No fatal VALUE is raised; this checks the shared Core API, not an adapter.


def test_owned_outcome_view_structure_types_and_captured_ledger_authority():
    from pllm.runtime import planned_client as owned

    hooks = {"repr": 0, "reduce": 0}

    class PayloadTrap:
        def __repr__(self):
            hooks["repr"] += 1
            raise AssertionError("rejection rendered payload")

        def __reduce__(self):
            hooks["reduce"] += 1
            raise AssertionError("rejection serialized payload")

    trap = PayloadTrap()
    primary = ValueError("saved native owner")
    old_group = ExceptionGroup("saved ledger group", [LookupError("saved child")])
    owner = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(old_group,))
    view = owned._owned_outcome_snapshot(owner)
    saved = (owner.value, owner.error, owner._ledger)
    for field in ("value", "error", "_ledger", "_value", "_error", "_captured_ledger", "fresh"):
        with pytest.raises(TypeError) as caught:
            setattr(view, field, object())
        assert caught.value.args == ("owned outcome view is immutable",)
        with pytest.raises(TypeError) as caught:
            delattr(view, field)
        assert caught.value.args == ("owned outcome view is immutable",)
        assert all(left is right for left, right in zip((view.value, view.error, view._ledger), saved))
    with pytest.raises(TypeError) as caught:
        view.__init__(*saved)
    assert caught.value.args == ("owned outcome view is immutable",)
    with pytest.raises(TypeError) as caught:
        view.__init__(trap, trap, trap)
    assert caught.value.args == ("owned outcome view is immutable",)
    with pytest.raises(TypeError) as caught:
        view.value = trap
    assert caught.value.args == ("owned outcome view is immutable",)
    assert hooks == {"repr": 0, "reduce": 0}
    assert all(left is right for left, right in zip((view.value, view.error, view._ledger), saved))

    class CarrierSubclass(owned._WorkerOutcome):
        pass

    class ViewSubclass(owned._OwnedOutcomeView):
        pass

    for unsupported in (None, object(), {}, view, CarrierSubclass(), trap):
        with pytest.raises(TypeError) as caught:
            owned._owned_outcome_snapshot(unsupported)
        assert caught.value.args == ("owned outcome snapshot unsupported",)
        assert hooks == {"repr": 0, "reduce": 0}
    for unsupported in (None, object(), {}, owner, ViewSubclass(*saved), trap):
        with pytest.raises(TypeError) as caught:
            owned._owned_outcome_restore(unsupported)
        assert caught.value.args == ("owned outcome restore unsupported",)
        assert hooks == {"repr": 0, "reduce": 0}
    # Deliberately malformed exact objects are NEGATIVE fixtures only.
    missing = owned._WorkerOutcome.__new__(owned._WorkerOutcome)
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_snapshot(missing)
    assert caught.value.args == ("owned outcome snapshot unsupported",)
    for field in ("value", "error", "_ledger"):
        partial = owned._WorkerOutcome()
        delattr(partial, field)
        with pytest.raises(TypeError) as caught:
            owned._owned_outcome_snapshot(partial)
        assert caught.value.args == ("owned outcome snapshot unsupported",)
    for field, invalid in (("error", object()), ("_ledger", object()), ("_ledger", view),
                           ("error", trap), ("_ledger", trap)):
        malformed = owned._WorkerOutcome()
        setattr(malformed, field, invalid)
        with pytest.raises(TypeError) as caught:
            owned._owned_outcome_snapshot(malformed)
        assert caught.value.args == ("owned outcome view unsupported",)
        assert hooks == {"repr": 0, "reduce": 0}
    missing_view = owned._OwnedOutcomeView.__new__(owned._OwnedOutcomeView)
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_restore(missing_view)
    assert caught.value.args == ("owned outcome restore unsupported",)
    assert hooks == {"repr": 0, "reduce": 0}

    native = owned._ERROR_DICT.__get__(primary, type(primary))
    old_record = owned._owned_records(primary)[0]
    old_key = next(key for key, record in tuple(dict.items(native)) if record is old_record)
    for key, record in tuple(dict.items(native)):
        if type(record) is owned._OwnedProvenance and record.presented is primary:
            dict.__delitem__(native, key)
    owned._ERROR_TB.__set__(primary, None)
    owned._ERROR_CAUSE.__set__(primary, None)
    current_group = ExceptionGroup("replacement ledger group", [RuntimeError("replacement child")])
    current = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(current_group,))
    current_record = owned._owned_records(primary)[0]
    assert current_record is not old_record and owned._owned_genuine_record(current_record, primary)
    assert dict.__getitem__(native, old_key) is current_record
    assert current._ledger is not saved[2]
    assert any(error is current_group for error in current._ledger.errors)
    assert not any(error is current_group for error in saved[2].errors)
    edges = _owned_transport_snapshot(owner, current)
    # Neither API imports the newer authentic tag or re-settles this carrier.
    again = owned._owned_outcome_snapshot(owner)
    restored = owned._owned_outcome_restore(view)
    assert type(restored) is owned._WorkerOutcome and restored is not owner
    for observed in (view, again, restored):
        assert all(left is right for left, right in zip(
            (observed.value, observed.error, observed._ledger), saved))
    assert dict.__getitem__(native, old_key) is current_record
    _owned_transport_assert_snapshot(edges)

    invalid_owner = _owned_ledger_cycle(owned._WorkerOutcome(), primary=ValueError("isolated bad ledger"))
    invalid_view = owned._owned_outcome_snapshot(invalid_owner)
    object.__setattr__(invalid_owner._ledger, "errors", (trap,))
    with pytest.raises(owned._OwnedProvenanceUnsupported):
        owned._owned_validate_records((invalid_owner._ledger,))
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_snapshot(invalid_owner)
    assert caught.value.args == ("owned outcome view unsupported",)
    assert hooks == {"repr": 0, "reduce": 0}
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_restore(invalid_view)
    assert caught.value.args == ("owned outcome restore unsupported",)
    assert hooks == {"repr": 0, "reduce": 0}


@pytest.mark.parametrize("field", [
    "ledger-history", "ledger-custody", "ledger-transport", "ledger-consumed",
    "record-ledger", "projection-custody",
])
def test_owned_outcome_view_redacted_inert_pickle_and_provenance_exclusion(field):
    import pickle
    from pllm.runtime import planned_client as owned

    hooks = {"repr": 0, "reduce": 0}

    class PayloadTrap:
        def __repr__(self):
            hooks["repr"] += 1
            raise AssertionError("view rendered payload")

        def __reduce__(self):
            hooks["reduce"] += 1
            raise AssertionError("view serialized payload")

    secret = "outcome-view-private-content"
    primary = ValueError(secret)
    hidden = _OwnedLedgerCountingReducerError(secret)
    group = ExceptionGroup(secret, [LookupError(secret)])
    owner = _owned_ledger_cycle(owned._WorkerOutcome(), primary=primary, secondary=(hidden, group))
    projection = None
    if field == "projection-custody":
        _, projection = owned._project_owned_transport(owner, histories=(), consumed=())
    owner.value = PayloadTrap()  # Authentic captured carrier, owner-assigned value.
    view = owned._owned_outcome_snapshot(owner)
    assert view.value is owner.value and view.error is primary and view._ledger is owner._ledger
    assert any(node is hidden for node in _owned_transport_physical_history(owner))
    before = len(_owned_ledger_pickle_reductions)
    assert repr(view) == "<_OwnedOutcomeView REDACTED private>"
    reduced = view.__reduce__()
    assert type(reduced) is tuple and len(reduced) == 2
    assert reduced[0] is owned._owned_inert_provenance_marker
    assert type(reduced[1]) is tuple and reduced[1] == ()
    encoded = pickle.dumps(view)
    assert secret.encode() not in encoded
    marker = pickle.loads(encoded)
    assert type(marker) is owned._OwnedInertProvenanceMarker
    assert hooks == {"repr": 0, "reduce": 0}
    assert len(_owned_ledger_pickle_reductions) == before
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_snapshot(marker)
    assert caught.value.args == ("owned outcome snapshot unsupported",)
    with pytest.raises(TypeError) as caught:
        owned._owned_outcome_restore(marker)
    assert caught.value.args == ("owned outcome restore unsupported",)
    assert hooks == {"repr": 0, "reduce": 0}
    assert not owned._owned_genuine_record(view, primary)
    with pytest.raises(owned._OwnedProvenanceUnsupported):
        owned._owned_validate_records((view,))
    # Only known provenance fields below are in scope. Each parameter owns a
    # fresh graph; bypassed immutability is an intentionally invalid fixture,
    # not a claim about arbitrary custom attributes or physical-root custody.
    if field == "record-ledger":
        target = owned._owned_records(primary)[0]
        slot, invalid = "ledger", view
    elif field == "projection-custody":
        target = projection
        slot, invalid = "custody", (view,)
    else:
        target = owner._ledger
        slot = field.removeprefix("ledger-")
        invalid = view if slot == "transport" else (view,)
    owned._owned_validate_records((target,))
    object.__setattr__(target, slot, invalid)
    with pytest.raises(owned._OwnedProvenanceUnsupported):
        owned._owned_validate_records((target,))
    assert hooks == {"repr": 0, "reduce": 0}
    assert len(_owned_ledger_pickle_reductions) == before


def _prepared_owner_oracle_child(case, parameter, connection):
    """UNIT owner boundaries only; fixed report follows hook/thread cleanup."""
    import threading
    import numpy as np
    from pllm.runtime import transformer_client as prepared
    from pllm.runtime import planned_client as owned

    gates, threads, bookkeeping_lists = [], [], []

    class UnitBoundary:
        # Deliberately a UNIT descriptor, not PreparationRequest/protocol-ID proof.
        rows, in_features, out_features = 2, 1, 1
        seed = b"prepared-unit"

    class Resource:
        def __init__(self, failures=(), burn_failures=()):
            self.failures, self.burn_failures = list(failures), list(burn_failures)
            self.cancels, self.burns = 0, []

        def cancel(self):
            self.cancels += 1
            if self.failures:
                raise self.failures.pop(0)

        def burn(self, begin, count):
            self.burns.append((begin, count))
            if self.burn_failures:
                raise self.burn_failures.pop(0)

    def unit(audit=None):
        stage = prepared.PreparedStageRows(UnitBoundary(),
            np.array([[1], [2]], dtype=np.uint32), np.array([[3], [4]], dtype=np.uint32))
        assert stage.input_mask.shape == stage.output_mask.shape == (2, 1)
        assert stage.input_mask.dtype == stage.output_mask.dtype == np.dtype(np.uint32)
        assert stage._mask_rows is None
        inventory = prepared.PreparedInventory("prepared-unit", 2, {"stage": stage}, _audit=audit)
        assert inventory.demand is False
        return stage, inventory

    def failure(label):
        error, secondary = RuntimeError(label), LookupError(label + " history")
        captured = _owned_ledger_cycle(owned._WorkerOutcome(), primary=error, secondary=(secondary,))
        _owned_ledger_assert_originals(captured._ledger, error, (error, secondary))
        return error

    def raw_carriers(*records):
        carriers = []
        for record in records:
            for slot in record.values():
                incoming = [slot.history, slot.latest]
                for chain in (slot.pending, slot.merge_failures, slot.payload):
                    links = []
                    while chain is not None:
                        assert type(chain) is tuple and len(chain) == 2
                        carrier, chain = chain
                        links.append(carrier)
                    incoming.extend(reversed(links))
                for carrier in incoming:
                    if carrier is not None and not any(carrier is item for item in carriers):
                        carriers.append(carrier)
        return carriers

    def references(item):
        return item.value, item.error, item._ledger

    def check_views(owner, *records):
        raw = raw_carriers(*records)
        views = owner.cleanup_outcomes
        assert len(views) == len(raw)
        saved = [references(carrier) for carrier in raw]
        edges = _owned_transport_snapshot(*raw)
        for view, carrier, fields in zip(views, raw, saved):
            assert type(view) is owned._OwnedOutcomeView
            assert all(left is right for left, right in zip(references(view), fields))
            restored = owned._owned_outcome_restore(view)
            assert type(restored) is owned._WorkerOutcome and restored is not carrier
            assert all(left is right for left, right in zip(references(restored), fields))
            restored.value, restored.error, restored._ledger = object(), None, None
            assert all(left is right for left, right in zip(references(view), fields))
            assert all(left is right for left, right in zip(references(carrier), fields))
            for field in ("value", "error", "_ledger"):
                with pytest.raises(TypeError) as caught:
                    setattr(view, field, object())
                assert caught.value.args == ("owned outcome view is immutable",)
                with pytest.raises(TypeError) as caught:
                    delattr(view, field)
                assert caught.value.args == ("owned outcome view is immutable",)
        _owned_transport_assert_snapshot(edges)
        return views, saved

    def retained(views, *errors):
        physical, semantic = [], []
        for view in views:
            carrier = owned._owned_outcome_restore(view)
            physical.extend(_owned_transport_physical_history(carrier))
            semantic.extend(_owned_extended_semantic_history(carrier.error, carrier._ledger))
        for error in errors:
            assert any(node is error for node in physical)
            assert any(node is error for node in semantic)

    def start_call(function):
        result = []
        thread = threading.Thread(target=lambda: result.append(owned._capture_worker(function)))
        threads.append(thread)
        thread.start()
        return thread, result

    def owner_state(stage, inventory, lease, events, material):
        slots = []
        for record in (stage._cleanup, lease._cleanup, inventory._cleanup, inventory._audit_outcomes):
            slots.append(tuple((key, slot.version, *(id(item) for item in (
                slot.history, slot.latest, slot.pending, slot.merge_failures, slot.payload)))
                for key, slot in record.items()))
        return (inventory.status(), inventory.claimed, inventory.available,
                inventory._active, inventory._reserved, inventory._history_calls,
                inventory._resources_done, inventory._publication_done, inventory.retired,
                inventory._cancelled, inventory._cleaning, tuple(inventory._audit_attempts.items()),
                tuple(id(item) for item in inventory._leases),
                lease._closed, lease.retired, lease._resources_done, lease._history_calls,
                lease._active_methods, tuple(lease._offsets.items()), tuple(lease._burn_acks),
                lease._accounting_committed, lease._cleaning, id(lease._snapshot), id(lease._owner),
                tuple((key, id(value)) for key, value in lease._owned.items()),
                tuple((key, id(value)) for key, value in lease._verifiers.items()),
                stage._closed, stage.retired, stage._resources_done, stage._history_calls,
                stage._cleaning, stage._active_users, stage._mask_cancelled,
                id(stage.input_mask), id(stage.output_mask), tuple(slots), tuple(events), tuple(material))

    def run(patch):
        material = []

        def attempt_id(request, row):
            assert type(request) is UnitBoundary
            material.append(("attempt", row))
            return "prepared-unit-attempt-" + str(row)

        # Admitted take needs an ID, but this UNIT packet claims no protocol IDs.
        patch.setattr(prepared, "derive_online_attempt_id", attempt_id)
        original_merge = prepared._prepared_merge
        if case == "prepared-history":
            a, b = failure("A"), failure("B")
            stage, inventory = unit()
            lease = inventory.reserve(1)
            if parameter == "history-generations":
                verifier = Resource((a, b))
                stage.verification = verifier
                for error in (a, b):
                    attempt = owned._capture_worker(stage.cancel)
                    assert attempt.error is not None and not stage.retired
                    retained(stage.cleanup_outcomes, error)
                third = owned._capture_worker(stage.cancel)
                assert third.error is None and third.value is None and stage.retired
                assert verifier.cancels == 3 and stage.verification is None
                views, saved = check_views(stage, stage._cleanup)
                retained(views, a, b)
                history = stage._cleanup["verification"].history
                restored_history = owned._owned_outcome_restore(owned._owned_outcome_snapshot(history))
                assert restored_history is not history and restored_history._ledger is history._ledger
                assert any(error is a for error in restored_history._ledger.errors)
                assert any(error is b for error in restored_history._ledger.errors)
                retained((owned._owned_outcome_snapshot(history),), a, b)
                versions = tuple(slot.version for slot in stage._cleanup.values())
                assert stage.cancel() is None and verifier.cancels == 3
                assert tuple(slot.version for slot in stage._cleanup.values()) == versions
                for view, fields in zip(views, saved):
                    assert all(left is right for left, right in zip(references(view), fields))
            elif parameter == "merge-failures":
                mask, verifier = Resource(), Resource()
                stage._mask_rows, stage.verification = mask, verifier
                # Authenticate the lease's range burn BEFORE cancelling its mask
                # collaborator; cancellation is not a substitute burn witness.
                assert lease.close() is None and lease.retired
                m1, m2, m3 = failure("M1"), failure("M2"), failure("M3")
                merges, merge_calls = [], []
                merge_pass = ["first"]
                faults = {"_mask_rows": [m1, m3], "verification": [m2]}

                def merge(*args):
                    merges.append(args)
                    obligations = [name for name, slot in stage._cleanup.items()
                                   if args[0] is slot.history and args[1] is slot.pending
                                   and args[2] is slot.merge_failures]
                    assert len(obligations) == 1
                    obligation = obligations[0]
                    merge_calls.append((merge_pass[0], obligation, args))
                    if faults.get(obligation):
                        raise faults[obligation].pop(0)
                    return original_merge(*args)

                patch.setattr(prepared, "_prepared_merge", merge)
                first = owned._capture_worker(stage.cancel)
                assert first.error is not None and not stage.retired
                assert mask.cancels == verifier.cancels == 1
                assert stage._mask_rows is None and stage.verification is None
                assert stage._resources_done
                # Two resource merges plus one pending presentation merge: no
                # recursive merge fallback inside either failed consolidation.
                assert len(merges) == 3
                assert [(which, name) for which, name, args in merge_calls] == [
                    ("first", "_mask_rows"), ("first", "verification"), ("first", "pending")]
                incoming = [stage._cleanup[name].latest for name in ("_mask_rows", "verification")]
                assert all(item.error is None for item in incoming)
                for name, carrier, fault in zip(("_mask_rows", "verification"), incoming, (m1, m2)):
                    slot = stage._cleanup[name]
                    assert slot.pending[0] is carrier and slot.merge_failures[0].error is fault
                views, _ = check_views(stage, stage._cleanup)
                retained(views, m1, m2)
                mask_slot = stage._cleanup["_mask_rows"]
                original_pending, original_failures = mask_slot.pending, mask_slot.merge_failures
                first_mask_failure = original_failures[0]
                merge_pass[0] = "second"
                second_start = len(merge_calls)
                second = owned._capture_worker(stage.cancel)
                assert second.error is not None and not stage.retired
                assert mask.cancels == verifier.cancels == 1 and stage._resources_done
                # Retry the SAME unconsolidated obligation. Its exact physical
                # input and first failure chain must survive the new generation.
                assert mask_slot.pending is original_pending and mask_slot.pending[0] is incoming[0]
                assert mask_slot.latest is incoming[0]
                # Overwriting with (outcome, None) fails THIS identity assertion,
                # even if another slot or earlier cancel carrier still owns M1.
                assert mask_slot.merge_failures[1] is original_failures
                second_mask_failure = mask_slot.merge_failures[0]
                assert first_mask_failure.error is m1 and second_mask_failure.error is m3
                assert m1 is not m3 and first_mask_failure is not second_mask_failure
                linked, chain = [], mask_slot.merge_failures
                while chain is not None:
                    carrier, chain = chain
                    linked.append(carrier)
                assert len(linked) == 2 and linked[0] is second_mask_failure and linked[1] is first_mask_failure
                second_calls = merge_calls[second_start:]
                assert [(which, name) for which, name, args in second_calls] == [
                    ("second", "_mask_rows"), ("second", "verification"),
                    ("second", "pending"), ("second", "pending")]
                assert len(second_calls) == 4 and len(merges) == 3 + len(second_calls)
                assert second_calls[0][2][0] is mask_slot.history
                assert second_calls[0][2][1] is original_pending
                assert second_calls[0][2][2] is original_failures
                views, _ = check_views(stage, stage._cleanup)
                # Derive these views ONLY from the actual mask obligation's
                # fields/chains, never from owner-wide presentation history.
                mask_carriers = raw_carriers({"_mask_rows": mask_slot})
                mask_views = tuple(owned._owned_outcome_snapshot(carrier) for carrier in mask_carriers)
                for view, carrier in zip(mask_views, mask_carriers):
                    restored = owned._owned_outcome_restore(view)
                    assert restored is not carrier
                    assert all(left is right for left, right in zip(references(restored), references(carrier)))
                mask_failure_views = tuple(view for view, carrier in zip(mask_views, mask_carriers)
                                           if carrier is first_mask_failure or carrier is second_mask_failure)
                assert len(mask_failure_views) == 2
                assert {id(view.error) for view in mask_failure_views} == {id(m1), id(m3)}
                retained(mask_failure_views, m1, m3)  # Independent physical AND semantic walks.
                retained(views, m1, m2, m3)
                patch.setattr(prepared, "_prepared_merge", original_merge)
                assert stage.cancel() is None and stage.retired
                assert mask.cancels == verifier.cancels == 1
                retained(stage.cleanup_outcomes, m1, m2)
                retained(stage.cleanup_outcomes, m1, m2, m3)
                assert mask_slot.pending is None and mask_slot.merge_failures is None
                retained((owned._owned_outcome_snapshot(mask_slot.history),), m1, m3)
                assert len(merge_calls) == 3 + len(second_calls)  # Fault hook restored before recovery.
            else:
                assert parameter == "immutable-views"
                stage.verification = Resource((a,))
                merge_error = failure("pending merge")

                def reject_merge(*args):
                    raise merge_error

                patch.setattr(prepared, "_prepared_merge", reject_merge)
                assert owned._capture_worker(stage.cancel).error is not None
                assert owned._capture_worker(lease.close).error is not None
                assert owned._capture_worker(inventory.cancel).error is not None
                earlier = []
                for owner, records in ((stage, (stage._cleanup,)), (lease, (lease._cleanup,)),
                                       (inventory, (inventory._cleanup, inventory._audit_outcomes))):
                    assert any(slot.pending is not None for record in records for slot in record.values())
                    assert any(slot.merge_failures is not None for record in records for slot in record.values())
                    views, saved = check_views(owner, *records)
                    earlier.append((views, saved))
                    retained(views, merge_error)
                # Immutable references deliberately do NOT freeze error payloads.
                merge_error.args = ("still mutable error payload",)
                assert any(view.error is merge_error and view.error.args == merge_error.args
                           for views, saved in earlier for view in views)
                patch.setattr(prepared, "_prepared_merge", original_merge)
                assert stage.cancel() is None and stage.retired
                assert lease.close() is None and lease.retired
                assert inventory.cancel() is None and inventory.retired
                for views, saved in earlier:
                    for view, fields in zip(views, saved):
                        assert all(left is right for left, right in zip(references(view), fields))
            # Dense stage cancellation precedes this lease's harmless range burn.
            assert lease.close() is None and lease.retired

        elif case == "prepared-quiescence":
            if parameter == "audit-reentrant":
                a = failure("reserved audit A")
                events, holder, inside = [], {}, []

                def audit(kind, count):
                    events.append((kind, count))  # Effect before any failure.
                    if kind == "prepared_stage_rows_reserved":
                        assert sum(event == kind for event, value in events) == 1
                        inventory = holder["inventory"]
                        assert inventory._lock.acquire(blocking=False)
                        inventory._lock.release()
                        pending = owned._capture_worker(inventory.cancel)
                        assert pending.error is not None and not inventory.retired
                        nodes = _owned_extended_semantic_history(pending.error, pending._ledger)
                        assert any(type(node) is prepared.TransformerClientError and node.args == (
                            "prepared owner local retirement is pending",) for node in nodes)
                        inside.append(pending)
                        assert inventory.claimed == 1 and inventory.available == 0
                        raise a

                stage, inventory = unit(audit)
                holder["inventory"] = inventory
                reservation = owned._capture_worker(inventory.reserve, 1)
                assert reservation.error is not None and len(inside) == 1
                assert inventory.claimed == 1 and inventory.available == 0
                assert inventory._active == 0 and inventory._burned == 1 and inventory._discarded == 1
                retained(inventory.cleanup_outcomes, a)
                previous = tuple(events), dict(inventory._audit_attempts), inventory.status()
                assert inventory.cancel() is None and inventory.retired
                assert inventory.cancel() is None
                assert (tuple(events), dict(inventory._audit_attempts), inventory.status()) == previous
                retained(inventory.cleanup_outcomes, a)
            else:
                assert parameter == "presentation-paused"
                stage, inventory = unit()
                lease = inventory.reserve(1)
                entered, release = threading.Event(), threading.Event()
                gates.append(release)
                original_present = prepared._prepared_present

                def present(outcomes):
                    if threading.current_thread() is threads[-1]:
                        entered.set()
                        assert release.wait(5)
                    return original_present(outcomes)

                patch.setattr(prepared, "_prepared_present", present)
                thread, result = start_call(lease.close)
                assert entered.wait(5)
                assert lease._resources_done and lease._history_calls > 0 and not lease.retired
                assert inventory._prune_retired_leases() == []
                assert any(item is lease for item in inventory._leases)
                release.set()
                thread.join(5)
                assert not thread.is_alive() and len(result) == 1 and result[0].error is None
                assert lease.retired and lease._history_calls == 0
                assert inventory._prune_retired_leases() == []
                assert not any(item is lease for item in inventory._leases)

        elif case == "prepared-adoption":
            a, diagnostic, adoption_error = failure("child A"), failure("new diagnostic"), failure("adoption M")
            stage, inventory = unit()
            lease = inventory.reserve(1)
            resource = Resource(burn_failures=(a,))
            stage._mask_rows = resource
            assert owned._capture_worker(lease.close).error is not None
            assert lease.close() is None and lease.retired and lease._resources_done
            assert resource.burns == [(0, 1), (0, 1)]
            retained(lease.cleanup_outcomes, a)
            child_views, child_saved = check_views(lease, lease._cleanup)
            key = ("lease", lease.start)
            original_collect = prepared._prepared_collect_adoption
            collections, staged = [], []

            def collect(*args):
                collections.append(args)
                if len(collections) == 1:
                    if parameter == "adoption-failure":
                        raise adoption_error
                    assert parameter == "adoption-version"
                    original_collect(*args)
                    # Genuine producer changes the live slot version, not a flag.
                    incoming = _owned_ledger_cycle(owned._WorkerOutcome(), primary=diagnostic)
                    staged.append(incoming)
                    with inventory._lock:
                        prepared._prepared_stage(inventory._cleanup, key, incoming)
                    return
                return original_collect(*args)

            patch.setattr(prepared, "_prepared_collect_adoption", collect)
            first = inventory._prune_retired_leases()
            assert len(first) == 1 and first[0].error is not None
            assert any(item is lease for item in inventory._leases) and not inventory._publication_done
            slot = inventory._cleanup[key]
            assert type(key) is tuple and key == ("lease", lease.start)
            assert slot.payload is not None and slot.pending is not None
            payload_views, payload_values = [], []
            chain = slot.payload
            while chain is not None:
                carrier, chain = chain
                assert type(carrier) is owned._WorkerOutcome and carrier.error is None
                assert type(carrier.value) is tuple
                payload_values.append(carrier.value)
                payload_views.extend(carrier.value)
            assert payload_views and all(type(view) is owned._OwnedOutcomeView for view in payload_views)
            retained(payload_views, a)
            old_views, old_saved = check_views(inventory, inventory._cleanup, inventory._audit_outcomes)
            if parameter == "adoption-failure":
                assert slot.latest.error is adoption_error
                retained(old_views, adoption_error)
                expected = (a, adoption_error)
            else:
                incoming = raw_carriers(inventory._cleanup)
                assert len(staged) == 1 and any(item is staged[0] for item in incoming)
                assert any(item is collections[0][0][0] for item in incoming)
                retained(old_views, a, diagnostic, first[0].error)
                expected = (a, diagnostic, first[0].error)
            patch.setattr(prepared, "_prepared_collect_adoption", original_collect)
            removed = []

            class UnitLeaseList(list):
                def __setitem__(self, index, replacement):
                    assert type(index) is slice and index == slice(None, None, None)
                    assert any(item is lease for item in self)
                    assert not any(item is lease for item in replacement)
                    assert slot.pending is None and slot.merge_failures is None
                    assert slot.payload is not None  # Release follows slice commit.
                    assert slot.latest.error is None and slot.latest.value is None
                    views = (owned._owned_outcome_snapshot(slot.history),)
                    retained(views, *expected)
                    removed.append(slot.history)
                    return list.__setitem__(self, index, replacement)

            # UNIT bookkeeping witness only, not physical-reachability proof.
            inventory._leases = UnitLeaseList(inventory._leases)
            bookkeeping_lists.append(inventory)
            assert inventory._prune_retired_leases() == []
            assert len(removed) == 1 and slot.history is removed[0]
            assert not any(item is lease for item in inventory._leases)
            assert slot.payload is None and slot.pending is None and slot.merge_failures is None
            assert slot.latest.value is None and slot.latest.error is None
            assert all(view.value is not payload for view in inventory.cleanup_outcomes for payload in payload_values)
            assert inventory._prune_retired_leases() == [] and len(removed) == 1
            for views, saved in ((child_views, child_saved), (old_views, old_saved)):
                for view, fields in zip(views, saved):
                    assert all(left is right for left, right in zip(references(view), fields))
                    restored = owned._owned_outcome_restore(view)
                    assert all(left is right for left, right in zip(references(restored), fields))
            retained(payload_views, a)
            retained((owned._owned_outcome_snapshot(slot.history),), *expected)

        else:
            assert case == "prepared-terminality"
            events = []
            stage, inventory = unit(lambda kind, count: events.append((kind, count)))
            lease = inventory.reserve(1)
            original_burn = prepared.PreparedStageRows.burn

            def burn(self, begin, count):
                if self is stage:
                    material.append(("burn", begin, count))
                return original_burn(self, begin, count)

            patch.setattr(prepared.PreparedStageRows, "burn", burn)
            if parameter == "held-alias":
                r, s, attempts = lease.take("stage", 1)
                assert r.shape == s.shape == (1, 1) and len(attempts) == 1
                assert lease.close() is None and lease.retired
                assert inventory._prune_retired_leases() == [] and lease not in inventory._leases
                views, saved = check_views(lease, lease._cleanup)
                before = owner_state(stage, inventory, lease, events, material)
                masks = stage.input_mask.copy(), stage.output_mask.copy()
                touches = []

                class TerminalInput:
                    @property
                    def shape(self):
                        touches.append("shape")
                        raise AssertionError("terminal input shape touched")

                    @property
                    def prepare(self):
                        touches.append("prepare")
                        raise AssertionError("terminal layout prepare touched")

                    def astype(self, *args, **kwargs):
                        touches.append("astype")
                        raise AssertionError("terminal input converted")

                poison = TerminalInput()
                for rejected in (owned._capture_worker(lease.take, "stage", 1),
                                 owned._capture_worker(lease._prepare_native, "stage", poison, poison, None, 8)):
                    assert type(rejected.error) is prepared.TransformerClientError
                    assert rejected.error.args == ("prepared inventory lease is closed",)
                assert lease.close() is None and touches == []
                assert owner_state(stage, inventory, lease, events, material) == before
                assert np.array_equal(stage.input_mask, masks[0]) and np.array_equal(stage.output_mask, masks[1])
                for view, fields in zip(views, saved):
                    assert all(left is right for left, right in zip(references(view), fields))
            elif parameter == "pending-consolidation":
                merge_error = failure("post-physical consolidation")

                def merge(history, pending, failures, views=()):
                    slot = lease._cleanup.get(("burn", "stage"))
                    if slot is not None and history is slot.history and pending is slot.pending:
                        raise merge_error
                    return original_merge(history, pending, failures, views)

                patch.setattr(prepared, "_prepared_merge", merge)
                assert owned._capture_worker(lease.close).error is not None
                assert lease._resources_done and lease._accounting_committed and not lease.retired
                assert "stage" in lease._burn_acks
                assert inventory._prune_retired_leases() == [] and any(item is lease for item in inventory._leases)
                frozen = tuple(events), tuple(material), inventory.status()
                retained(lease.cleanup_outcomes, merge_error)
                patch.setattr(prepared, "_prepared_merge", original_merge)
                assert lease.close() is None and lease.retired
                assert inventory._prune_retired_leases() == [] and lease not in inventory._leases
                assert (tuple(events), tuple(material), inventory.status()) == frozen
                assert material == [("burn", 0, 1)]
                retained(inventory.cleanup_outcomes, merge_error)
            else:
                assert parameter == "admission-race"
                entered, release = threading.Event(), threading.Event()
                gates.append(release)
                original_take = prepared.PreparedInventoryLease._take
                bodies, reverse = [], []

                def take(self, stage_id, count):
                    if self is lease:
                        entered.set()
                        assert release.wait(5)
                        bodies.append(self)
                    elif reverse and self is reverse[0]:
                        bodies.append(self)
                    return original_take(self, stage_id, count)

                patch.setattr(prepared.PreparedInventoryLease, "_take", take)
                thread, result = start_call(lambda: lease.take("stage", 1))
                assert entered.wait(5) and lease._history_calls == 1 and not lease.retired
                close = owned._capture_worker(lease.close)
                assert close.error is not None and lease._resources_done and not lease.retired
                assert inventory._prune_retired_leases() == [] and any(item is lease for item in inventory._leases)
                release.set()
                thread.join(5)
                assert not thread.is_alive() and len(result) == 1 and result[0].error is not None
                assert bodies == [lease] and lease._history_calls == 0
                assert inventory._stage_claimed == 0 and lease._offsets == {}
                assert lease.close() is None and lease.retired
                assert inventory._prune_retired_leases() == [] and lease not in inventory._leases
                reverse_stage, reverse_inventory = unit()
                reverse_lease = reverse_inventory.reserve(1)
                reverse.append(reverse_lease)
                assert reverse_lease.close() is None and reverse_lease.retired
                assert reverse_inventory._prune_retired_leases() == []
                rejected = owned._capture_worker(reverse_lease.take, "stage", 1)
                assert type(rejected.error) is prepared.TransformerClientError
                assert rejected.error.args == ("prepared inventory lease is closed",)
                assert bodies == [lease] and reverse_inventory._stage_claimed == 0

    try:
        try:
            with pytest.MonkeyPatch.context() as patch:
                try:
                    run(patch)
                finally:
                    for gate in gates:
                        gate.set()
                    for thread in threads:
                        if thread.ident is not None:
                            thread.join(5)
                            assert not thread.is_alive()
                    for inventory in bookkeeping_lists:
                        # Remove observer subclass, preserving actual committed contents.
                        inventory._leases = list(inventory._leases)
        except BaseException as error:
            trace = BaseException.__dict__["__traceback__"].__get__(error, type(error))
            line = 0
            while trace is not None:
                line = trace.tb_lineno
                trace = trace.tb_next
            category = "assertion" if issubclass(type(error), AssertionError) else "error"
            connection.send(("FAIL", case, category, line))
        else:
            connection.send(("PASS", case, "shutdown-complete"))
    finally:
        connection.close()


@pytest.mark.parametrize("scenario", ["history-generations", "merge-failures", "immutable-views"])
def test_prepared_owner_history_generations_and_immutable_snapshots(scenario):
    _owned_oracle_parent_runner("prepared-history", scenario, target=_prepared_owner_oracle_child)


@pytest.mark.parametrize("scenario", ["audit-reentrant", "presentation-paused"])
def test_prepared_owner_quiescence_blocks_early_retirement(scenario):
    _owned_oracle_parent_runner("prepared-quiescence", scenario, target=_prepared_owner_oracle_child)


@pytest.mark.parametrize("scenario", ["adoption-failure", "adoption-version"])
def test_prepared_owner_history_adoption_retries_before_child_prune(scenario):
    _owned_oracle_parent_runner("prepared-adoption", scenario, target=_prepared_owner_oracle_child)


@pytest.mark.parametrize("scenario", ["held-alias", "pending-consolidation", "admission-race"])
def test_prepared_owner_terminal_admission_and_consolidation(scenario):
    _owned_oracle_parent_runner("prepared-terminality", scenario, target=_prepared_owner_oracle_child)
