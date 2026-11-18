"""Bounded stateful convolution versus the upstream depthwise PyTorch arithmetic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pllm import Model, lower_model
from pllm.profiles import MaskedLinearCpu
from pllm.runtime.model_binding import RuntimeBindingError, _runtime_config
from pllm.runtime.semantic_stages import scheduled_stage_specs
from pllm.state import BoundedDepthwiseCausalConvolution, HybridStateError


def _torch_reference(
    samples: np.ndarray, state: np.ndarray, weight: np.ndarray, bias: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    prior = torch.from_numpy(state.copy())
    inputs = torch.from_numpy(samples.transpose(0, 2, 1).copy())
    filter_weight = torch.from_numpy(weight[:, None, :].copy())
    filter_bias = None if bias is None else torch.from_numpy(bias.copy())
    joined = torch.cat((prior, inputs), dim=-1)
    output = F.silu(
        F.conv1d(joined, filter_weight, filter_bias, groups=weight.shape[0])[:, :, -samples.shape[1] :]
    ).transpose(1, 2)
    return output.numpy(), joined[:, :, -weight.shape[1] :].numpy()


@pytest.mark.parametrize("kernel_size", [1, 2, 4, 7])
@pytest.mark.parametrize("with_bias", [False, True])
def test_causal_convolution_prefill_decode_state_matches_torch(
    kernel_size: int, with_bias: bool
) -> None:
    rng = np.random.default_rng(0xAC52 + kernel_size)
    weight = rng.normal(size=(5, kernel_size)).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32) if with_bias else None
    reference_weight = weight.copy()
    reference_bias = None if bias is None else bias.copy()
    kernel = BoundedDepthwiseCausalConvolution(weight, bias=bias)
    weight[:] = 120.0  # caller cannot change the committed coefficient array
    if bias is not None:
        bias[:] = -120.0
    first = rng.normal(size=(1, 3, 5)).astype(np.float32)
    second = rng.normal(size=(1, 4, 5)).astype(np.float32)
    state = kernel.initial_state()
    original = state.copy()
    prefill, state_after_prefill = kernel.evaluate(first, state, mode="prefill")
    expected_prefill, expected_state = _torch_reference(
        first, state, reference_weight, reference_bias
    )
    np.testing.assert_allclose(prefill, expected_prefill, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(state_after_prefill, expected_state)
    np.testing.assert_array_equal(state, original)
    for token in second.transpose(1, 0, 2):
        actual, state_after_prefill = kernel.evaluate(token[:, None, :], state_after_prefill, mode="decode")
        expected, expected_state = _torch_reference(
            token[:, None, :], expected_state, reference_weight, reference_bias
        )
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(state_after_prefill, expected_state)
    full = np.concatenate((first, second), axis=1)
    full_output, full_state = kernel.evaluate(full, kernel.initial_state(), mode="prefill")
    expected_full, expected_full_state = _torch_reference(
        full, kernel.initial_state(), reference_weight, reference_bias
    )
    np.testing.assert_allclose(full_output, expected_full, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(full_state, expected_full_state)


def test_causal_convolution_bad_inputs_leave_state_and_weights_unchanged() -> None:
    kernel = BoundedDepthwiseCausalConvolution(
        np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 0.5]], dtype=np.float32)
    )
    valid = np.ones((1, 2, 2), dtype=np.float32)
    state = kernel.initial_state()
    for samples, saved, mode in [
        (valid.astype(np.float64), state, "prefill"),
        (valid, state.astype(np.float64), "prefill"),
        (valid, state, "decode"),
        (np.full_like(valid, np.nan), state, "prefill"),
        (np.ones((1, 257, 2), dtype=np.float32), state, "prefill"),
        (valid, np.full_like(state, np.nan), "prefill"),
        (valid, state, "unknown"),
    ]:
        before = state.copy()
        with pytest.raises(HybridStateError):
            kernel.evaluate(samples, saved, mode=mode)  # type: ignore[arg-type]
        np.testing.assert_array_equal(state, before)
    huge = np.full((1, 1, 2), np.finfo(np.float32).max, dtype=np.float32)
    with pytest.raises(HybridStateError, match="finite"):
        kernel.evaluate(huge, state, mode="prefill")
    np.testing.assert_array_equal(state, kernel.initial_state())

    with pytest.raises(HybridStateError):
        BoundedDepthwiseCausalConvolution(np.ones((8193, 4), dtype=np.float32))
    with pytest.raises(HybridStateError):
        BoundedDepthwiseCausalConvolution(np.ones((2, 17), dtype=np.float32))
    with pytest.raises(HybridStateError):
        BoundedDepthwiseCausalConvolution(np.ones((2, 3), dtype=np.float32), bias=np.ones(3, dtype=np.float32))


def test_causal_convolution_accepts_bounded_full_width_qwen35_state() -> None:
    channels, kernel_size = 8192, 4
    weights = np.ones((channels, kernel_size), dtype=np.float32) / kernel_size
    reference = BoundedDepthwiseCausalConvolution(weights)
    values = np.ones((1, 2, channels), dtype=np.float32)
    output, state = reference.evaluate(values, reference.initial_state(), mode="prefill")
    assert output.shape == (1, 2, channels)
    assert state.shape == (1, channels, kernel_size)
    assert np.all(np.isfinite(output))


def test_pinned_hybrid_source_has_explicit_state_and_native_schedule() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "crates/pllm-models/tests/fixtures/Qwen3.5-4B-851bf6e-config.json"
    )
    plan = lower_model(source.read_bytes(), batch=1, max_input_tokens=5, max_new_tokens=2)
    prefill = plan.prefill
    initialized = next(row for row in prefill["operations"] if row["operator"] == "state_initialize")
    assert initialized["attributes"] == {
        "initial_value": 0,
        "dtype": "float32",
        "state_kind": "convolution",
    }
    assert initialized["id"] not in {row["id"] for row in prefill["state_inputs"]}
    schedule = plan.runtime_schedule(MaskedLinearCpu(Model("org/model"))).to_dict()
    assert schedule["prefill"]["state_inputs"] == []
    assert len(schedule["prefill"]["state_outputs"]) == 64
    assert schedule["model_plan_digest"] == plan.digest
    stages = scheduled_stage_specs(plan, MaskedLinearCpu(Model("org/model")))
    assert stages[0].role == "token_lookup" and stages[-1].role == "lm_head"
    grouped = [stage for stage in stages if stage.role == "semantic_linear" and len(stage.weight_keys) > 1]
    assert any(len(stage.weight_keys) >= 4 for stage in grouped), [
        (stage.id, stage.role, len(stage.weight_keys))
        for stage in stages if len(stage.weight_keys) > 1
    ][:8]


def test_missing_source_bos_requires_explicit_non_adding_tokenizer() -> None:
    config = json.loads((
        Path(__file__).resolve().parents[1]
        / "crates/pllm-models/tests/fixtures/Qwen3.5-4B-851bf6e-config.json"
    ).read_text())["text_config"]
    assert "bos_token_id" not in config
    descriptor = {"bos_token_id": 2, "add_bos_token": False}
    transport = {
        **config,
        "bos_token_id": 2,
        "bos_token_policy": "nonempty_only",
        "semantic_source_config": {"text_config": config},
    }
    runtime = _runtime_config(transport, nested_source=True, tokenizer_descriptor=descriptor)
    assert runtime["bos_token_id"] == 2
    assert "bos_token_id" not in config
    for forged in (None, {**descriptor, "add_bos_token": True}, {**descriptor, "bos_token_id": -1}):
        with pytest.raises(RuntimeBindingError, match="BOS"):
            _runtime_config(transport, nested_source=True, tokenizer_descriptor=forged)
    with pytest.raises(RuntimeBindingError, match="BOS"):
        _runtime_config({**transport, "bos_token_policy": "ignored"}, nested_source=True, tokenizer_descriptor=descriptor)


# Local NumPy ownership/retirement contracts only: no native or model admission.
class _Sol15FillArray(np.ndarray):
    def __array_finalize__(self, source):
        self._sol15_control = getattr(source, "_sol15_control", None)

    def fill(self, value):
        control = self._sol15_control
        if control is not None:
            control["calls"] += 1
            if control["failures"]:
                raise control["failures"].pop(0)
        return super().fill(value)


class _Sol15ObservedFillArray(np.ndarray):
    """Observe genuine scratch fills without inheriting any fault schedule."""

    def __array_finalize__(self, source):
        self._sol15_observation = getattr(source, "_sol15_observation", None)

    def fill(self, value):
        if self._sol15_observation is not None:
            self._sol15_observation["calls"] += 1
        return super().fill(value)


def _sol15_inputs(tokens=1):
    # Same seed, layout, and finite float32 domain as test_owned_recurrence.inputs.
    rng = np.random.default_rng(617)
    q = rng.normal(size=(1, tokens, 1, 2)).astype(np.float32)
    k = rng.normal(size=q.shape).astype(np.float32)
    v = rng.normal(size=(1, tokens, 1, 2)).astype(np.float32)
    decay = -rng.random((1, tokens, 1), dtype=np.float32)
    beta = rng.random(decay.shape, dtype=np.float32)
    return q, k, v, decay, beta


def _sol15_owner(monkeypatch, selected=()):
    from pllm.state import OwnedGatedDeltaRecurrence
    import pllm.runtime.semantic_hybrid as hybrid

    observed = ("k", "delta", "outer")
    controls = {name: {"calls": 0, "failures": []} for name in (*selected, *observed)}
    original_zeros, original_empty, original_empty_like = np.zeros, np.empty, np.empty_like
    seen = {"state": 0, "q": 0, "k": 0, "delta": 0, "outer": 0}
    constructed = {}

    def instrument(array, name):
        if name in selected:
            array = array.view(_Sol15FillArray)
            array._sol15_control = controls[name]
        elif name in observed:
            array = array.view(_Sol15ObservedFillArray)
            array._sol15_observation = controls[name]
        constructed[name] = array
        return array

    def zeros(shape, *args, **kwargs):
        array = original_zeros(shape, *args, **kwargs)
        if tuple(shape) == (1, 1, 2, 2) and array.dtype == np.float32 and not seen["state"]:
            seen["state"] += 1
            return instrument(array, "state")
        return array

    def empty(shape, *args, **kwargs):
        array = original_empty(shape, *args, **kwargs)
        if tuple(shape) == (1, 2) and array.dtype == np.float32 and not seen["q"]:
            seen["q"] += 1
            return instrument(array, "q")
        if tuple(shape) == (1, 2) and array.dtype == np.float32 and not seen["delta"]:
            seen["delta"] += 1
            return instrument(array, "delta")
        if tuple(shape) == (1, 2, 2) and array.dtype == np.float32 and not seen["outer"]:
            seen["outer"] += 1
            return instrument(array, "outer")
        return array

    def empty_like(array, *args, **kwargs):
        kwargs["subok"] = False
        result = original_empty_like(array, *args, **kwargs)
        if array is constructed.get("q") and not seen["k"]:
            seen["k"] += 1
            return instrument(result, "k")
        return result

    with monkeypatch.context() as factories:
        factories.setattr(hybrid.np, "zeros", zeros)
        factories.setattr(hybrid.np, "empty", empty)
        factories.setattr(hybrid.np, "empty_like", empty_like)
        owner = OwnedGatedDeltaRecurrence(1, 1, 2, 2, maximum_tokens=3)
    assert np.zeros is original_zeros and np.empty is original_empty
    assert np.empty_like is original_empty_like
    assert seen == {"state": 1, "q": 1, "k": 1, "delta": 1, "outer": 1}
    workspace = owner._workspace
    arrays = {"state": owner._state, **{
        name: getattr(workspace, name) for name in ("q", "k", "delta", "outer")
    }}
    assert arrays["state"].shape == (1, 1, 2, 2)
    assert arrays["q"].shape == arrays["k"].shape == arrays["delta"].shape == (1, 2)
    assert arrays["outer"].shape == (1, 2, 2)
    for name, array in arrays.items():
        assert array is constructed[name]
        assert isinstance(array, _Sol15FillArray) == (name in selected)
        assert isinstance(array, _Sol15ObservedFillArray) == (name in observed)
        if name in observed:
            assert array._sol15_observation is controls[name]
            assert not hasattr(array, "_sol15_control")
        assert array.dtype == np.float32
    data = _sol15_inputs()
    owner.evaluate(*data)
    assert owner.position == 1
    for index, array in enumerate(arrays.values(), 1):
        array[...] = np.float32(index + 10)
    for control in controls.values():
        # Keep setup/warmup/sentinel accounting distinct from cleanup attempts.
        control["setup_calls"] = control["calls"]
        control["calls"] = 0
        assert control["setup_calls"] == 0
    before = {name: np.asarray(array).copy() for name, array in arrays.items()}
    clear_entries = []
    original_clear = workspace.clear

    def clear():
        clear_entries.append(frozenset(workspace._clear_acks))
        return original_clear()

    monkeypatch.setattr(workspace, "clear", clear)
    return owner, workspace, arrays, controls, before, clear_entries, data


def _sol15_pending(owner, workspace, arrays, data):
    assert owner._state is arrays["state"] and owner._workspace is workspace
    assert owner._close_pending["state"] is arrays["state"]
    assert owner._close_pending["workspace"] is workspace
    for name in ("q", "k", "delta", "outer"):
        assert getattr(workspace, name) is arrays[name]
    assert owner.state_bytes == arrays["state"].nbytes
    assert owner.workspace_bytes == sum(arrays[name].nbytes for name in ("q", "k", "delta", "outer"))
    for operation in (lambda: owner.evaluate(*data), owner.snapshot, owner.__enter__):
        with pytest.raises(HybridStateError, match="closed"):
            operation()


def _sol15_retired(owner, arrays):
    assert owner._state is None and owner._workspace is None
    assert owner._close_pending is None
    assert owner.state_bytes == owner.workspace_bytes == 0
    for array in arrays.values():
        np.testing.assert_array_equal(np.asarray(array), np.zeros(array.shape, dtype=np.float32))


def _sol15_history_origins(owner):
    from pllm.runtime import planned_client as owned

    roots = tuple(record[1]._ledger for record in owner._close_history
                  if record[1] is not None and record[1]._ledger is not None)
    originals = []
    for node in owned._owned_history_nodes(roots):
        if type(node) is owned._OwnedFailureLedger:
            originals.extend(node.errors)
    return roots, originals


def _sol15_attempt(function):
    # Callers make each attempt outside any previous exception handler.
    try:
        function()
    except Exception as error:
        return error
    raise AssertionError("expected ordinary failure")


@pytest.mark.parametrize("failed", ["state", "q", "both"])
def test_sol15_close_ack_retry(monkeypatch, failed):
    failed_names = ("state", "q") if failed == "both" else (failed,)
    owner, workspace, arrays, controls, before, clear_entries, data = _sol15_owner(
        monkeypatch, ("state", "q")
    )
    failures = {name: RuntimeError("close " + name) for name in failed_names}
    for name in failed_names:
        controls[name]["failures"][:] = [failures[name]]
    delivered = _sol15_attempt(owner.close)
    assert delivered is failures[failed_names[0]]
    assert owner._close_pending["acks"] == ({"workspace"} if failed == "state" else
                                           {"state"} if failed == "q" else set())
    assert workspace._clear_acks == ({"q", "k", "delta", "outer"} if failed == "state" else
                                     {"k", "delta", "outer"})
    assert clear_entries == [frozenset()]
    for name, array in arrays.items():
        expected = before[name] if name in failed_names else np.zeros(array.shape, dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(array), expected)
    assert all(control["calls"] == 1 for control in controls.values())
    _sol15_pending(owner, workspace, arrays, data)
    for control in controls.values():
        control["failures"].clear()
    owner.close()
    _sol15_retired(owner, arrays)
    for name, control in controls.items():
        assert control["calls"] == (2 if name in failed_names else 1)
    assert clear_entries == ([frozenset()] if failed == "state" else
                             [frozenset(), frozenset({"k", "delta", "outer"})])
    assert workspace._clear_acks == {"q", "k", "delta", "outer"}
    counts = tuple(control["calls"] for control in controls.values()), len(clear_entries)
    owner.close()
    assert counts == (tuple(control["calls"] for control in controls.values()), len(clear_entries))


@pytest.mark.parametrize("source", ["arithmetic", "body"])
def test_sol15_source_primary_cleanup_secondary(monkeypatch, source):
    import pllm.runtime.semantic_hybrid as hybrid

    owner, workspace, arrays, controls, before, clear_entries, data = _sol15_owner(
        monkeypatch, ("state", "q")
    )
    primary = RuntimeError("source P")
    state_failure = RuntimeError("state S")
    q_failure = RuntimeError("workspace Wq")
    controls["state"]["failures"][:] = [state_failure]
    controls["q"]["failures"][:] = [q_failure, q_failure] if source == "arithmetic" else [q_failure]
    original_einsum = hybrid.np.einsum
    fault_q = []

    def einsum(expression, *args, **kwargs):
        if expression == "hkv,hk->hv":
            fault_q.append(np.asarray(arrays["q"]).copy())
            raise primary
        return original_einsum(expression, *args, **kwargs)

    def body():
        with owner:
            raise primary

    if source == "arithmetic":
        with monkeypatch.context() as arithmetic:
            arithmetic.setattr(hybrid.np, "einsum", einsum)
            delivered = _sol15_attempt(lambda: owner.evaluate(*data))
    else:
        delivered = _sol15_attempt(body)
    assert delivered is primary
    assert owner.position == 1
    _sol15_pending(owner, workspace, arrays, data)
    assert owner._close_pending["acks"] == set()
    assert workspace._clear_acks == {"k", "delta", "outer"}
    assert controls["state"]["calls"] == 1
    assert controls["q"]["calls"] == (2 if source == "arithmetic" else 1)
    # Arithmetic prior is np.asarray(state): its emergency zero is not State.fill.
    np.testing.assert_array_equal(np.asarray(arrays["state"]),
                                  np.zeros_like(before["state"]) if source == "arithmetic" else before["state"])
    np.testing.assert_array_equal(np.asarray(arrays["q"]),
                                  fault_q[0] if source == "arithmetic" else before["q"])
    assert len(fault_q) == (1 if source == "arithmetic" else 0)
    for name in ("k", "delta", "outer"):
        assert not np.any(arrays[name])
    source_records = [record for record in owner._close_history if record[0].error is primary]
    assert len(source_records) == 1
    source_record = source_records[0]
    source_raw = source_record[0]
    source_outcome = source_record[1]
    assert source_raw.error is primary
    assert source_outcome is not None and source_outcome.error is primary
    source_ledger = source_outcome._ledger  # Ordinary body P may have no ledger yet.
    cleanup_records = [record for record in owner._close_history if record is not source_record]
    cleanup_ledgers = [record[1]._ledger for record in cleanup_records
                       if record[1] is not None and record[1]._ledger is not None]
    assert cleanup_ledgers
    for expected in (state_failure, q_failure):
        assert any(expected is original for ledger in cleanup_ledgers for original in ledger.errors)
    roots, originals = _sol15_history_origins(owner)
    assert roots
    for expected in (state_failure, q_failure):
        assert any(expected is original for original in originals)
    state_records = [record for record in owner._close_history if record[0].error is state_failure]
    q_records = [record for record in owner._close_history if record[0].error is q_failure]
    assert state_records and q_records
    assert all(record[1] is not None and record[1].error is record[0].error
               for record in (*state_records, *q_records))
    captured = tuple((record, record[1], record[1]._ledger) for record in owner._close_history)
    for control in controls.values():
        control["failures"].clear()
    owner.close()  # A successful explicit retry must not redeliver old failures.
    _sol15_retired(owner, arrays)
    for record, outcome, ledger in captured:
        assert any(record is current for current in owner._close_history)
        assert record[1] is outcome and outcome._ledger is ledger
    assert source_record[0] is source_raw and source_raw.error is primary
    assert source_record[1] is source_outcome
    assert source_outcome.error is primary and source_outcome._ledger is source_ledger
    assert len(clear_entries) == (3 if source == "arithmetic" else 2)
    owner.close()


@pytest.mark.parametrize("failed", ["state", "q"])
def test_sol15_retry_generations_remain_rooted(monkeypatch, failed):
    from pllm.runtime import planned_client as owned

    owner, workspace, arrays, controls, before, clear_entries, data = _sol15_owner(
        monkeypatch, ("state", "q")
    )
    first, second = RuntimeError("M1"), RuntimeError("M2")
    tail1, tail2 = RuntimeError("original tail 1"), RuntimeError("original tail 2")
    seeds = []
    for primary, tail in ((first, tail1), (second, tail2)):
        settled = owned._settle_owned(owned._WorkerOutcome(error=primary),
                                      secondary=(owned._WorkerOutcome(error=tail),))
        assert settled.error is primary
        assert settled._ledger is not None
        captured = owned._capture_worker(lambda error=primary: owned._resolve_owned(
            owned._WorkerOutcome(error=error)))
        assert captured.error is primary and captured._ledger is not None
        assert owned._owned_recover(primary) is not None
        for expected in (primary, tail):
            assert any(expected is original for original in captured._ledger.errors)
        seeds.append(captured._ledger)
    assert seeds[0] is not seeds[1]
    assert not any(original is first or original is tail1 for original in seeds[1].errors)
    assert not any(original is second or original is tail2 for original in seeds[0].errors)
    controls[failed]["failures"][:] = [first, second]
    delivered1 = _sol15_attempt(owner.close)
    assert delivered1 is first
    assert all(control["calls"] == 1 for control in controls.values())
    record1 = next(record for record in owner._close_history if record[0].error is first)
    captured1, ledger1 = record1[1], record1[1]._ledger
    assert captured1.error is first and ledger1 is not None
    assert any(tail1 is original for original in ledger1.errors)
    _sol15_pending(owner, workspace, arrays, data)
    delivered2 = _sol15_attempt(owner.close)
    assert delivered2 is second
    record2 = next(record for record in owner._close_history if record[0].error is second)
    captured2, ledger2 = record2[1], record2[1]._ledger
    assert record2 is not record1 and captured2 is not captured1 and ledger2 is not ledger1
    assert captured2.error is second and ledger2 is not None
    assert any(tail2 is original for original in ledger2.errors)
    assert controls[failed]["calls"] == 2
    for name, control in controls.items():
        if name != failed:
            assert control["calls"] == 1
    np.testing.assert_array_equal(np.asarray(arrays[failed]), before[failed])
    assert owner._close_pending["acks"] == ({"workspace"} if failed == "state" else {"state"})
    assert workspace._clear_acks == ({"q", "k", "delta", "outer"} if failed == "state" else
                                     {"k", "delta", "outer"})
    _sol15_pending(owner, workspace, arrays, data)
    owner.close()
    _sol15_retired(owner, arrays)
    assert controls[failed]["calls"] == 3
    sibling = "q" if failed == "state" else "state"
    assert controls[sibling]["calls"] == 1
    for name in ("k", "delta", "outer"):
        assert controls[name]["calls"] == 1
    assert clear_entries == ([frozenset()] if failed == "state" else
                             [frozenset(), frozenset({"k", "delta", "outer"}),
                              frozenset({"k", "delta", "outer"})])
    roots, originals = _sol15_history_origins(owner)
    for record, outcome, ledger, primary, tail in (
        (record1, captured1, ledger1, first, tail1),
        (record2, captured2, ledger2, second, tail2),
    ):
        assert any(record is current for current in owner._close_history)
        assert record[0].error is primary and record[1] is outcome and outcome._ledger is ledger
        assert any(ledger is root for root in roots)
        assert any(primary is original for original in ledger.errors)
        assert any(tail is original for original in ledger.errors)
    for expected in (first, tail1, second, tail2):
        assert any(expected is original for original in originals)
    counts = tuple(control["calls"] for control in controls.values()), len(clear_entries), len(owner._close_history)
    owner.close()
    assert counts == (tuple(control["calls"] for control in controls.values()), len(clear_entries), len(owner._close_history))


def test_sol15_context_body_successful_cleanup(monkeypatch):
    owner, workspace, arrays, controls, before, clear_entries, data = _sol15_owner(
        monkeypatch, ("state", "q")
    )
    primary = RuntimeError("body P, cleanup succeeds")

    def body():
        with owner as entered:
            assert entered is owner
            raise primary

    assert _sol15_attempt(body) is primary
    _sol15_retired(owner, arrays)
    assert controls["state"]["calls"] == controls["q"]["calls"] == 1
    assert clear_entries == [frozenset()]
    counts = len(owner._close_history)
    owner.close()
    assert controls["state"]["calls"] == controls["q"]["calls"] == 1
    assert clear_entries == [frozenset()] and len(owner._close_history) == counts


@pytest.mark.parametrize("case", ["invalid_beta", "exhausted_limit", "valid_control"])
def test_sol15_rejection_preserves_numeric_owner(case):
    from pllm.state import BoundedGatedDeltaRecurrence, OwnedGatedDeltaRecurrence

    ordered = _sol15_inputs(tokens=3)
    data = tuple(array[:, :1] for array in ordered)
    reference = BoundedGatedDeltaRecurrence(1, 1, 2, 2)
    state = reference.initial_state()
    owner = OwnedGatedDeltaRecurrence(1, 1, 2, 2, maximum_tokens=3)
    workspace = owner._workspace
    roots = (owner._state, workspace.q, workspace.k, workspace.delta, workspace.outer)
    byte_counts = owner.state_bytes, owner.workspace_bytes
    outputs = []

    def valid_step():
        nonlocal state
        rows = tuple(array[:, owner.position:owner.position + 1] for array in ordered)
        expected, state = reference.evaluate(*rows, state, mode="decode")
        actual = owner.evaluate(*rows, mode="decode")
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(owner.snapshot().view(np.uint32), state.view(np.uint32))
        outputs.append((actual, actual.copy()))

    def unchanged(saved, position):
        assert owner.position == position
        assert owner._workspace is workspace and owner._state is roots[0]
        assert all(getattr(workspace, name) is root
                   for name, root in zip(("q", "k", "delta", "outer"), roots[1:]))
        assert (owner.state_bytes, owner.workspace_bytes) == byte_counts
        np.testing.assert_array_equal(owner.snapshot().view(np.uint32), saved.view(np.uint32))

    valid_step()
    if case == "invalid_beta":
        saved = owner.snapshot()
        with pytest.raises(HybridStateError):
            owner.evaluate(*data[:-1], data[-1] + np.float32(2))
        unchanged(saved, 1)
        valid_step()  # Invalid beta consumed no token; budget still remains.
        assert owner.position == 2
    elif case == "exhausted_limit":
        valid_step()
        valid_step()
        saved = owner.snapshot()
        for _ in range(2):
            with pytest.raises(HybridStateError, match="token bound"):
                owner.evaluate(*data)
            unchanged(saved, 3)
        with owner as entered:
            assert entered is owner
            unchanged(saved, 3)
            with pytest.raises(HybridStateError, match="token bound"):
                owner.evaluate(*data)
    else:
        snapshot = owner.snapshot()
        snapshot[...] = np.float32(123)
        np.testing.assert_array_equal(owner.snapshot().view(np.uint32), state.view(np.uint32))
        second = OwnedGatedDeltaRecurrence(1, 1, 2, 2, maximum_tokens=3)
        second_workspace = second._workspace
        other_roots = (second._state, second_workspace.q, second_workspace.k,
                       second_workspace.delta, second_workspace.outer)
        for root in roots:
            for other in other_roots:
                assert root is not other and not np.shares_memory(root, other)
        second.evaluate(*data)
        second.close()
        valid_step()
        valid_step()
        unchanged(state, 3)
    owner.close()
    assert owner.state_bytes == owner.workspace_bytes == 0
    for root in roots:
        assert not np.any(root)
    for output, saved in outputs:
        np.testing.assert_array_equal(output.view(np.uint32), saved.view(np.uint32))
