"""Pinned literal Qwen qualification; use the installed wheel and local cache."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_private_feedback_launcher_refuses_before_snapshot_or_child(tmp_path, monkeypatch):
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.metrics import benchmark_runner
    from pllm.runtime import fss_benchmark_audit

    class LaunchRefused(Exception):
        pass

    def refuse(*, launch):
        assert launch is True
        raise LaunchRefused

    def unexpected_snapshot():
        pytest.fail("snapshot accessed before the launch policy")

    def suite_runner(suite, *, output, _private_setup):
        assert suite.sampling.resource_policy == fss_benchmark_audit.trained_resource_policy()
        assert suite.sampling.processes == suite.sampling.repetitions == 1
        assert suite.sampling.warmups == 0
        assert suite.cases[0].target.to_spec()["parameters"]["local_dispatch"] is True
        return _private_setup(SimpleNamespace(scope=SimpleNamespace(observe=refuse)))

    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot", unexpected_snapshot)
    monkeypatch.setattr(benchmark_runner, "benchmark_suite", suite_runner)
    output = tmp_path / "report.json"
    with pytest.raises(LaunchRefused):
        benchmark_private_feedback(timeout=5400, output=output)
    assert not output.exists()


def test_private_feedback_ordinary_policy_refuses_before_setup(tmp_path, monkeypatch):
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.runtime import fss_benchmark_audit, host_swap
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    page = 16384
    available = (24 << 30) - page
    samples = []

    def snapshot():
        samples.append(available)
        return {
            "schema": "pllm.host_swap_observation.v1",
            "abi": host_swap.ABI, "counter_source": host_swap.COUNTER_SOURCE,
            "page_size_source": host_swap.PAGE_SOURCE, "free_source": host_swap.FREE_SOURCE,
            "available_estimate_source": fss_benchmark_audit.trained_resource_policy().availability_identity,
            "headroom_metric": "available_estimate_bytes", "page_bytes": page,
            "free_count_including_speculative": available // page, "inactive_count": 0,
            "speculative_count": 0, "free_bytes": available, "available_estimate_bytes": available,
            "physical_total_bytes": 32 << 30, "swap_used_bytes": 0,
            "swapout_pages": 0, "swapout_bytes": 0, "pageout_bytes_diagnostic": 0,
            "pressure": "normal",
        }

    def unexpected_snapshot():
        pytest.fail("pinned snapshot accessed despite ordinary launch refusal")

    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot", unexpected_snapshot)
    output = tmp_path / "report.json"
    with pytest.raises(ResourcePolicyViolation) as raised:
        benchmark_private_feedback(timeout=5400, output=output)
    assert isinstance(raised.value.__cause__, BenchmarkMemoryError)
    assert "phase=launch" in str(raised.value)
    assert f"available={available} bytes" in str(raised.value)
    assert f"required={24 << 30} bytes" in str(raised.value)
    assert samples and not output.exists()


def test_bf16_oracle_rounding_matches_scalar_contract():
    import numpy as np
    from examples.papers.fusefss_qwen_oracle import quantize_bf16, scalar_reference

    ref = scalar_reference()
    words = np.arange(1 << 16, dtype=np.uint16)
    exponent = (words >> 7) & 255
    words = words[exponent < 164]
    expected = [ref.ieee_q12("bf16", f"{word:04x}") for word in words]
    assert quantize_bf16(words.astype("<u2").tobytes()).tolist() == expected
    with pytest.raises(ValueError, match="invalid public Q12"):
        quantize_bf16(bytes.fromhex("807f"))


def test_exact_continuation_private_inputs_survive_owned_prompt_preflight():
    from examples.papers.fusefss import qwen_checked_tensor_private_feedback
    from pllm.metrics import BenchmarkTarget, Scenario
    from pllm.runtime.response_execution import preflight_response_inputs

    target = BenchmarkTarget.response(qwen_checked_tensor_private_feedback(),
        scenario=Scenario.cold(max_output_tokens=2), backend="native", local_dispatch=True)
    parameters = target.to_spec()["parameters"]
    supplied = [17, 19]
    owned = preflight_response_inputs(parameters, {
        "prompt": {"kind": "token_ids", "ids": [9707]}, "fss_expected_ids": supplied})
    supplied[:] = [20, 21]
    assert owned["fss_expected_ids"] == (17, 19)
    assert preflight_response_inputs(parameters, owned)["fss_expected_ids"] == (17, 19)
    with pytest.raises(ValueError, match="invalid exact FuseFSS benchmark IDs"):
        preflight_response_inputs(parameters, {**owned, "fss_expected_ids": [17, False]})


@pytest.mark.parametrize("selected,records", [
    ((2, 4), (10_986_674, 10_986_674)),
    ((1, 4), (10_986_674, 10_986_674)),
    ((1, 2), (10_986_674, 10_986_673)),
])
def test_exact_continuation_rejects_either_selection_or_incomplete_tape(selected, records):
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import ExactContinuation, SNAPSHOT_PINS
    from pllm.runtime.fss_transport import FssResult

    exact = ExactContinuation((1, 2))
    source = SimpleNamespace(snapshot_pins=SNAPSHOT_PINS.copy())
    with pytest.raises(ProtocolError, match="acceptance failed"):
        exact.check(FssResult(selected, records), source, (9707,), 2)
    assert not exact.passed


def test_exact_continuation_requires_both_holders_retired():
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import ExactContinuation, SNAPSHOT_PINS, TAPE_RECORDS
    from pllm.runtime.fss_transport import FssResult

    exact = ExactContinuation((1, 2))
    source = SimpleNamespace(snapshot_pins=SNAPSHOT_PINS.copy())
    exact.check(FssResult((1, 2), TAPE_RECORDS), source, (9707,), 2)
    owners = [{"roles": [role], "state": "retired"} for role in ("dealer", "worker_a", "worker_b")]
    report = {
        "owned_provider_retirement": {
            "owners": owners, "observation_complete": True, "topology_close_outcome": "completed",
        },
        "runtime_contract": {
            "completed_program_geometry": {"input_tokens": 1, "output_tokens": 2}, "kv_reuse": False,
        },
    }
    exact.require_retirement(report)
    owners[-1]["state"] = "unknown"
    with pytest.raises(ProtocolError, match="retirement failed"):
        exact.require_retirement(report)


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_FSS_QWEN_PRIVATE_FEEDBACK") != "1",
                    reason="opt in to full installed-wheel pinned FuseFSS 1+2")
def test_pinned_qwen_private_feedback():
    import pllm
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.metrics import BenchmarkRun

    root = Path(__file__).resolve().parents[1]
    assert not Path(pllm.__file__).resolve().is_relative_to(root / "python")
    output = Path(os.environ["PLLM_FSS_QWEN_REPORT"])
    assert output.parent.is_dir() and not output.exists()
    run = benchmark_private_feedback(timeout=5400, output=output)
    assert BenchmarkRun.load(output).digest == run.digest
    document = run.to_dict()
    assert document["complete"]
    row, = document["results"]
    assert row["status"] == "completed"
    assert row["oracle"] == {"kind": "fss_exact_selection", "outcome": "passed", "checked_values": 2}
    assert row["details"]["fss_exact_continuation"] == {
        "tape_records_consumed": {"worker_a": 10_986_674, "worker_b": 10_986_674},
        "selection_prefix_rows": [1, 2],
        "retired_roles": ["dealer", "worker_a", "worker_b"],
    }
