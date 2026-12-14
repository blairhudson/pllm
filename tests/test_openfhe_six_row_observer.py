from copy import deepcopy
from base64 import urlsafe_b64encode
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as candidate
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer
from pllm.runtime import benchmark_resources, host_swap
from pllm.runtime.benchmark_resources import ExecutionResourceScope
from test_ckks_backend import _refresh_observation


def _result():
    head = {"centered_scores": (-1., 1.), "denominators": [(0.1, 0.2)] * 3}
    return {
        "status": "deterministic-slack", "tower_path": observer.PROFILE, "bootstrap": False,
        "special_towers": 20, "scale_bits": 42, "sha256": "private", "resource_policy": "private",
        "scaled_energy": [(0.6, 0.7)] * 6,
        "phases": [{"prefix": p, "rows": r, "rms_coordinate": (-0.5, 0.5),
                    "heads": [deepcopy(head), deepcopy(head)]} for p, r in observer.PHASES],
        "rows": [{"position": p, "l2_lower": 0., "l2_upper": 1e-6, "remaining_slack": 0.0009}
                 for p in range(6)],
    }


def test_report_projection_and_parent_schema_reject_private_or_malformed_result():
    report = _result()
    projected = observer._project(report)
    assert set(projected) == {"status", "scaled_energy", "phases", "l2", "slack_lower"}
    frame = observer._encode(projected)
    assert b"private" not in frame and b"position" not in frame and b"prefix" not in frame
    observer._validate_public(json.loads(frame))
    with pytest.raises(ValueError):
        observer._validate_public({**projected, "path": "/private"})
    with pytest.raises(ValueError):
        observer._validate_public({**projected, "phases": projected["phases"][:2]})
    report["rows"].reverse()
    with pytest.raises(ValueError):
        observer._project(report)


@pytest.mark.parametrize(("status", "fields"), [
    ("input-energy-refusal", {"positions": [0], "scaled_energy": [(0.3, 0.4)] + [(0.6, 0.7)] * 5}),
    ("rms-coordinate-unresolved", {"phase": 1, "coordinate": (-0.5, 1.1)}),
    ("centered-range-refusal", {"phase": 2, "head": 1, "scaled_centered": (-10., 2.)}),
    ("denominator-unresolved", {"phase": 2, "head": 1, "denominator_bounds": [(0.1, 0.2), (-0.1, 0.2)]}),
])
def test_early_and_late_refusals_have_no_partial_results(status, fields):
    report = {**_result(), **fields, "status": status}
    assert observer._project(report) == {"status": status}
    if "phase" in report:
        report["phase"] = 3
    else:
        report["positions"] = [0, 0]
    with pytest.raises(ValueError):
        observer._project(report)


def test_rows_distinguish_threshold_equality_and_overlap():
    report = _result()
    report["rows"][0].update(l2_lower=0.001, l2_upper=0.001, remaining_slack=-1e-19)
    report["status"] = "deterministic-deficit"
    assert observer._project(report)["status"] == "deterministic-deficit"
    report["rows"][0].update(l2_lower=np.nextafter(0.001, 0.).item())
    report["status"] = "deficit-unresolved"
    assert observer._project(report)["status"] == "deficit-unresolved"
    report["rows"][0]["remaining_slack"] = float("nan")
    with pytest.raises(ValueError):
        observer._project(report)


def test_six_wide_l2_intervals_cannot_publish_positive_slack():
    report = _result()
    projected = observer._project(report)
    projected["l2"] = [[0, 1]] * 6
    assert projected["slack_lower"] == [0.0009] * 6
    with pytest.raises(ValueError, match="invalid six-row observer result"):
        observer._validate_public(projected)
    for row in report["rows"]:
        row["l2_upper"] = 1
    with pytest.raises(ValueError, match="invalid six-row observer result"):
        observer._project(report)


def test_slack_between_exact_and_exposed_upper_is_rounded_down():
    hi = 1 / 1024
    cap = observer.RADIUS - Fraction(hi)
    exact_upper = (Fraction(hi) + Fraction(math.nextafter(hi, 0))) / 2
    private_slack = float(observer.RADIUS - exact_upper)
    if Fraction(private_slack) > observer.RADIUS - exact_upper:
        private_slack = math.nextafter(private_slack, 0)
    assert Fraction(private_slack) > cap
    report = _result()
    report["rows"][0].update(l2_upper=hi, remaining_slack=private_slack)
    projected = observer._project(report)
    slack = projected["slack_lower"][0]
    assert Fraction(slack) <= cap < Fraction(math.nextafter(slack, math.inf))
    projected["slack_lower"][0] = math.nextafter(slack, math.inf)
    with pytest.raises(ValueError, match="invalid six-row observer result"):
        observer._validate_public(projected)


def test_slack_loses_positive_status_when_exposed_upper_crosses_radius():
    hi = float(observer.RADIUS)
    predecessor = Fraction(math.nextafter(hi, 0))
    assert predecessor < observer.RADIUS < Fraction(hi)
    report = _result()
    report["rows"][0].update(l2_upper=hi, remaining_slack=float((observer.RADIUS - predecessor) / 2))
    projected = observer._project(report)
    assert projected["status"] == "deficit-unresolved"
    slack = projected["slack_lower"][0]
    cap = observer.RADIUS - Fraction(hi)
    assert Fraction(slack) <= cap < Fraction(math.nextafter(slack, math.inf))


@pytest.mark.parametrize("bad_slack", [0, -0.5, None, False])
def test_unresolved_row_requires_a_conservative_signed_bound(bad_slack):
    report = _result()
    report["status"] = "deficit-unresolved"
    report["rows"][0].update(l2_upper=1, remaining_slack=-0.999)
    projected = observer._project(report)
    assert projected["status"] == "deficit-unresolved"
    assert Fraction(projected["slack_lower"][0]) <= observer.RADIUS - 1
    projected["slack_lower"][0] = bad_slack
    with pytest.raises(ValueError, match="invalid six-row observer result"):
        observer._validate_public(projected)


@pytest.mark.parametrize("operation", ["serialize_candidate", "discriminate", "reader", "unknown"])
def test_only_exact_candidate_coefficient_refusals_are_publishable(monkeypatch, operation):
    resources = Mock()
    issued = observer._generated_operands(candidate, np, 642)
    issue = Mock(return_value=issued)
    fault = ValueError("fixed-tail Q54 QKV bias coefficient outside profile")
    if operation == "reader":
        issue.side_effect = fault
    elif operation == "unknown":
        monkeypatch.setattr(candidate, "serialize_candidate", Mock(side_effect=ValueError("private")))
    else:
        monkeypatch.setattr(candidate, "serialize_candidate", Mock(return_value=b"wire"))
        monkeypatch.setattr(candidate, operation, Mock(side_effect=fault))

    if operation in ("reader", "unknown"):
        with pytest.raises(ValueError):
            observer._observe(resources, 1., issue, source, candidate)
    else:
        report = observer._observe(resources, 1., issue, source, candidate)
        assert report == {"status": "qkv-bias-coefficient-refusal"}
        assert resources.mock_calls[-2:] == [("check", (), {}), ("remaining", (1.,), {})]
    issue.assert_called_once_with()


def test_source_mutation_after_issuance_fails_before_candidate(monkeypatch):
    issued = observer._generated_operands(candidate, np, 642)
    digest = source.descriptor_operand_digest

    def mutate(staged):
        frozen = digest(staged)
        staged[3][0, 0] += 1
        return frozen

    monkeypatch.setattr(source, "descriptor_operand_digest", mutate)
    serialize = Mock(side_effect=AssertionError("candidate must be unreachable"))
    monkeypatch.setattr(candidate, "serialize_candidate", serialize)
    with pytest.raises(ValueError, match="operand digest differs"):
        observer._observe(Mock(), 1., lambda: issued, source, candidate)
    serialize.assert_not_called()


def test_six_row_cpu_quote_keeps_shared_reserve_cache_and_measured_peak_margin():
    base = continuation.trained_continuation_quote(live=False)
    assert observer._quote(continuation, 0) == observer._quote(continuation, 123) == base
    peak = 6 * observer.GIB
    quote = observer._quote(continuation, peak)
    assert quote["rss_basis_bytes"] == peak
    assert quote["estimated_peak_bytes"] == (peak + (32 << 20)) * 5 // 4
    assert quote["checkpoint_cache_bytes"] == continuation.CHECKPOINT_BYTES + continuation.CHECKPOINT_CONFIG_LIMIT
    assert quote["host_reserve_bytes"] == observer.GIB
    assert quote["launch_available_bytes"] == (quote["host_reserve_bytes"] + quote["estimated_peak_bytes"]
                                              + quote["checkpoint_cache_bytes"])
    policy = continuation.ckks_resource_policy(quote)
    assert policy.launch_available_bytes == quote["launch_available_bytes"]
    assert policy.ongoing_available_bytes == observer.GIB
    assert (policy.aggregate_rss_bytes, policy.allowed_swap_growth_bytes, policy.interval_seconds) == (
        8 * observer.GIB, 0, 0.1,
    )


def _generated_args():
    return SimpleNamespace(root=None, interpreter=None, checkpoint=None, generated=True, binding_only=False,
                           generated_peak_bytes=None, fourfold_fit=False, delayed_clear=False, refined_attention=False,
                           refined_input_rms=False, rms_rescale=None, rms_envelope=False, qkv_envelope=False)


def _mock_generated_binding(monkeypatch, *, check_loaded=lambda: None):
    modules = {"numpy": np, "openfhe_ckks_continuation": continuation,
               "openfhe_fixed_tail_source": source, "openfhe_fixed_upstream": candidate,
               "openfhe_six_row_comparison": comparison, "benchmark_resources": benchmark_resources}
    monkeypatch.setattr(observer, "bind", lambda root, interpreter: (modules, check_loaded))
    monkeypatch.setattr(continuation, "_trained_weights", Mock(side_effect=AssertionError("no checkpoint I/O")))
    monkeypatch.setattr(continuation, "run_roles", Mock(side_effect=AssertionError("no native HE")))
    monkeypatch.setattr(observer.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=123))


def _generated_reports():
    complete = _result()
    complete["rows"][0]["l2_upper"] = 9.140600058213551e-8
    for row in complete["rows"][1:]:
        row["l2_upper"] = 8e-8
    early = {**_result(), "status": "input-energy-refusal", "positions": list(range(6)),
             "scaled_energy": [(0.3, 0.4)] * 6}
    return early, complete


def _delayed_pass():
    return {"status": observer.DELAYED_PASS, "checked_residual_rows": 6, "checked_terminal_slots": 24_576,
            "residual_l2_upper_max": 2e-10, "rms_row_relative_l2_max": 2e-8,
            "mlp_all_slot_abs_error_max": 1e-5}


_RMS_ENVELOPE = {
    "conditional_pre_gamma_e15": 1,
    "conditional_raw_gamma_e15": 315,
    "conditional_reset_gamma_e15": 2**63 - 1,
}
# Large estimates exercise diagnostic release even when they miss pilot limits.
_QKV_ENVELOPE = {
    "conditional_v_floor_e15": 1,
    "conditional_v_error_e15": 10**15,
    "conditional_kv_error_e15": 2**63 - 1,
    "clear_v_extent_e15": 10**15,
    "clear_kv_extent_e15": 10**15,
}


def _invalid_delayed_envelope_reports():
    base = _delayed_pass()
    valid = base | _RMS_ENVELOPE
    yield pytest.param(False, False, valid, id="rms-opted-out")
    for name in _RMS_ENVELOPE:
        yield pytest.param(True, False, {key: value for key, value in valid.items() if key != name},
                           id=f"missing-{name}")
    for value in (True, 1.0, "1", 0, -1, 2**63, None):
        yield pytest.param(True, False, valid | {"conditional_pre_gamma_e15": value}, id=f"invalid-rms-{value!r}")
    yield pytest.param(True, False, valid | {"private": 1}, id="rms-extra-field")
    refusal = {"status": "delayed-clear:rms-output-refusal"}
    yield pytest.param(True, False, refusal | _RMS_ENVELOPE, id="rms-refusal-extra")
    valid = valid | _QKV_ENVELOPE
    yield pytest.param(True, False, valid, id="qkv-opted-out")
    for name in _QKV_ENVELOPE:
        yield pytest.param(True, True, {key: value for key, value in valid.items() if key != name},
                           id=f"missing-{name}")
    for value in (True, 1.0, "1", 0, -1, 2**63, None):
        yield pytest.param(True, True, valid | {"conditional_v_floor_e15": value}, id=f"invalid-qkv-{value!r}")
    for name, value in (
        ("conditional_v_floor_e15", 10**15 + 1),
        ("conditional_kv_error_e15", 10**15 - 1),
        ("clear_kv_extent_e15", 10**15 - 1),
    ):
        yield pytest.param(True, True, valid | {name: value}, id=f"out-of-order-{name}")
    yield pytest.param(True, True, valid | {"private": [1]}, id="qkv-extra-field")
    yield pytest.param(True, True, refusal | _QKV_ENVELOPE, id="qkv-refusal-extra")


@pytest.fixture
def fake_delayed_worker(monkeypatch):
    _mock_generated_binding(monkeypatch)
    resources = Mock()
    monkeypatch.setattr(continuation, "supervise_ckks_control",
                        lambda measure, quote, *, stage_report, deadline: stage_report(measure(resources)))
    monkeypatch.setattr(source, "descriptor_operand_digest", Mock(return_value="a" * 64))
    compare = Mock()
    monkeypatch.setattr(comparison, "compare_delayed_clear", compare)
    args = _generated_args()
    args.delayed_clear = args.refined_attention = args.refined_input_rms = True
    return args, compare, resources


@pytest.mark.parametrize(("factor", "envelope", "qkv", "unchanged_metric"), [
    (None, False, False, None),
    (4, False, False, None),
    (4, True, False, None),
    (4, True, True, None),
    (4, True, False, "residual_l2_upper_max"),
    (4, True, True, "rms_row_relative_l2_max"),
])
def test_generated_rms_rescale_controls(monkeypatch, fake_delayed_worker, factor, envelope, qkv, unchanged_metric):
    args, compare, resources = fake_delayed_worker
    args.rms_rescale = factor
    args.rms_envelope = envelope
    args.qkv_envelope = qkv
    issue = Mock(side_effect=lambda *args: (np.zeros((6, 128), dtype=np.float32),))
    monkeypatch.setattr(observer, "_generated_operands", issue)
    attention = _delayed_pass()
    combined = attention | {"residual_l2_upper_max": 1e-10, "rms_row_relative_l2_max": 1e-8}
    if envelope:
        combined.update(_RMS_ENVELOPE)
    if qkv:
        combined.update(_QKV_ENVELOPE)
    if unchanged_metric is not None:
        combined[unchanged_metric] = attention[unchanged_metric]
    compare.side_effect = [ValueError("mixed generated RMS exceeds output bounds"), attention, combined]
    deadline = time.monotonic() + 5

    if unchanged_metric is None:
        assert json.loads(observer._run_worker(args, deadline)) == {"report": combined, "generated_peak_bytes": 123}
    else:
        with pytest.raises(observer._PhaseFailure) as failure:
            observer._run_worker(args, deadline)
        assert failure.value.code == observer._GeneratedAbort.COMBINED_CONTROL

    assert issue.call_args_list == [call(candidate, np, 643)] * 3
    work = {"check_work": resources.check}
    rescale = {} if factor is None else {"rms_rescale": 4}
    combined_options = {"refined": True, "refined_rms": True} | rescale
    if envelope:
        combined_options["rms_envelope"] = True
    if qkv:
        combined_options["qkv_envelope"] = True
    assert [invocation.kwargs for invocation in compare.call_args_list] == [
        work, work | {"refined": True}, work | combined_options,
    ]
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


@pytest.mark.parametrize(("factor", "envelope", "qkv"), [
    (None, False, False), (4, False, False), (4, True, False), (4, True, True),
])
def test_trained_rms_rescale_issues_once(monkeypatch, fake_delayed_worker, factor, envelope, qkv):
    args, compare, resources = fake_delayed_worker
    args.generated = False
    args.checkpoint = Path("/private")
    args.generated_peak_bytes = 123
    args.rms_rescale = factor
    args.rms_envelope = envelope
    args.qkv_envelope = qkv
    issued = (np.zeros((6, 128), dtype=np.float32),)
    issue = Mock(return_value=issued)
    monkeypatch.setattr(continuation, "_trained_weights", issue)
    generate = Mock(side_effect=AssertionError("no generated operands on the trained route"))
    monkeypatch.setattr(observer, "_generated_operands", generate)
    compare.return_value = _delayed_pass() | (_RMS_ENVELOPE if envelope else {})
    if qkv:
        compare.return_value.update(_QKV_ENVELOPE)

    assert json.loads(observer._run_worker(args, time.monotonic() + 5)) == compare.return_value
    issue.assert_called_once_with(args.checkpoint, resources)
    compare.assert_called_once()
    assert compare.call_args.args[0] is issued
    rescale = {} if factor is None else {"rms_rescale": 4}
    options = {"check_work": resources.check, "refined": True, "refined_rms": True} | rescale
    if envelope:
        options["rms_envelope"] = True
    if qkv:
        options["qkv_envelope"] = True
    assert compare.call_args.kwargs == options
    generate.assert_not_called()
    continuation.run_roles.assert_not_called()


@pytest.mark.parametrize(("envelope", "qkv", "report"), list(_invalid_delayed_envelope_reports()))
@pytest.mark.parametrize("stage", ["comparison", "publication"])
def test_worker_rejects_invalid_delayed_envelope(monkeypatch, fake_delayed_worker, envelope, qkv, report, stage):
    args, compare, resources = fake_delayed_worker
    args.generated = False
    args.checkpoint = Path("/private")
    args.generated_peak_bytes = 123
    args.rms_rescale = 4
    args.rms_envelope = envelope
    args.qkv_envelope = qkv
    issue = Mock(return_value=(np.zeros((6, 128), dtype=np.float32),))
    monkeypatch.setattr(continuation, "_trained_weights", issue)
    if stage == "publication":
        def replace_staged_report(measure, quote, *, stage_report, deadline):
            measure(resources)
            return stage_report(report)

        monkeypatch.setattr(continuation, "supervise_ckks_control", replace_staged_report)
        compare.return_value = _delayed_pass() | (_RMS_ENVELOPE if envelope else {})
        if qkv:
            compare.return_value.update(_QKV_ENVELOPE)
    else:
        compare.return_value = report

    with pytest.raises(ValueError, match="invalid six-row observer result"):
        observer._run_worker(args, time.monotonic() + 5)
    issue.assert_called_once()
    compare.assert_called_once()


@pytest.mark.parametrize("refined, refined_rms, factor", [
    (False, False, None), (True, False, None), (True, True, None), (True, True, 4),
])
def test_delayed_controls_and_single_checkpoint_issue(monkeypatch, refined, refined_rms, factor):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    args = _generated_args()
    args.delayed_clear = True
    args.refined_attention = refined
    args.refined_input_rms = refined_rms
    args.rms_rescale = factor
    frame = json.loads(observer._run_worker(args, time.monotonic() + 60))
    assert frame["generated_peak_bytes"] == 123
    assert frame["report"]["status"] == "delayed-clear-pass"
    assert frame["report"]["checked_terminal_slots"] == 24_576
    assert frame["report"]["checked_residual_rows"] == 6
    continuation._trained_weights.assert_not_called()

    issue = Mock(return_value=observer._generated_operands(candidate, np, 643))
    monkeypatch.setattr(continuation, "_trained_weights", issue)
    args.generated = False
    args.checkpoint = Path("/private")
    args.generated_peak_bytes = frame["generated_peak_bytes"]
    result = json.loads(observer._run_worker(args, time.monotonic() + 60))
    if refined:
        assert result == frame["report"]
        if refined_rms:
            # Rescaling changes the packed program, not the mathematical RMS.
            assert 1.6e-8 < result["rms_row_relative_l2_max"] < 1.8e-8
            assert result["residual_l2_upper_max"] < 2.2e-10
        else:
            assert 3.8e-8 < result["rms_row_relative_l2_max"] < 4e-8
    else:
        assert result == {"status": "delayed-clear:rms-output-refusal"}
    issue.assert_called_once()
    continuation.run_roles.assert_not_called()


@pytest.mark.parametrize("qkv", [False, True], ids=["rms-only", "rms-and-qkv"])
def test_generated_envelope_diagnostics_release_only_aggregates(monkeypatch, qkv):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    args = _generated_args()
    args.delayed_clear = args.refined_attention = args.refined_input_rms = True
    args.rms_rescale = 4
    args.rms_envelope = True
    args.qkv_envelope = qkv

    frame = json.loads(observer._run_worker(args, time.monotonic() + 60))

    assert set(frame) == {"report", "generated_peak_bytes"}
    assert frame["generated_peak_bytes"] == 123
    report = frame["report"]
    fields = _delayed_pass().keys() | _RMS_ENVELOPE.keys()
    if qkv:
        fields.update(_QKV_ENVELOPE)
    assert set(report) == fields
    assert report["status"] == observer.DELAYED_PASS
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


def test_refined_input_rms_requires_attention_improvement(monkeypatch):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    args = _generated_args()
    args.delayed_clear = args.refined_attention = args.refined_input_rms = True
    compare = comparison.compare_delayed_clear

    def ignore_refinement(*args, refined_rms=False, **kwargs):
        return compare(*args, **kwargs)

    monkeypatch.setattr(comparison, "compare_delayed_clear", ignore_refinement)
    with pytest.raises(ValueError, match="invalid six-row observer result") as failure:
        observer._run_worker(args, time.monotonic() + 60)
    assert observer.GENERATED_ABORTS[observer._generated_abort_code(failure.value)] == "combined-control"


@pytest.mark.parametrize(("reports", "category"), [
    ([{"status": observer.DELAYED_PASS}], "negative-control"),
    ([{"status": "delayed-clear:rms-output-refusal"}, ValueError("/private/mismatch")], "attention-control"),
    ([{"status": "delayed-clear:rms-output-refusal"}, {"status": observer.DELAYED_PASS},
      ValueError("/private/mismatch")], "combined-control"),
])
def test_generated_diagnoses_failed_control_without_reissue(monkeypatch, reports, category):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    args = _generated_args()
    args.delayed_clear = args.refined_attention = args.refined_input_rms = True
    observe = Mock(side_effect=reports)
    monkeypatch.setattr(observer, "_observe", observe)
    with pytest.raises(ValueError) as failure:
        observer._run_worker(args, time.monotonic() + 5)
    assert observer.GENERATED_ABORTS[observer._generated_abort_code(failure.value)] == category
    assert observe.call_count == len(reports)
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


def test_delayed_parity_failure_is_not_a_public_numeric_refusal():
    error = ValueError("Q54 delayed value changed semantic residual boxes")
    with pytest.raises(ValueError) as caught:
        observer._observe(Mock(), 30, lambda: candidate._generated_composition_operands()[0],
                          source, candidate, delayed=Mock(side_effect=error))
    assert caught.value is error


def test_refined_generated_semantic_screen_runs_real_coefficient_check(monkeypatch):
    from examples.benchmarks import openfhe_q54_coefficient_bounds as coefficients

    check = Mock(wraps=coefficients._check_delayed_fourfold_coefficients)
    monkeypatch.setattr(coefficients, "_check_delayed_fourfold_coefficients", check)
    result = observer._observe(
        Mock(), 30, lambda: observer._generated_operands(candidate, np, 643), source, candidate,
        delayed=lambda *args, **kwargs: comparison.compare_delayed_clear(
            *args, **kwargs, refined=True, refined_rms=True,
        ),
        semantic=True,
    )
    assert result["status"] == observer.DELAYED_PASS
    assert (result["checked_residual_rows"], result["checked_terminal_slots"]) == (6, 24_576)
    check.assert_called_once()


@pytest.mark.parametrize(("reason", "status"), [
    ("Q54 gate outside the fixed SiLU interval", "delayed-clear:semantic-domain-refusal"),
    ("Q54 Q2 terminal add ideal centered headroom exhausted", "delayed-clear:coefficient-headroom-refusal"),
    ("Q54 skip ideal encoding range exhausted", "delayed-clear:coefficient-headroom-refusal"),
    ("Q54 post-attention RMS coordinate outside fixed domain", None),
    ("combined Q54 semantic context cut order or coverage differs", None),
    ("invalid Q54 MLP wire prefix", None),
    ("Q54 alignment scalar outside rounding band", None),
])
def test_semantic_refusal_projection_is_exact_and_combined_only(reason, status):
    error = ValueError(reason)
    for semantic in (False, True):
        delayed = Mock(side_effect=error)
        args = (Mock(), 30, lambda: observer._generated_operands(candidate, np, 643), source, candidate)
        if semantic and status is not None:
            assert observer._observe(*args, delayed=delayed, semantic=True) == {"status": status}
        else:
            with pytest.raises(ValueError) as caught:
                observer._observe(*args, delayed=delayed, semantic=semantic)
            assert caught.value is error
        delayed.assert_called_once()


@pytest.mark.parametrize("status", ["deterministic-deficit", "deficit-unresolved", "centered-range-refusal"])
def test_delayed_only_refusal_aborts_after_ordinary_slack(monkeypatch, status):
    replay = candidate._replay_candidate

    def refuse_delayed(*args, **kwargs):
        if kwargs["delayed_value"]:
            return {"status": status}, ()
        return replay(*args, **kwargs)

    monkeypatch.setattr(candidate, "_replay_candidate", refuse_delayed)
    with pytest.raises(ValueError, match="delayed value replay status differs"):
        observer._observe(Mock(), 30, lambda: candidate._generated_composition_operands()[0],
                          source, candidate, delayed=comparison.compare_delayed_clear)


def test_fourfold_fit_controls_and_single_checkpoint_issue(monkeypatch):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    args = _generated_args()
    args.fourfold_fit = True
    frame = json.loads(observer._run_worker(args, time.monotonic() + 30))
    assert frame == {"report": {"status": "fourfold-coefficients-fit"}, "generated_peak_bytes": 123}
    continuation._trained_weights.assert_not_called()

    # Negative output plus one negative outlier in the last decode and
    # each MLP table. The serializer folds a factor of two into down.
    operands = observer._generated_operands(candidate, np, 643)
    operands[0][-1, 127] = np.nextafter(np.float32(-1 / 64), np.float32(-1))
    for table in operands[5][1:]:
        table[-1, -1] = np.nextafter(np.float32(-1 / 32), np.float32(-1))
    issue = Mock(return_value=operands)
    monkeypatch.setattr(continuation, "_trained_weights", issue)
    args.generated = False
    args.checkpoint = Path("/private")
    args.generated_peak_bytes = frame["generated_peak_bytes"]
    frame = json.loads(observer._run_worker(args, time.monotonic() + 30))
    assert frame == {"status": "fourfold-refusal:o,skip,up,folded-down"}
    issue.assert_called_once()
    continuation.run_roles.assert_not_called()


def test_fourfold_fit_inclusive_limits_and_independent_table_refusals():
    staged, _, _ = candidate._generated_composition_operands()
    staged[0][-1, 127] = -1 / 64
    staged[3][-1, -1] = -2**-14
    for table in staged[5][1:]:
        table[-1, -1] = -1 / 32

    def fit():
        binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES,
                                         source.descriptor_operand_digest(staged))
        plan = candidate._candidate(staged, binding, staged[0][:, :128].copy(),
                                    tail_profile=candidate.TailProfile.CONTINUATION_PRE64)
        return observer._fourfold_fit(candidate, plan)

    assert fit() == "fourfold-coefficients-fit"
    for name, table in zip(("o", "skip", "up", "folded-down"), (staged[3], staged[0], *staged[5][1:]), strict=True):
        before = table[-1, 127]
        table[-1, 127] = np.nextafter(before, np.float32(-1))
        assert fit() == f"fourfold-refusal:{name}"
        table[-1, 127] = before


@pytest.mark.parametrize("report", [
    {"status": "fourfold-refusal:skip,o"}, {"status": "fourfold-refusal:up,up"},
    {"status": "fourfold-refusal:o", "private": 1}, {"status": "deterministic-slack"},
])
def test_fourfold_fit_rejects_malformed_or_cross_mode_release(report):
    with pytest.raises(ValueError):
        observer._fit_report(report)
    with pytest.raises(ValueError):
        observer._validate_public({"status": "fourfold-coefficients-fit"})


def test_generated_v2_cpu_replay_under_mocked_host_and_peak(monkeypatch):
    if candidate._MANIFEST != b"pllm/ckks-fixed-upstream-clear/v2\0":
        pytest.skip("run against the pinned detached v2 source root")
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    discriminate = candidate.discriminate
    reports = []

    def record(staged, binding, skip, wire):
        assert wire.startswith(b"pllm/ckks-fixed-upstream-clear/v2\0")
        report = discriminate(staged, binding, skip, wire)
        reports.append(report)
        return report

    monkeypatch.setattr(candidate, "discriminate", record)
    frame = json.loads(observer._run_worker(_generated_args(), time.monotonic() + 30))
    assert reports[0]["positions"] == list(range(6))
    assert reports[0]["status"] == "input-energy-refusal"
    for report in reports:
        assert [(phase["input_norm"]["live_towers"], phase["attention"]["live_towers"])
                for phase in report["phases"]] == [(634, 402)] * 3
    assert frame["generated_peak_bytes"] == 123
    assert frame["report"]["status"] == "deterministic-slack"
    assert len(frame["report"]["slack_lower"]) == 6 and min(frame["report"]["slack_lower"]) > 0
    assert max(hi for lo, hi in frame["report"]["l2"]) == pytest.approx(9.140600058213551e-8, rel=0, abs=1e-14)
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


@pytest.mark.parametrize("over_limit", [0, 1])
def test_mocked_generated_peak_must_fit_trained_quote(monkeypatch, over_limit):
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(26))
    monkeypatch.setattr(observer, "_observe", Mock(side_effect=_generated_reports()))
    peak = 8 * observer.GIB * 4 // 5 - (32 << 20) + over_limit
    assert 0 < peak < 8 * observer.GIB
    monkeypatch.setattr(observer.resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=peak))
    if over_limit:
        with pytest.raises(ValueError) as failure:
            observer._run_worker(_generated_args(), time.monotonic() + 5)
        assert observer.GENERATED_ABORTS[observer._generated_abort_code(failure.value)] == "final-peak"
        assert failure.value.__cause__.args == ("refresh memory estimate exceeds the 8 GiB sampled RSS cap",)
    else:
        frame = json.loads(observer._run_worker(_generated_args(), time.monotonic() + 5))
        assert frame["generated_peak_bytes"] == peak
        assert observer._quote(continuation, peak)["estimated_peak_bytes"] == 8 * observer.GIB
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


def test_generated_diagnoses_final_loaded_check_before_peak(monkeypatch):
    loaded = Mock(side_effect=ImportError("/private/origin"))
    _mock_generated_binding(monkeypatch, check_loaded=loaded)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    monkeypatch.setattr(observer, "_observe", Mock(side_effect=_generated_reports()))
    peak = Mock()
    monkeypatch.setattr(observer.resource, "getrusage", peak)
    with pytest.raises(ValueError) as failure:
        observer._run_worker(_generated_args(), time.monotonic() + 5)
    assert observer.GENERATED_ABORTS[observer._generated_abort_code(failure.value)] == "final-loaded"
    loaded.assert_called_once()
    peak.assert_not_called()


def _invoke_parent(monkeypatch, root, *mode):
    monkeypatch.setattr(observer, "_runtime", lambda interpreter: None)
    monkeypatch.setattr(sys, "argv", ["observer", "--root", str(root),
                                     "--interpreter", sys.executable, *mode])
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        observer.main()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def test_parent_rejects_input_refinement_without_attention(tmp_path, monkeypatch, capsysbinary):
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--generated", "--delayed-clear", "--refined-input-rms")
    assert error.value.code == 2
    assert capsysbinary.readouterr() == (b"", b"six-row observer invocation refused\n")


_COMBINED_FLAGS = ("--delayed-clear", "--refined-attention", "--refined-input-rms")


@pytest.mark.parametrize("flags", [
    ("--rms-rescale", "4"),
    (*_COMBINED_FLAGS[1:], "--rms-rescale", "4"),
    (_COMBINED_FLAGS[0], _COMBINED_FLAGS[2], "--rms-rescale", "4"),
    (*_COMBINED_FLAGS[:2], "--rms-rescale", "4"),
    (*_COMBINED_FLAGS, "--rms-rescale"),
    (*_COMBINED_FLAGS, "--rms-rescale", "1"),
    (*_COMBINED_FLAGS, "--rms-rescale", "2"),
    (*_COMBINED_FLAGS, "--rms-rescale", "4.0"),
])
def test_parent_refuses_invalid_rms_rescale(tmp_path, monkeypatch, capsysbinary, flags):
    collect = Mock()
    monkeypatch.setattr(observer, "_collect", collect)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--generated", *flags)
    assert error.value.code == 2
    assert capsysbinary.readouterr() == (b"", b"six-row observer invocation refused\n")
    collect.assert_not_called()


@pytest.mark.parametrize("flags", [
    ("--generated", "--rms-envelope"),
    ("--generated", *_COMBINED_FLAGS, "--rms-envelope"),
    ("--generated", *_COMBINED_FLAGS, "--rms-rescale", "2", "--rms-envelope"),
    ("--generated", *_COMBINED_FLAGS[:2], "--rms-rescale", "4", "--rms-envelope"),
    ("--binding-only", *_COMBINED_FLAGS, "--rms-rescale", "4", "--rms-envelope"),
    ("--generated", *_COMBINED_FLAGS, "--rms-envelope", "--qkv-envelope"),
])
def test_parent_requires_combined_explicit_k4_for_rms_envelope(tmp_path, monkeypatch, capsysbinary, flags):
    collect = Mock()
    monkeypatch.setattr(observer, "_collect", collect)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, *flags)
    assert error.value.code == 2
    assert capsysbinary.readouterr() == (b"", b"six-row observer invocation refused\n")
    collect.assert_not_called()


def test_parent_requires_rms_envelope_for_qkv(tmp_path, monkeypatch, capsysbinary):
    collect = Mock()
    monkeypatch.setattr(observer, "_collect", collect)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--generated", *_COMBINED_FLAGS, "--rms-rescale", "4", "--qkv-envelope")
    assert error.value.code == 2
    assert capsysbinary.readouterr() == (b"", b"six-row observer invocation refused\n")
    collect.assert_not_called()


@pytest.mark.parametrize("generated", [False, True])
@pytest.mark.parametrize(("envelope", "qkv"), [(False, False), (True, False), (True, True)])
def test_parent_forwards_explicit_rms_rescale(tmp_path, monkeypatch, capsysbinary, generated, envelope, qkv):
    report = _delayed_pass() | (_RMS_ENVELOPE if envelope else {})
    if qkv:
        report.update(_QKV_ENVELOPE)
    frame = {"report": report, "generated_peak_bytes": 123} if generated else report
    collect = Mock(return_value=frame)
    monkeypatch.setattr(observer, "_collect", collect)
    mode = ("--generated",) if generated else ("--checkpoint", "/private", "--generated-peak-bytes", "123")
    flags = (*mode, *_COMBINED_FLAGS, "--rms-rescale", "4")
    if envelope:
        flags += ("--rms-envelope",)
    if qkv:
        flags += ("--qkv-envelope",)

    _invoke_parent(monkeypatch, tmp_path, *flags)

    collect.assert_called_once()
    assert collect.call_args.args[0][-len(flags):] == list(flags)
    stderr = b"generated worker peak RSS bytes: 123\n" if generated else b""
    assert capsysbinary.readouterr() == (observer._encode(report), stderr)


@pytest.mark.parametrize(("envelope", "qkv", "report"), list(_invalid_delayed_envelope_reports()))
@pytest.mark.parametrize("generated", [False, True])
def test_parent_rechecks_delayed_envelope(tmp_path, monkeypatch, capsysbinary, envelope, qkv, report, generated):
    frame = {"report": report, "generated_peak_bytes": 123} if generated else report
    monkeypatch.setattr(observer, "_collect", Mock(return_value=frame))
    mode = ("--generated",) if generated else ("--checkpoint", "/private", "--generated-peak-bytes", "123")
    flags = (*mode, *_COMBINED_FLAGS, "--rms-rescale", "4")
    if envelope:
        flags += ("--rms-envelope",)
    if qkv:
        flags += ("--qkv-envelope",)

    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, *flags)
    assert error.value.code == 1
    assert capsysbinary.readouterr() == (b"", b"six-row observer aborted; no authorized result\n")


@pytest.mark.parametrize("change", [
    {"checked_residual_rows": 5}, {"checked_terminal_slots": 24_576.0},
    {"residual_l2_upper_max": 0.001}, {"rms_row_relative_l2_max": math.nextafter(1e-7, math.inf)},
    {"mlp_all_slot_abs_error_max": math.nextafter(5e-5, math.inf)}, {"mlp_all_slot_abs_error_max": -1},
    {"residual_l2_upper_max": False}, {"rms_row_relative_l2_max": math.nan}, {"private": 1},
    {"status": "fourfold-coefficients-fit"}, {"status": "delayed-clear:rms-output-refusal"},
])
def test_parent_rechecks_delayed_coverage_and_bounds(tmp_path, monkeypatch, capsysbinary, change):
    report = {"status": "delayed-clear-pass", "checked_residual_rows": 6, "checked_terminal_slots": 24_576,
              "residual_l2_upper_max": math.nextafter(0.001, 0), "rms_row_relative_l2_max": 1e-7,
              "mlp_all_slot_abs_error_max": 5e-5}
    observer._delayed_report(report)
    monkeypatch.setattr(observer, "_collect", lambda *args: {"report": report | change, "generated_peak_bytes": 123})
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--generated", "--delayed-clear")
    assert error.value.code == 1
    assert capsysbinary.readouterr() == (b"", b"six-row observer aborted; no authorized result\n")


@pytest.mark.parametrize(("generated", "refined_rms", "extra", "envelope", "qkv"), [
    (False, True, False, False, False), (False, False, False, False, False),
    (False, True, True, False, False), (True, True, False, False, False),
    (False, True, False, True, False), (True, True, False, True, False),
    (False, True, False, True, True), (True, True, False, True, True),
])
def test_parent_semantic_refusal_never_qualifies_generated_peak(
    tmp_path, monkeypatch, capsysbinary, generated, refined_rms, extra, envelope, qkv,
):
    report = {"status": "delayed-clear:coefficient-headroom-refusal"}
    if extra:
        report["private"] = "Q2 terminal add"
    frame = {"report": report, "generated_peak_bytes": 123} if generated else report
    monkeypatch.setattr(observer, "_collect", Mock(return_value=frame))
    flags = ["--delayed-clear", "--refined-attention"]
    if refined_rms:
        flags.append("--refined-input-rms")
    if envelope:
        flags += ["--rms-rescale", "4", "--rms-envelope"]
    if qkv:
        flags.append("--qkv-envelope")
    flags += ["--generated"] if generated else ["--checkpoint", "/private", "--generated-peak-bytes", "123"]
    if not generated and refined_rms and not extra:
        _invoke_parent(monkeypatch, tmp_path, *flags)
        assert capsysbinary.readouterr() == (observer._encode(report), b"")
    else:
        with pytest.raises(SystemExit) as error:
            _invoke_parent(monkeypatch, tmp_path, *flags)
        assert error.value.code == 1
        assert capsysbinary.readouterr() == (b"", b"six-row observer aborted; no authorized result\n")
    observer._collect.assert_called_once()


@pytest.mark.parametrize("peak", [6838393241, 6838393242, 8 * observer.GIB])
def test_parent_revalidates_private_peak_before_any_release(tmp_path, monkeypatch, capsysbinary, peak):
    report = observer._project(_result())
    monkeypatch.setattr(observer, "_collect", lambda *args: {"report": report, "generated_peak_bytes": peak})
    if peak == 6838393241:
        _invoke_parent(monkeypatch, tmp_path, "--generated")
        assert capsysbinary.readouterr() == (
            observer._encode(report), b"generated worker peak RSS bytes: 6838393241\n",
        )
        assert observer._quote(continuation, peak)["estimated_peak_bytes"] == 8 * observer.GIB
    else:
        with pytest.raises(SystemExit) as error:
            _invoke_parent(monkeypatch, tmp_path, "--generated")
        assert error.value.code == 1
        assert capsysbinary.readouterr() == (b"", b"six-row observer aborted; no authorized result\n")


@pytest.mark.parametrize("fault", ["launch", "cancel", "timeout", "pressure", "swap", "memory", "retire", "join"])
def test_generated_worker_faults_never_return_staged_frame(monkeypatch, fault):
    _mock_generated_binding(monkeypatch)
    active = None
    start = ExecutionResourceScope.start
    join = ExecutionResourceScope._join_monitor

    def capture(scope):
        nonlocal active
        active = scope
        return start(scope)

    def snapshot():
        late = active.final_request >= 2
        return _refresh_observation(2 if fault == "launch" else 0 if late and fault == "memory" else 3,
                                    pressure="warning" if late and fault == "pressure" else "normal",
                                    swapout_pages=101 if late and fault == "swap" else 100)

    def failing_join(scope):
        join(scope)
        raise RuntimeError("injected error after physical monitor join")

    early, complete = _generated_reports()
    monkeypatch.setattr(candidate, "serialize_candidate", Mock(return_value=b"wire"))
    for error in (KeyboardInterrupt, TimeoutError):
        if fault == ("cancel" if error is KeyboardInterrupt else "timeout"):
            monkeypatch.setattr(candidate, "discriminate", Mock(side_effect=error))
            break
    else:
        monkeypatch.setattr(candidate, "discriminate", Mock(side_effect=[early, complete]))
    if fault == "retire":
        monkeypatch.setattr(ExecutionResourceScope, "_retire", Mock(side_effect=OSError("close refused")))
    elif fault == "join":
        monkeypatch.setattr(ExecutionResourceScope, "_join_monitor", failing_join)
    monkeypatch.setattr(ExecutionResourceScope, "start", capture)
    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    error = {"cancel": KeyboardInterrupt, "timeout": TimeoutError, "retire": OSError}.get(fault, RuntimeError)
    with pytest.raises(error) as failure:
        observer._run_worker(_generated_args(), time.monotonic() + 10)
    if fault in ("launch", "swap", "memory", "pressure"):
        category = "resource-headroom" if fault == "launch" else "resource-supervisor"
        assert observer.GENERATED_ABORTS[observer._generated_abort_code(failure.value)] == category
    if fault == "launch":
        candidate.discriminate.assert_not_called()
    else:
        assert active.monitor_exited and not active.finished


@pytest.mark.parametrize(("program", "error"), [
    ('print(\'{"status":"binding-verified"}\')', None),
    ('print(\'{"status":"binding-verified"}\'); raise SystemExit(1)', ValueError),
    ('print(\'{"status":"binding-verified"}\\n{}\')', ValueError),
    ('print("x" * 4097)', ValueError),
    ('print(\'{"status":"binding-verified","status":"binding-verified"}\')', ValueError),
    ('import signal; signal.alarm(5); signal.pause()', TimeoutError),
])
def test_parent_releases_only_one_bounded_frame_after_process_exit(program, error):
    command = [sys.executable, "-I", "-S", "-B", "-c", program]
    check = lambda: None
    if error is None:
        assert observer._collect(command, time.monotonic() + 5, check) == {"status": "binding-verified"}
    else:
        with pytest.raises(error):
            observer._collect(command, time.monotonic() + (0.2 if error is TimeoutError else 5), check)


@pytest.mark.parametrize(("failure", "expired", "code"), [
    (ImportError("/private/import"), False, 73),
    (ImportError("/private/import"), True, 1),
    (RuntimeError("/private/operation"), False, 75),
    (SystemExit(73), False, 1),
    (TimeoutError("/private/deadline"), False, 1),
    (KeyboardInterrupt(), False, 1),
])
@pytest.mark.parametrize("generated", [False, True])
def test_worker_only_encodes_generated_failures(monkeypatch, capsys, failure, expired, code, generated):
    monkeypatch.setattr(observer, "_runtime", Mock())
    monkeypatch.setattr(observer.os, "getsid", lambda _: os.getpid())
    monkeypatch.setattr(observer.stat, "S_ISFIFO", lambda _: True)
    monkeypatch.setattr(observer, "_run_worker", Mock(side_effect=failure))
    if expired:
        monkeypatch.setattr(observer, "_remaining", Mock(side_effect=[1, TimeoutError("/private/deadline")]))
    mode = "--generated" if generated else "--binding-only"
    monkeypatch.setattr(sys, "argv", ["observer", "--root", "/", "--interpreter", sys.executable, mode])
    with pytest.raises(SystemExit) as exit:
        observer.main(worker_deadline=time.monotonic() + 5)
    assert exit.value.code == (code if generated else 1)
    assert capsys.readouterr() == ("", "six-row observer aborted; no authorized result\n")
    observer._run_worker.assert_called_once()


@pytest.mark.parametrize(("mode", "program", "category"), [
    *(("--generated", f"raise SystemExit({code})", category) for code, category in observer.GENERATED_ABORTS.items()),
    ("--binding-only", "raise SystemExit(73)", None),
    ("--checkpoint", "raise SystemExit(73)", None),
    ("--generated", "raise SystemExit(82)", None),
    ("--generated", "print('/private/partial', end=''); raise SystemExit(73)", None),
    ("--generated", 'print("{}"); raise SystemExit(73)', None),
    ("--generated", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)", None),
])
def test_parent_emits_only_retired_empty_generated_exit_category(
    tmp_path, monkeypatch, capsys, mode, program, category,
):
    spawn = os.posix_spawn
    absent = Mock(wraps=observer._absent_group)
    monkeypatch.setattr(observer, "_absent_group", absent)
    monkeypatch.setattr(os, "posix_spawn", lambda executable, command, env, **kwargs: spawn(
        executable, [executable, "-I", "-S", "-B", "-c",
                     "import sys; print('/private/stderr', file=sys.stderr); " + program], env, **kwargs,
    ))
    flags = [mode, "/private/checkpoint", "--generated-peak-bytes", "123"] if mode == "--checkpoint" else [mode]
    with pytest.raises(SystemExit) as exit:
        _invoke_parent(monkeypatch, tmp_path, *flags)
    assert exit.value.code == 1
    detail = f"generated worker failure: {category}; " if category else ""
    assert capsys.readouterr() == ("", f"six-row observer aborted; {detail}no authorized result\n")
    absent.assert_called_once()


@pytest.mark.parametrize("fault", ["cancel", "deadline"])
def test_generated_exit_diagnosis_requires_current_acceptance(tmp_path, monkeypatch, capsys, fault):
    spawn = os.posix_spawn
    absent = observer._absent_group
    remaining = observer._remaining
    retired = False

    def probe(pid):
        nonlocal retired
        retired = absent(pid)
        if retired and fault == "cancel":
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return retired

    def deadline(end):
        if retired and fault == "deadline":
            raise TimeoutError("/private/clock")
        return remaining(end)

    monkeypatch.setattr(observer, "_absent_group", probe)
    monkeypatch.setattr(observer, "_remaining", deadline)
    monkeypatch.setattr(os, "posix_spawn", lambda executable, command, env, **kwargs: spawn(
        executable, [executable, "-I", "-S", "-B", "-c", "raise SystemExit(73)"], env, **kwargs,
    ))
    with pytest.raises(SystemExit) as exit:
        _invoke_parent(monkeypatch, tmp_path, "--generated")
    assert retired and exit.value.code == 1
    assert capsys.readouterr() == ("", "six-row observer aborted; no authorized result\n")


@pytest.mark.parametrize("program", ['print(\'{"status":"binding-verified"}\')', "raise SystemExit(73)"])
def test_parent_refuses_unretired_group(monkeypatch, program):
    absent = Mock(side_effect=[False, True])
    monkeypatch.setattr(observer, "_absent_group", absent)
    command = [sys.executable, "-I", "-S", "-B", "-c", program]
    with pytest.raises(ValueError):
        observer._collect(command, time.monotonic() + 5, lambda: None)
    assert absent.call_count == 2


def test_parent_closes_inherited_nonstandard_descriptors():
    read_fd, write_fd = os.pipe()
    try:
        os.set_inheritable(write_fd, True)
        program = (
            "import os\n"
            f"try: os.fstat({write_fd})\n"
            "except OSError: print('{\"status\":\"binding-verified\"}')\n"
        )
        command = [sys.executable, "-I", "-S", "-B", "-c", program]
        assert observer._collect(command, time.monotonic() + 5, lambda: None) == {"status": "binding-verified"}
    finally:
        os.close(read_fd)
        os.close(write_fd)


def _assert_reaped(pid, waitpid=os.waitpid):
    assert observer._absent_group(pid)
    with pytest.raises(ChildProcessError):
        waitpid(pid, os.WNOHANG)


@pytest.mark.parametrize("cancel_signal", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("fault", [None, "group-signal", "retirement-wait"])
def test_parent_cancellation_during_spawn_and_retirement_never_releases_or_leaks(
    tmp_path, monkeypatch, capsys, cancel_signal, fault,
):
    spawn = os.posix_spawn
    killpg = os.killpg
    waitpid = os.waitpid
    pid = None
    reaped = []
    attempts = []

    def interrupt_spawn(executable, command, env, **kwargs):
        nonlocal pid
        pid = spawn(sys.executable, [sys.executable, "-I", "-S", "-B", "-c",
                                     "import signal; signal.alarm(5); signal.pause()"], env, **kwargs)
        signal.raise_signal(cancel_signal)
        return pid

    def interrupt_kill(group, sig):
        if sig:
            assert group == pid and sig == signal.SIGKILL
            assert not reaped
            attempts.append("group-signal")
            if fault == "group-signal" and attempts.count("group-signal") == 1:
                raise OSError("injected failure before killpg")
        killpg(group, sig)

    def interrupt_wait(waited_pid, options):
        assert waited_pid == pid and options == os.WNOHANG
        signal.raise_signal(cancel_signal)
        attempts.append("retirement-wait")
        if fault == "retirement-wait" and attempts.count("retirement-wait") == 1:
            raise OSError("injected failure before retirement waitpid")
        waited, status = waitpid(waited_pid, options)
        if waited:
            reaped.append(os.waitstatus_to_exitcode(status))
        return waited, status

    monkeypatch.setattr(os, "posix_spawn", interrupt_spawn)
    monkeypatch.setattr(os, "killpg", interrupt_kill)
    monkeypatch.setattr(os, "waitpid", interrupt_wait)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--binding-only")
    assert error.value.code == 1
    assert capsys.readouterr() == ("", "six-row observer aborted; no authorized result\n")
    signal_attempts = 2 if fault == "group-signal" else 1
    assert attempts[:signal_attempts] == ["group-signal"] * signal_attempts
    assert attempts[signal_attempts:] == ["retirement-wait"] * attempts.count("retirement-wait")
    if fault == "retirement-wait":
        assert attempts.count("retirement-wait") >= 2
    assert reaped == [-signal.SIGKILL]
    _assert_reaped(pid)


def test_collect_keeps_first_error_after_retiring_worker_and_descendant(monkeypatch):
    spawn, killpg, waitpid = os.posix_spawn, os.killpg, os.waitpid
    leader = None
    first = OSError("injected collection wait failure")
    wait_attempts = 0
    signals = []
    program = (
        "import os, signal\n"
        "signal.alarm(5)\n"
        "if os.fork():\n"
        "    os.write(1, b'{\"status\":\"binding-verified\"}\\n')\n"
        "else:\n"
        "    signal.alarm(5)\n"
        "os.close(1)\n"
        "signal.pause()\n"
    )

    def track_spawn(*args, **kwargs):
        nonlocal leader
        leader = spawn(*args, **kwargs)
        return leader

    def track_wait(pid, options):
        nonlocal wait_attempts
        wait_attempts += 1
        if wait_attempts == 1:
            raise first
        return waitpid(pid, options)

    def track_signal(group, sig):
        if sig:
            assert group == leader and sig == signal.SIGKILL
            assert wait_attempts == 1
            signals.append(sig)
            if len(signals) == 1:
                raise OSError("injected group signal failure")
        killpg(group, sig)

    monkeypatch.setattr(os, "posix_spawn", track_spawn)
    monkeypatch.setattr(os, "waitpid", track_wait)
    monkeypatch.setattr(os, "killpg", track_signal)
    command = [sys.executable, "-I", "-S", "-B", "-c", program]
    with pytest.raises(OSError) as error:
        observer._collect(command, time.monotonic() + 5, lambda: None)
    assert error.value is first
    assert signals == [signal.SIGKILL, signal.SIGKILL]
    _assert_reaped(leader)


@pytest.mark.parametrize("fault", ["spawn", "parent-close", "wait", "probe"])
def test_parent_spawn_and_retirement_faults_fail_closed(tmp_path, monkeypatch, capsys, fault):
    spawn, close, waitpid, absent = os.posix_spawn, os.close, os.waitpid, observer._absent_group
    killpg = os.killpg
    pid = None
    write_fd = None
    reaped = []
    probed = []
    closed = []
    killed = []
    pipe = os.pipe

    def track_pipe():
        nonlocal write_fd
        read_fd, write_fd = pipe()
        return read_fd, write_fd

    def track_spawn(executable, command, env, **kwargs):
        nonlocal pid
        program = {
            "spawn": None, "parent-close": "import signal; signal.alarm(5); signal.pause()",
            "wait": "import os, signal; signal.alarm(5); os.close(1); signal.pause()",
            "probe": 'print(\'{"status":"binding-verified"}\')',
        }[fault]
        executable = sys.executable if program is not None else str(tmp_path / "missing")
        pid = spawn(executable, [executable, "-I", "-S", "-B", "-c", program or ""], env, **kwargs)
        return pid

    def track_close(fd):
        close(fd)
        closed.append(fd)
        if fault == "parent-close" and fd == write_fd:
            raise OSError("injected parent-side failure after OS spawn and close")

    def track_wait(waited_pid, options):
        if fault == "wait" and not reaped:
            reaped.append("fault")
            raise OSError("injected failure before waitpid")
        waited, status = waitpid(waited_pid, options)
        if waited:
            reaped.append(os.waitstatus_to_exitcode(status))
        return waited, status

    def track_probe(group):
        probed.append(group)
        if fault == "probe" and len(probed) == 1:
            raise PermissionError("injected unavailable group probe")
        return absent(group)

    def track_signal(group, sig):
        if sig:
            killed.append((group, sig))
        killpg(group, sig)

    monkeypatch.setattr(os, "pipe", track_pipe)
    monkeypatch.setattr(os, "posix_spawn", track_spawn)
    monkeypatch.setattr(os, "close", track_close)
    monkeypatch.setattr(os, "waitpid", track_wait)
    monkeypatch.setattr(os, "killpg", track_signal)
    monkeypatch.setattr(observer, "_absent_group", track_probe)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--binding-only")
    assert error.value.code == 1
    assert capsys.readouterr() == ("", "six-row observer aborted; no authorized result\n")
    assert len(closed) == 2
    assert killed == ([(pid, signal.SIGKILL)] if fault in ("parent-close", "wait") else [])
    if fault == "spawn":
        assert pid is None and not reaped and not probed
    else:
        assert reaped[-1] == (0 if fault == "probe" else -signal.SIGKILL)
        assert probed == [pid] * (2 if fault == "probe" else 1)
        monkeypatch.setattr(observer, "_absent_group", absent)
        _assert_reaped(pid)


@pytest.mark.parametrize("fault", ["group-signal", "retirement-wait", "lost-anchor", "group-probe"])
def test_parent_reports_unresolved_retirement_within_existing_budgets(tmp_path, monkeypatch, capsys, fault):
    clock = [0.]
    attempts = Mock()
    kill = attempts.kill
    wait = attempts.wait
    probe = attempts.probe
    kill.side_effect = PermissionError("signal refused") if fault == "group-signal" else None
    wait.side_effect = {
        "group-signal": None,
        "retirement-wait": OSError("wait failed"),
        "lost-anchor": ChildProcessError("no child"),
        "group-probe": None,
    }[fault]
    wait.return_value = (1234, 0) if fault == "group-probe" else (0, 0)
    probe.side_effect = PermissionError("probe failed") if fault == "group-probe" else None
    probe.return_value = False

    def cancel_spawn(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return 1234

    monkeypatch.setattr(observer.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(observer.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setattr(os, "posix_spawn", cancel_spawn)
    monkeypatch.setattr(os, "killpg", kill)
    monkeypatch.setattr(os, "waitpid", wait)
    monkeypatch.setattr(observer, "_absent_group", probe)
    with pytest.raises(SystemExit) as error:
        _invoke_parent(monkeypatch, tmp_path, "--binding-only")
    assert error.value.code == 1
    assert capsys.readouterr() == (
        "", "six-row observer aborted; worker retirement unresolved; no authorized result\n",
    )
    if fault == "group-signal":
        assert kill.call_count >= 50
    else:
        kill.assert_called_once_with(1234, signal.SIGKILL)
    if fault == "retirement-wait":
        assert wait.call_count >= 50
    else:
        wait.assert_called_once_with(1234, os.WNOHANG)
    assert probe.call_count >= 50
    names = [attempt[0] for attempt in attempts.mock_calls]
    assert names == ["kill"] * kill.call_count + ["wait"] * wait.call_count + ["probe"] * probe.call_count
    assert clock[0] == pytest.approx(5 if fault in ("lost-anchor", "group-probe") else 10)


def test_pinned_observer_mutation_refuses_before_import(tmp_path, monkeypatch):
    site = tmp_path / "site"
    installed = site / "pllm/_native.abi3.so"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"mutated observer")
    native = tmp_path / observer.NATIVE_PATH
    native.parent.mkdir(parents=True)
    native.symlink_to(installed)
    monkeypatch.setattr(observer, "_runtime", lambda interpreter: site)
    monkeypatch.setattr(observer, "_tracked_tree", lambda root: set())
    monkeypatch.setattr(observer, "MODULES", {})
    imported = Mock(side_effect=AssertionError("no load before observer digest check"))
    monkeypatch.setattr(observer.importlib, "import_module", imported)
    with pytest.raises(ValueError, match="runtime digest"):
        observer.bind(tmp_path, Path(sys.executable))
    imported.assert_not_called()


@pytest.mark.parametrize("name", [
    "benchmarks", "benchmarks.research", "benchmarks.research.rosetta_public_encoder", "benchmarks.other",
])
def test_preloaded_encoder_tree_refused_before_import(tmp_path, monkeypatch, name):
    site = tmp_path / "site"
    installed = site / "pllm/_native.abi3.so"
    installed.parent.mkdir(parents=True)
    installed.touch()
    native = tmp_path / observer.NATIVE_PATH
    native.parent.mkdir(parents=True)
    native.symlink_to(installed)
    monkeypatch.setattr(observer, "_runtime", lambda interpreter: site)
    monkeypatch.setattr(observer, "_tracked_tree", lambda root: set())
    monkeypatch.setattr(observer, "_pin", Mock())
    monkeypatch.setattr(observer, "MODULES", {})
    monkeypatch.setattr(observer, "WHEELS", {})
    monkeypatch.setattr(observer, "sys", SimpleNamespace(modules={name: None}))
    imported = Mock(side_effect=AssertionError("no load after preloaded module refusal"))
    monkeypatch.setattr(observer.importlib, "import_module", imported)
    with pytest.raises(ImportError, match="loaded before verification"):
        observer.bind(tmp_path, Path(sys.executable))
    imported.assert_not_called()


def test_encoder_chain_in_real_isolated_python(tmp_path):
    observer_path = Path(observer.__file__).resolve()
    repo = observer_path.parents[2]
    chain = (
        "benchmarks/__init__.py", "benchmarks/research/__init__.py",
        "benchmarks/research/rosetta_public_encoder.py",
    )
    for relative in chain:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / relative).read_bytes())
    unrelated = "benchmarks/research/other.py"
    (tmp_path / unrelated).write_text("raise AssertionError('unexpected code executed')\n")
    script = """
import importlib
from pathlib import Path
import runpy
import sys

assert sys.flags.isolated and sys.flags.no_site
root = Path(sys.argv[2])
search = sys.path.copy()
finder_type = runpy.run_path(sys.argv[1])['_BoundImports']
tracked = {root / path: root / path for path in sys.argv[3:]}
finder = finder_type(root, root / 'site', tracked)
finder.check_preloaded()
sys.meta_path.insert(0, finder)
from benchmarks.research.rosetta_public_encoder import binary64, half_away, mul_word, seek
assert binary64(1) == mul_word(1, 1) == half_away(1) == 1
assert sys.path == search
finder.check_loaded()
assert set(name for name in sys.modules if name.split('.')[0] == 'benchmarks') == {
    'benchmarks', 'benchmarks.research', 'benchmarks.research.rosetta_public_encoder',
}
try:
    importlib.import_module('benchmarks.research.other')
except ImportError as error:
    assert 'unexpected benchmarks import' in str(error)
else:
    raise AssertionError('unrelated tracked module loaded')
"""
    subprocess.run(
        [sys.executable, *observer.FLAGS, "-c", script, str(observer_path), str(tmp_path), *chain, unrelated],
        cwd="/", check=True, timeout=15,
    )


@pytest.mark.parametrize(("fault", "reason"), [
    ("untracked", "bound import origin differs"),
    ("foreign-origin", "bound encoder origin differs"),
    ("wrong-file", "loaded file differs"),
    ("unexpected-module", "unexpected benchmarks import"),
])
def test_encoder_origin_refusals(tmp_path, monkeypatch, fault, reason):
    name = "benchmarks.research.rosetta_public_encoder"
    parent = tmp_path / "benchmarks/research"
    parent.mkdir(parents=True)
    expected = parent / "rosetta_public_encoder.py"
    expected.touch()
    alternate = parent / "other.py"
    alternate.touch()
    finder = observer._BoundImports(tmp_path, tmp_path / "site", {alternate: alternate})
    with pytest.raises(ImportError, match=reason):
        if fault == "untracked":
            finder.find_spec(name, [str(parent)])
        else:
            finder.paths[expected] = expected
            spec = finder.find_spec(name, [str(parent)])
            loaded_file = spec.origin
            if fault == "foreign-origin":
                spec.origin = loaded_file = str(alternate)
            elif fault == "wrong-file":
                loaded_file = str(alternate)
            elif fault == "unexpected-module":
                name = "benchmarks.research.other"
            module = SimpleNamespace(__spec__=spec, __file__=loaded_file)
            monkeypatch.setattr(observer, "sys", SimpleNamespace(modules={name: module}))
            finder.check_loaded()


@pytest.mark.parametrize("extra", [b"ignored.pyc\0", b".venv/bin/python\0"])
def test_frozen_tree_rejects_ignored_extras(tmp_path, monkeypatch, extra):
    def git(command):
        tail = command[command.index("-C") + 2:]
        return {
            ("rev-parse", "--show-toplevel"): str(tmp_path).encode() + b"\n",
            ("rev-parse", "HEAD", "HEAD^{tree}"): f"{observer.COMMIT}\n{observer.TREE}\n".encode(),
            ("rev-parse", "--abbrev-ref", "HEAD"): b"HEAD\n",
            ("status", "--porcelain", "--untracked-files=no"): b"",
            ("ls-files", "--others", "-z"): observer.NATIVE_PATH.encode() + b"\0" + extra,
        }[tuple(tail)]

    monkeypatch.setattr(subprocess, "check_output", git)
    with pytest.raises(ValueError, match="sole observer link"):
        observer._tracked_tree(tmp_path)


def test_wheel_pin_rejects_changed_bytes_and_unrecorded_import(tmp_path):
    package = tmp_path / "test_pkg"
    package.mkdir()
    module = package / "__init__.py"
    module.write_bytes(b"valid")
    metadata = tmp_path / "test_pkg-1.dist-info"
    metadata.mkdir()
    record = metadata / "RECORD"
    digest = hashlib.sha256(b"valid").digest()
    rec = f"test_pkg/__init__.py,sha256={urlsafe_b64encode(digest).decode().rstrip('=')},5\n"
    record.write_text(rec)
    pin = hashlib.sha256(rec.encode()).hexdigest()
    args = (tmp_path, "test_pkg", "test_pkg-1", pin)
    assert observer._wheel_paths(*args) == {module}
    module.write_bytes(b"fault")
    with pytest.raises(ValueError, match="differs from RECORD"):
        observer._wheel_paths(*args)
    module.write_bytes(b"valid")
    (package / "extra.py").write_bytes(b"fault")
    with pytest.raises(ValueError, match="inventory differs"):
        observer._wheel_paths(*args)
