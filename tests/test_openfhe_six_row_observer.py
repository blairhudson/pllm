from copy import deepcopy
from base64 import urlsafe_b64encode
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as candidate
from examples.benchmarks import openfhe_six_row_observer as observer
from pllm.runtime import host_swap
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
    assert projected["slack_lower"][0] == 0
    assert projected["status"] == "deficit-unresolved"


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


def test_trained_quote_keeps_margin_cache_and_standing_floors():
    peak = 6 * observer.GIB
    quote = observer._quote(continuation, peak)
    assert quote["rss_basis_bytes"] == peak
    assert quote["estimated_peak_bytes"] == (peak + (32 << 20)) * 5 // 4
    assert quote["checkpoint_cache_bytes"] == continuation.CHECKPOINT_BYTES + continuation.CHECKPOINT_CONFIG_LIMIT
    assert quote["host_reserve_bytes"] == 16 * observer.GIB
    assert quote["launch_available_bytes"] == (quote["host_reserve_bytes"] + quote["estimated_peak_bytes"]
                                              + quote["checkpoint_cache_bytes"])
    assert observer._quote(continuation, 0)["launch_available_bytes"] == 24 * observer.GIB
    policy = continuation.ckks_resource_policy(quote)
    assert (policy.aggregate_rss_bytes, policy.allowed_swap_growth_bytes, policy.interval_seconds) == (
        8 * observer.GIB, 0, 0.1,
    )


def _generated_args():
    return SimpleNamespace(root=None, interpreter=None, checkpoint=None, generated=True, binding_only=False,
                           generated_peak_bytes=None)


def _mock_generated_binding(monkeypatch):
    modules = {"numpy": np, "openfhe_ckks_continuation": continuation,
               "openfhe_fixed_tail_source": source, "openfhe_fixed_upstream": candidate}
    monkeypatch.setattr(observer, "bind", lambda root, interpreter: (modules, lambda: None))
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


def test_generated_pinned_v2_cpu_replay_under_mocked_host_and_peak(monkeypatch):
    if candidate._MANIFEST != b"pllm/ckks-fixed-upstream-clear/v2\0":
        pytest.skip("run against the pinned detached v2 source root")
    assert hashlib.sha256(Path(candidate.__file__).read_bytes()).hexdigest() == observer.MODULES[candidate.__name__]
    _mock_generated_binding(monkeypatch)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(26))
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
        with pytest.raises(ValueError, match="refresh memory estimate exceeds the 8 GiB sampled RSS cap"):
            observer._run_worker(_generated_args(), time.monotonic() + 5)
    else:
        frame = json.loads(observer._run_worker(_generated_args(), time.monotonic() + 5))
        assert frame["generated_peak_bytes"] == peak
        assert observer._quote(continuation, peak)["estimated_peak_bytes"] == 8 * observer.GIB
    continuation._trained_weights.assert_not_called()
    continuation.run_roles.assert_not_called()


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
        return _refresh_observation(23 if fault == "launch" else 15 if late and fault == "memory" else 26,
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
    with pytest.raises(error):
        observer._run_worker(_generated_args(), time.monotonic() + 10)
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
    ('import signal; signal.pause()', TimeoutError),
])
def test_parent_releases_only_one_bounded_frame_after_process_exit(program, error):
    command = [sys.executable, "-I", "-S", "-B", "-c", program]
    check = lambda: None
    if error is None:
        assert observer._collect(command, time.monotonic() + 5, check) == {"status": "binding-verified"}
    else:
        with pytest.raises(error):
            observer._collect(command, time.monotonic() + (0.2 if error is TimeoutError else 5), check)


def test_parent_refuses_unretired_group(monkeypatch):
    absent = Mock(side_effect=[False, True, True])
    monkeypatch.setattr(observer, "_absent_group", absent)
    command = [sys.executable, "-I", "-S", "-B", "-c", 'print(\'{"status":"binding-verified"}\')']
    with pytest.raises(ValueError):
        observer._collect(command, time.monotonic() + 5, lambda: None)


@pytest.mark.parametrize("cancel_signal", [signal.SIGINT, signal.SIGTERM])
def test_parent_cancellation_during_spawn_and_retirement_never_releases_or_leaks(
    tmp_path, monkeypatch, capsys, cancel_signal,
):
    child = None
    popen = subprocess.Popen
    wait = popen.wait

    def spawn(command, **kwargs):
        nonlocal child
        child = popen([sys.executable, "-u", "-c",
                       'import signal; print(\'{"status":"binding-verified"}\'); signal.pause()'], **kwargs)
        assert select.select([child.stdout], [], [], 5)[0] == [child.stdout]
        signal.raise_signal(cancel_signal)
        return child

    def interrupt_wait(process, *, timeout):
        assert process is child
        signal.raise_signal(cancel_signal)
        return wait(process, timeout=timeout)

    monkeypatch.setattr(observer, "_runtime", lambda interpreter: None)
    monkeypatch.setattr(sys, "argv", ["observer", "--root", str(tmp_path),
                                      "--interpreter", sys.executable, "--binding-only"])
    monkeypatch.setattr(observer.subprocess, "Popen", spawn)
    monkeypatch.setattr(popen, "wait", interrupt_wait)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with pytest.raises(SystemExit) as error:
            observer.main()
        assert error.value.code == 1
        assert capsys.readouterr() == ("", "six-row observer aborted; no authorized result\n")
        assert child is not None and child.returncode == -signal.SIGKILL and child.stdout.closed
        assert observer._absent_group(child.pid)
        with pytest.raises(ChildProcessError):
            os.waitpid(child.pid, os.WNOHANG)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if child is not None and child.returncode is None:
            child.kill()
            wait(child, timeout=5)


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
