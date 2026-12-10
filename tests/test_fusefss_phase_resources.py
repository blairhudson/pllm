import signal
from types import SimpleNamespace

import pytest

from examples.papers import fusefss_phase_resources as control
from pllm.runtime._retirement_observation import Observation, UNAVAILABLE, report


@pytest.mark.parametrize(("terminal_code", "graceful", "close_outcome", "dashboard_outcome", "accepted"), [
    (0, True, "completed", "completed", True),
    (0, False, "completed", "completed", False),
    (0, None, "completed", "completed", False),
    (-signal.SIGTERM, False, "completed", "completed", False),
    (-signal.SIGKILL, False, "completed", "completed", False),
    (7, False, "completed", "completed", False),
    (None, False, "completed", "completed", False),
    (0, True, "error", "completed", False),
    (0, True, "completed", "incomplete", False),
    (None, False, "unavailable", "incomplete", False),
])
def test_phase_resource_retirement_diagnostics(terminal_code, graceful, close_outcome, dashboard_outcome,
                                               accepted, capsys):
    roles = ("dealer", "worker_a", "worker_b")
    processes = {role: SimpleNamespace(pid=index) for index, role in enumerate(roles, start=1)}
    observation = Observation(roles, processes, {}, set())
    for role, process in processes.items():
        observation.record(id(process), terminal_code if role == "worker_b" else 0, "wait")
        witness = graceful if role == "worker_b" else True
        if witness is not None:
            observation.record_graceful(id(process), witness)
    snapshot = UNAVAILABLE if close_outcome == "unavailable" else observation.finish(close_outcome)
    sampler = SimpleNamespace(
        runtime=SimpleNamespace(owned_provider_retirement=report(snapshot, dashboard_outcome)),
        _report=lambda: {"samples": 3, "complete": True, "sampled_total_peak_rss_bytes": 512},
    )
    observations = dict(
        timings={"preparation_seconds": 0.5, "online_seconds": 1,
                 "online_seconds_by_holder": {"worker_a": 1, "worker_b": 0.75}},
        phases={"holder_online_envelope": 0, "final_disclosure": 1, "benchmark_settled": 2},
        rss={"holder_online_envelope": (2, 512)},
        receipts={"worker_a": {"records_read": 4, "records_written": 4,
                               "encrypted_file_bytes_written": 64}},
    )
    if accepted:
        control._report_and_check_retirement(sampler, roles, **observations)
    else:
        with pytest.raises(RuntimeError, match="missing clean ordinary provider retirement"):
            control._report_and_check_retirement(sampler, roles, **observations)
    output = capsys.readouterr().out
    assert "Ordinary provider retirement:" in output
    if close_outcome != "unavailable":
        assert f'"returncode": {terminal_code if terminal_code is not None else "null"}' in output
    else:
        assert '"available": false' in output
    assert '"preparation_seconds": 0.5' in output
    assert "RSS samples=2, peak_bytes=512" in output
    assert "Ordinary RSS through settlement: samples=3, complete=True, peak_bytes=512" in output
    assert '"encrypted_file_bytes_written": 64' in output


@pytest.mark.parametrize("arm", ["success", "late-reject"])
@pytest.mark.parametrize("graceful", [True, False])
def test_only_the_success_arm_with_complete_graceful_retirement_publishes(
        arm, graceful, tmp_path, monkeypatch):
    from pllm.runtime import benchmark_cli, benchmark_delegated, fss_transport, host_swap, process_usage
    from pllm.runtime.benchmark_resources import ProcessMemorySampler
    from pllm.runtime.fss_client import FssClient, _FssControlDiagnostics

    roles = fss_transport.ROLES
    processes = {role: SimpleNamespace(pid=index) for index, role in enumerate(roles, start=1)}
    observation = Observation(roles, processes, {}, set())
    for role, process in processes.items():
        observation.record(id(process), 0, "wait")
        observation.record_graceful(id(process), graceful or role != "worker_b")
    topology = SimpleNamespace(worker_process_metrics=lambda: {})
    runtime = SimpleNamespace(
        owned_provider_retirement=report(observation.finish("completed"), "completed"),
        _topology=topology,
        _memory_guard=SimpleNamespace(minimum_available_bytes=1, maximum_swap_growth_bytes=0),
    )
    sampler = SimpleNamespace(
        runtime=runtime, samples=1,
        _report=lambda: {"samples": 1, "complete": True, "sampled_total_peak_rss_bytes": 1},
    )
    timings = dict(preparation_seconds=1, online_seconds=1,
                   online_seconds_by_holder={role: 0.5 for role in fss_transport.HOLDERS})
    storage = dict(records_read=4, records_written=4, encrypted_file_bytes_written=64)
    monkeypatch.setattr(control, "checked_experiment", lambda *a, **kw: SimpleNamespace(
        with_params=lambda **_: SimpleNamespace(pipeline=SimpleNamespace(model=SimpleNamespace(source="fixture")))))
    monkeypatch.setattr(ProcessMemorySampler, "_sample", lambda *_: None)
    monkeypatch.setattr(benchmark_delegated, "fss_phase_timing", lambda *_: timings)
    monkeypatch.setattr(fss_transport, "_receipt", lambda *a, **kw: (None, None, storage))
    monkeypatch.setattr(_FssControlDiagnostics, "record_boundary", staticmethod(lambda *a: None))
    monkeypatch.setattr(_FssControlDiagnostics, "fail_boundary", classmethod(lambda *a: None))
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: dict(available_estimate_bytes=1, swapout_bytes=0))
    monkeypatch.setattr(host_swap, "validate_counter_identity", lambda *a: None)
    monkeypatch.setattr(process_usage, "provider_lifetime_usage", lambda *a, **kw: {})
    expected_report = {"result": "exact"}

    def execute(*_):
        _FssControlDiagnostics.record_boundary(None, "worker_a", "start", "entered")
        for holder in fss_transport.HOLDERS:
            fss_transport._receipt(None, holder)
        _FssControlDiagnostics.record_boundary(None, "client", "reconstruct", "entered")
        if arm == "late-reject":
            _FssControlDiagnostics.fail_boundary(None)
            raise benchmark_cli._LoopbackNumericRefusal("numeric domain rejected")
        return SimpleNamespace(selected=(0, 0))

    def run_loopback(**options):
        assert options["_local_graceful_stop"] is True
        ProcessMemorySampler._sample(sampler)
        try:
            FssClient._execute(None, None, options["prompt"]["ids"], options["max_output_tokens"], None)
        finally:
            options["progress"]("Stopping benchmark roles")
        return expected_report

    monkeypatch.setattr(FssClient, "_execute", execute)
    monkeypatch.setattr(benchmark_cli, "run_loopback_benchmark", run_loopback)
    if graceful:
        control.run(arm, tmp_path)
    else:
        with pytest.raises(RuntimeError, match="missing clean ordinary provider retirement"):
            control.run(arm, tmp_path)
    reports = list(tmp_path.glob("*.json"))
    if graceful and arm == "success":
        import json

        assert len(reports) == 1 and json.loads(reports[0].read_text()) == expected_report
    else:
        assert reports == []
