import signal
from types import SimpleNamespace

import pytest

from examples.papers.fusefss_phase_resources import _report_and_check_retirement
from pllm.runtime._retirement_observation import Observation, UNAVAILABLE, report


@pytest.mark.parametrize(("terminal_code", "close_outcome", "dashboard_outcome", "accepted"), [
    (0, "completed", "completed", True),
    (-signal.SIGTERM, "completed", "completed", False),
    (-signal.SIGKILL, "completed", "completed", False),
    (7, "completed", "completed", False),
    (None, "completed", "completed", False),
    (0, "error", "completed", False),
    (0, "completed", "incomplete", False),
    (None, "unavailable", "incomplete", False),
])
def test_phase_resource_retirement_diagnostics(terminal_code, close_outcome, dashboard_outcome,
                                               accepted, capsys):
    roles = ("dealer", "worker_a", "worker_b")
    processes = {role: SimpleNamespace(pid=index) for index, role in enumerate(roles, start=1)}
    observation = Observation(roles, processes, {}, set())
    for role, process in processes.items():
        observation.record(id(process), terminal_code if role == "worker_b" else 0, "wait")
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
        _report_and_check_retirement(sampler, roles, **observations)
    else:
        with pytest.raises(RuntimeError, match="missing clean ordinary provider retirement"):
            _report_and_check_retirement(sampler, roles, **observations)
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
