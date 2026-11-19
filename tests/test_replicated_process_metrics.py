"""Aggregate barrier snapshots use the existing authenticated metrics route.

No native execution, checkpoint materialization, or external network is needed.
These process-lifetime counts are not sampled timing or request attribution.
"""

from types import SimpleNamespace

import httpx
import pytest

from pllm.runtime import replicated_worker as worker
from pllm.runtime.replicated_protocol import ROLES


COUNTERS = (
    "outer_advances", "peer_waves", "completed_peer_waves",
    "local_controls", "remote_controls",
)
CLIENT_KEY = "client-metrics-secret-12345678"


def make_app(monkeypatch, role, transport):
    source = SimpleNamespace(source_lock_digest="private-source-lock",
                             tokenizer_digest="private-tokenizer-digest")
    monkeypatch.setattr(worker, "admit_source", lambda _: source)
    monkeypatch.setattr(worker, "execution_policy", lambda _: {"peer_transport": transport})
    peers = {name: (f"http://127.0.0.1:{19000 + index}", f"outgoing-{name}-secret-12345678",
                    f"incoming-{name}-secret-12345678")
             for index, name in enumerate(ROLES) if name != role}
    experiment = SimpleNamespace(configuration_digest=lambda: "private-configuration")
    return worker.create_replicated_worker_app(experiment, role, CLIENT_KEY, peers), peers


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("transport", ["http", "streams"])
async def test_metrics_expose_only_fixed_aggregate_barrier_snapshot(monkeypatch, role, transport):
    app, peers = make_app(monkeypatch, role, transport)
    monkeypatch.setattr("pllm.runtime.benchmark_memory.process_memory",
                        lambda: {"lifetime_peak_rss_bytes": 1234})
    diagnostics = app.state.replicated_barrier_diagnostics
    # Unknown future state must never become public through dataclass/__dict__
    # serialization, even when its value happens to look like another count.
    diagnostics.request_id = "private-request-id"
    diagnostics.payload = "private-payload"
    diagnostics.future_counter = 99
    headers = {"authorization": f"Bearer {CLIENT_KEY}"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://test") as client:
        first = await client.get("/v1/replicated/metrics", headers=headers)
        assert first.status_code == 200
        before = first.json()
        assert before["barrier_diagnostics"] == dict.fromkeys(COUNTERS, 0)
        expected = dict(zip(COUNTERS, (4, 3, 2, 10, 20)))
        for name, count in expected.items():
            setattr(diagnostics, name, count)
        second = await client.get("/v1/replicated/metrics", headers=headers)
        repeated = await client.get("/v1/replicated/metrics", headers=headers)

    assert second.status_code == repeated.status_code == 200
    value = second.json()
    assert value["schema"] == "pllm.replicated_worker_process_metrics.v1"
    assert value["role"] == role
    assert type(value["cpu_ns"]) is int and value["cpu_ns"] >= 0
    assert value["peak_rss_bytes"] == 1234
    assert value["active_sessions"] == 0
    assert value["peer_counts"] == {"frames": 0, "controls": 0}
    assert value["peer_transport"] == (worker.TRANSPORT if transport == "streams" else "http-v1")
    assert value["barrier_diagnostics"] == repeated.json()["barrier_diagnostics"] == expected
    assert all(type(count) is int and count >= 0 for count in value["barrier_diagnostics"].values())
    assert before["barrier_diagnostics"] == dict.fromkeys(COUNTERS, 0)
    assert set(value) == {"schema", "role", "cpu_ns", "peak_rss_bytes", "active_sessions",
                          "peer_transport", "peer_counts", "barrier_diagnostics"}
    for secret in ("private-", CLIENT_KEY, *(key for peer in peers.values() for key in peer[1:])):
        assert secret not in second.text


@pytest.mark.asyncio
async def test_metrics_reject_missing_wrong_duplicate_and_peer_credentials(monkeypatch):
    app, peers = make_app(monkeypatch, ROLES[0], "http")

    def forbidden_memory_sample():
        raise AssertionError("unauthorized metrics must not acquire process samples")

    monkeypatch.setattr("pllm.runtime.benchmark_memory.process_memory", forbidden_memory_sample)
    headers = [[], [("authorization", "Bearer wrong-secret-12345678")],
               [("authorization", f"Bearer {CLIENT_KEY}")] * 2]
    headers.extend([("authorization", f"Bearer {key}")]
                   for peer in peers.values() for key in peer[1:])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://test") as client:
        for values in headers:
            response = await client.get("/v1/replicated/metrics", headers=values)
            assert response.status_code == 401
            assert response.content == b""


def test_barrier_counts_are_process_app_local(monkeypatch):
    first, _ = make_app(monkeypatch, ROLES[0], "http")
    second, _ = make_app(monkeypatch, ROLES[0], "http")
    first.state.replicated_barrier_diagnostics.outer_advances = 7
    assert second.state.replicated_barrier_diagnostics.outer_advances == 0
