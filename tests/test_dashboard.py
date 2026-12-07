import asyncio
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from pllm._cli.app import build_parser
from pllm.runtime.dashboard import DashboardConfig, DashboardRuntime, OTelStore, _http_origin


def _resource_attribute(resource, key: str, value: str) -> None:
    attribute = resource.attributes.add()
    attribute.key = key
    attribute.value.string_value = value


def _integer_attribute(resource, key: str, value: int) -> None:
    attribute = resource.attributes.add()
    attribute.key = key
    attribute.value.int_value = value


def test_otel_store_aggregates_process_and_protocol_metrics() -> None:
    request = ExportMetricsServiceRequest()
    resource = request.resource_metrics.add()
    _resource_attribute(resource.resource, "service.name", "pllm-client")
    scope = resource.scope_metrics.add()

    cpu = scope.metrics.add()
    cpu.name = "process.cpu.utilization"
    cpu.gauge.data_points.add().as_double = 0.42
    memory = scope.metrics.add()
    memory.name = "process.memory.usage"
    memory.gauge.data_points.add().as_int = 64 * 1024 * 1024
    cpu_time = scope.metrics.add()
    cpu_time.name = "process.cpu.time"
    for kind, value in (("user", 8.5), ("system", 4.0)):
        point = cpu_time.sum.data_points.add()
        point.as_double = value
        _resource_attribute(point, "type", kind)
    traffic = scope.metrics.add()
    traffic.name = "pllm.protocol.bytes"
    point = traffic.sum.data_points.add()
    point.as_int = 4096
    _resource_attribute(point, "source", "client")
    _resource_attribute(point, "destination", "inference")
    _resource_attribute(point, "stage", "layers.0.self_attn.qkv_proj")

    store = OTelStore()
    store.ingest_metrics(request.SerializeToString())
    snapshot = store.snapshot()
    assert snapshot["services"]["pllm-client"]["cpu_percent"] == 42
    assert snapshot["services"]["pllm-client"]["cpu_seconds"] == 12.5
    assert snapshot["services"]["pllm-client"]["memory_bytes"] == 64 * 1024 * 1024
    assert snapshot["traffic"]["client->inference"] == 4096
    assert store.stage_body_snapshot() == {
        ("client", "inference", "layers.0.self_attn.qkv_proj"): 4096
    }


def test_otel_store_keeps_bounded_span_details() -> None:
    request = ExportTraceServiceRequest()
    resource = request.resource_spans.add()
    _resource_attribute(resource.resource, "service.name", "pllm-client")
    span = resource.scope_spans.add().spans.add()
    span.name = "pllm.prepared_linear"
    span.start_time_unix_nano = 1_000_000
    span.end_time_unix_nano = 3_500_000
    _resource_attribute(span, "pllm.stage", "layers.0.self_attn.qkv_proj")
    _integer_attribute(span, "pllm.client_inference.bytes", 4096)
    store = OTelStore()
    store.ingest_traces(request.SerializeToString())
    expected = {
        "service": "pllm-client",
        "name": "pllm.prepared_linear",
        "duration_ms": 2.5,
        "status": 0,
        "method": None,
        "route": None,
        "stage": "layers.0.self_attn.qkv_proj",
        "phase": "online",
        "flows": {"client_inference": 4096},
        "start": 0.001,
        "time": 0.0035,
    }
    snapshot = store.snapshot()
    assert snapshot["spans"][-1] == expected
    assert snapshot["protocol_spans"][-1] == {**expected, "sequence": 1}
    assert snapshot["protocol_cursor"] == 1
    assert store.snapshot(protocol_after=1)["protocol_spans"] == []
    cursor = store.start_protocol_window()
    assert cursor == 1
    assert store.snapshot()["protocol_truncated"] is True
    store.ingest_traces(request.SerializeToString())
    next_window = store.snapshot(protocol_after=cursor)
    assert next_window["protocol_truncated"] is False
    assert next_window["protocol_spans"] == [{**expected, "sequence": 2}]


def test_otel_store_reports_protocol_cursor_gaps() -> None:
    request = ExportTraceServiceRequest()
    resource = request.resource_spans.add()
    _resource_attribute(resource.resource, "service.name", "pllm-client")
    span = resource.scope_spans.add().spans.add()
    span.name = "pllm.prepared_linear"
    span.start_time_unix_nano = 1_000_000
    span.end_time_unix_nano = 2_000_000
    _integer_attribute(span, "pllm.client_inference.bytes", 1)
    store = OTelStore()
    store._protocol_spans = deque(maxlen=1)
    store.ingest_traces(request.SerializeToString())
    store.ingest_traces(request.SerializeToString())

    snapshot = store.snapshot(protocol_after=0)

    assert snapshot["protocol_truncated"] is True
    assert snapshot["protocol_oldest_sequence"] == 2


def test_dashboard_origin_formats_ipv6() -> None:
    assert _http_origin("::1", 8791) == "http://[::1]:8791"


@pytest.mark.parametrize("outcome", ["exception", "missing"])
def test_discovery_identity_optional_nondelegated(outcome) -> None:
    runtime = object.__new__(DashboardRuntime)
    runtime._delegated = False
    runtime.config = SimpleNamespace(model_id="model")
    calls = []

    def discover():
        calls.append("list")
        if outcome == "exception":
            raise OSError("optional discovery unavailable")
        return {"data": []}

    runtime._client = SimpleNamespace(models=SimpleNamespace(list=discover))
    assert runtime._discover_model_identity() == (None, None)
    assert calls == ["list"]


def test_otel_run_window_falls_back_to_local_client_process_samples() -> None:
    store = OTelStore()
    store.begin_run_window("run_missing")

    metrics = store.finish_run_window("run_missing")

    assert metrics["client"]["cpu_seconds"] is not None
    assert metrics["preparation"]["cpu_seconds"] is None
    assert metrics["inference"]["cpu_seconds"] is None


def test_dashboard_assets_are_packaged_beside_python_package() -> None:
    assets = Path(__file__).parents[1] / "python" / "pllm" / "dashboard"
    assert {path.name for path in assets.iterdir()} == {"app.js", "index.html", "style.css"}
    assert "LIVE NETWORK" in (assets / "index.html").read_text()
    script = (assets / "app.js").read_text()
    assert "renderSequence" in script
    assert "if (cpuMetric)" in script
    assert "slice(-6)" not in script
    assert 'flowRow("preparation", "inference"' in script
    assert 'max="512"' in (assets / "index.html").read_text()


def test_dashboard_defaults_to_real_qwen_and_keeps_tiny_explicit() -> None:
    parser = build_parser()
    default = parser.parse_args(["dev", "dashboard"])
    tiny = parser.parse_args(["dev", "dashboard", "--tiny"])
    assert default.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert default.tiny is False
    assert default.model_id is None
    assert tiny.tiny is True


@pytest.mark.parametrize("request_timeout", [300, 1200])
@pytest.mark.parametrize("composition", ["ordinary", "selected-fss"])
def test_dashboard_launches_internal_runtime_services(monkeypatch, request_timeout, composition, tmp_path) -> None:
    from pllm import Model, Experiment
    from pllm.runtime import benchmark_memory as memory
    monkeypatch.setattr(memory, "host_memory", lambda: memory.HostMemory(
        32 * memory.GiB, 24 * memory.GiB, 0, 100 * memory.GiB))
    admission = memory.benchmark_memory(Model.tiny())
    monkeypatch.setattr(memory, "benchmark_memory", lambda *_args, **_kwargs: admission)
    experiment = None
    if composition == "selected-fss":
        from pllm.profiles import resolve_runtime_composition
        from pllm.runtime import benchmark_delegated
        from test_fss_source import selected_experiment
        experiment = selected_experiment(tmp_path, rows=2, outputs=3)
        monkeypatch.setattr(Experiment, "resolve", lambda self: resolve_runtime_composition(self.pipeline))
        # Classification only: no source, qualification, live roles or benchmark.
        monkeypatch.setattr(memory, "execution_memory_admission", lambda *a, **k: admission)
        monkeypatch.setattr(benchmark_delegated, "inspect_runtime", lambda exp: ({}, {}))
    runtime = DashboardRuntime(
        DashboardConfig(
            host="127.0.0.1",
            port=7777,
            model_path="/tmp/model",
            model_id="model",
            default_max_output_tokens=3 if experiment is not None else 8,
            request_timeout_seconds=request_timeout,
            experiment=experiment,
        ),
        OTelStore(),
    )
    captured = {}

    class Topology:
        inference_url = "http://127.0.0.1:9101"
        preparation_url = "http://127.0.0.1:9102"
        requires_preparation = True
        statuses = (
            SimpleNamespace(role="inference", url=inference_url),
            SimpleNamespace(role="preparation", url=preparation_url),
        )

        def start(self):
            captured["started"] = True
            return self

        def close(self):
            captured["closed"] = True

        @staticmethod
        def client(**kwargs):
            captured["client"] = kwargs
            return SimpleNamespace()

    def roles(model, **kwargs):
        captured["model"] = model
        captured["roles"] = kwargs
        return Topology()

    async def stop_before_preparation(*_args, **_kwargs) -> None:
        raise RuntimeError("stop test startup")

    monkeypatch.setattr("pllm.runtime.dashboard.build_roles", roles)
    monkeypatch.setattr(runtime, "_background_call", stop_before_preparation)

    asyncio.run(runtime.start())

    assert captured["started"] is True
    if experiment is None:
        assert captured["model"].source == "/tmp/model"
        assert captured["model"].kind == "huggingface"
    else:
        assert captured["model"] is experiment
    assert captured["roles"]["model_id"] == "model"
    assert captured["roles"]["credential_prefix"] == "dash"
    assert captured["roles"]["startup_timeout"] == request_timeout
    if experiment is None:
        assert captured["client"]["prepared_inventory_rows"] == 64
        assert captured["client"]["timeout"] == request_timeout
    else:
        from pllm.runtime.fss_transport import timeout_limit
        assert captured["client"] == {"timeout": min(request_timeout, timeout_limit("decoder"))}
    runtime._memory_guard.close()
    runtime._temporary.cleanup()


def test_dashboard_snapshot_uses_cached_inventory_without_client_io() -> None:
    class Client:
        privacy_audit = None

        @staticmethod
        def prepared_inventory_status(_model: str) -> dict[str, object]:
            raise AssertionError("snapshot must not perform runtime I/O")

    runtime = object.__new__(DashboardRuntime)
    runtime._lock = threading.Lock()
    runtime._state = {
        "started_at": None,
        "first_token_at": None,
        "finished_at": None,
        "tokens": 0,
        "inventory": {"status": "unprepared", "capacity": 0, "available": 0},
    }
    runtime._topology = None
    runtime._client = Client()
    runtime.config = SimpleNamespace(model_id="model")
    runtime.store = OTelStore()
    runtime._inventory_burned_total = 3
    runtime._inventory_consumed_total = 5
    runtime._online_traffic_final = None
    runtime._online_traffic_baseline = {}
    runtime._preparation_online_cpu_final = None
    runtime._preparation_cpu_baseline = None
    runtime._preparation_online_operations = 0

    inventory = runtime.snapshot()["run"]["inventory"]
    assert inventory["burned"] == 3
    assert inventory["consumed"] == 5


def test_completed_dashboard_run_does_not_eagerly_refill(monkeypatch) -> None:
    class Client:
        privacy_audit = SimpleNamespace(preparation_attempts=0)

        def __init__(self) -> None:
            self.preprocess_calls = 0
            self.responses = SimpleNamespace(
                create=lambda **_kwargs: [
                    SimpleNamespace(type="response.output_text.delta", delta="token"),
                    SimpleNamespace(
                        type="response.completed",
                        response=SimpleNamespace(
                            usage=SimpleNamespace(input_tokens=1, output_tokens=1)
                        ),
                    ),
                ]
            )

        def preprocess(self, *_args, **_kwargs) -> None:
            self.preprocess_calls += 1

        @staticmethod
        def prepared_inventory_status(_model: str) -> dict[str, object]:
            return {
                "id": "inventory",
                "status": "ready",
                "capacity": 64,
                "available": 63,
                "reserved": 0,
                "burned": 0,
                "consumed": 1,
            }

    client = Client()
    runtime = object.__new__(DashboardRuntime)
    runtime._lock = threading.Lock()
    runtime._state = {
        "phase": "online",
        "text": "",
        "tokens": 0,
        "first_token_at": None,
        "finished_at": None,
    }
    runtime._client = client
    runtime._topology = SimpleNamespace(
        started=True,
        closed=False,
        requires_preparation=True,
        statuses=(SimpleNamespace(running=True),),
    )
    runtime.config = SimpleNamespace(model_id="model")
    runtime.store = SimpleNamespace(
        snapshot=lambda: {
            "traffic": {},
            "services": {"pllm-preparation": {"cpu_seconds": 0.0}},
        }
    )
    runtime._online_traffic_baseline = {}
    runtime._preparation_cpu_baseline = 0.0
    runtime._preparation_attempts_baseline = 0
    runtime._online_traffic_final = None
    runtime._preparation_online_cpu_final = None
    runtime._preparation_online_operations = 0
    monkeypatch.setattr("pllm.runtime.dashboard.time.sleep", lambda _seconds: None)

    runtime._run_chat("private prompt", 1)

    assert client.preprocess_calls == 0
    assert runtime._state["phase"] == "ready", runtime._state.get("error")
    assert runtime._state["inventory"]["available"] == 63


def test_incomplete_dashboard_stream_is_not_reported_as_success() -> None:
    runtime = DashboardRuntime(
        SimpleNamespace(model_id="model", model_path=None, default_max_output_tokens=8),
        OTelStore(),
    )
    runtime._client = SimpleNamespace(
        privacy_audit=None,
        prepared_inventory_status=lambda _model: {},
        responses=SimpleNamespace(
            create=lambda **_kwargs: [
                SimpleNamespace(type="response.output_text.delta", delta="partial")
            ]
        ),
    )

    runtime._run_chat("prompt", 1)

    assert runtime._state["phase"] == "error"
    assert "terminal response" in runtime._state["error"]


def _dashboard_run_pending_handoff():
    from pllm.runtime.dashboard import _RunJob

    runtime = DashboardRuntime(
        SimpleNamespace(model_id="model", model_path=None, default_max_output_tokens=8), OTelStore()
    )
    job = _RunJob(runtime, SimpleNamespace(run_id="run_test"), "prompt", 1)
    runtime._run_workers[job.capture.run_id] = job
    job.completion_phase = "releasing"
    return runtime, job


@pytest.mark.parametrize("failed", [False, True], ids=["success", "request-error"])
def test_dashboard_external_owner_takes_retired_request_on_server_thread(failed):
    from pllm.runtime.planned_client import _WorkerOutcome

    runtime, job = _dashboard_run_pending_handoff()
    error = ValueError("request failed") if failed else None
    job.completion_outcome = _WorkerOutcome(error=error)
    job.completion_release = _WorkerOutcome()

    async def drain():
        runtime._asgi_loop = asyncio.get_running_loop()
        runtime._asgi_thread = threading.get_ident()
        await runtime._complete_run_job(job, job.completion_outcome)
        assert job.retired.is_set()
        drained = await runtime._retire_lifecycle(take=False)
        assert drained.error is None
        assert runtime._run_workers[job.capture.run_id] is job
        assert runtime._run_outcomes[job.capture.run_id] is job.outcome

    asyncio.run(drain())
    assert runtime._asgi_loop.is_closed()
    assert runtime._take_lifecycle_outcome().error is error
    assert not runtime._run_workers and not runtime._run_outcomes
    assert runtime._take_lifecycle_outcome().error is None


@pytest.mark.parametrize(
    "guard, message",
    [("asgi", "cannot wait for a request on its event loop"),
     ("executor", "cannot nest a request wait in its executor")],
)
def test_dashboard_lifecycle_take_rejects_wait_when_request_handoff_is_blocked(guard, message):
    from pllm.runtime.planned_client import _WorkerOutcome

    runtime, job = _dashboard_run_pending_handoff()
    job.completion_outcome = _WorkerOutcome()
    job.completion_release = _WorkerOutcome(error=RuntimeError("request release failed"))
    asyncio.run(runtime._complete_run_job(job, job.completion_outcome))
    assert job.completion_phase == "blocked"
    assert not job.retired.is_set()
    if guard == "asgi":
        runtime._asgi_thread = threading.get_ident()
    else:
        runtime._request_context.active = True
    with pytest.raises(RuntimeError, match=message):
        runtime._take_lifecycle_outcome()
    assert runtime._run_workers[job.capture.run_id] is job
    assert runtime._run_outcomes[job.capture.run_id] is job.outcome


@pytest.mark.parametrize("outcome", ["completed", "error", "in_progress"])
def test_dashboard_retirement_reports_actual_topology_close_outcome(outcome):
    from pllm.runtime._retirement_observation import Observation

    runtime = DashboardRuntime(
        SimpleNamespace(model_id="model", model_path=None, default_max_output_tokens=8), OTelStore())
    process = SimpleNamespace(pid=7)
    observation = Observation(("worker_a",), {"worker_a": process}, {}, set())
    observation.record(id(process), 0, "wait")
    entered, release = threading.Event(), threading.Event()
    calls = []
    primary = RuntimeError("topology close failed")

    def close():
        calls.append("close")
        if outcome == "error":
            raise primary
        if outcome == "in_progress":
            entered.set()
            assert release.wait(2)

    topology = SimpleNamespace(close=close, _retirement_snapshot=observation.finish("completed"),
                               _retirement_close_error=outcome == "error")
    runtime._topology = topology
    assert runtime.owned_provider_retirement["dashboard_topology_close_outcome"] == "incomplete"

    async def exercise():
        task = asyncio.create_task(runtime.stop())
        try:
            if outcome == "in_progress":
                assert await asyncio.to_thread(entered.wait, 2)
                assert runtime._stop_started is True
                await runtime.stop()  # Started is not completed.
                assert runtime.owned_provider_retirement["dashboard_topology_close_outcome"] == "incomplete"
        finally:
            release.set()
            await task

    asyncio.run(exercise())  # Existing ordinary error swallow remains unchanged.
    assert calls == ["close"]
    value = runtime.owned_provider_retirement
    assert value["dashboard_topology_close_outcome"] == ("error" if outcome == "error" else "completed")
    assert value["topology_close_outcome"] == ("error" if outcome == "error" else "completed")
    asyncio.run(runtime.stop())
    assert calls == ["close"]
    runtime._topology = SimpleNamespace(_retirement_snapshot=topology._retirement_snapshot)
    assert runtime.owned_provider_retirement["dashboard_topology_close_outcome"] == "incomplete"
    # Simulated object-id reuse cannot borrow a different topology's close call.
    runtime._topology = SimpleNamespace(_retirement_snapshot=(b" " + topology._retirement_snapshot)[1:])
    runtime._topology_close_identity = id(runtime._topology)
    assert runtime.owned_provider_retirement["dashboard_topology_close_outcome"] == "incomplete"


@pytest.mark.parametrize("failure", ["snapshot", "serialization"])
def test_dashboard_retirement_diagnostic_failure_keeps_existing_close_and_guard(monkeypatch, failure):
    from pllm.runtime import _retirement_observation as retirement

    runtime = DashboardRuntime(
        SimpleNamespace(model_id="model", model_path=None, default_max_output_tokens=8), OTelStore())
    events = []
    process = SimpleNamespace(pid=7)
    observation = retirement.Observation(("worker_a",), {"worker_a": process}, {}, set())
    observation.record(id(process), 0, "wait")
    snapshot = observation.finish("completed")

    class Topology:
        def close(self):
            events.append("close")

        @property
        def _retirement_snapshot(self):
            if failure == "snapshot":
                raise MemoryError("snapshot transfer failed")
            return snapshot

    def fail(*args, **kwargs):
        raise MemoryError("report serialization failed")

    runtime._topology = Topology()
    runtime._memory_guard = SimpleNamespace(close=lambda: events.append("guard"))
    if failure == "serialization":
        monkeypatch.setattr(retirement, "_encoded", fail)
    asyncio.run(runtime.stop())
    assert events == ["close", "guard"]
    assert runtime.owned_provider_retirement["available"] is False


def test_dashboard_stop_does_not_wait_forever_for_client_close() -> None:
    release = threading.Event()
    runtime = DashboardRuntime(
        SimpleNamespace(model_id="model", model_path=None, default_max_output_tokens=8),
        OTelStore(),
    )
    runtime._CLIENT_CLOSE_TIMEOUT_SECONDS = 0.01
    runtime._BACKGROUND_JOIN_TIMEOUT_SECONDS = 0.01
    runtime._client = SimpleNamespace(close=lambda: release.wait())

    asyncio.run(asyncio.wait_for(runtime.stop(), timeout=0.5))

    threads = list(runtime._background_threads)
    assert threads and all(thread.daemon for thread in threads)
    release.set()
    for thread in threads:
        thread.join(timeout=0.5)
