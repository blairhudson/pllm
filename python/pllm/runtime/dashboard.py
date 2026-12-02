from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import secrets
import tempfile
import threading
import time
import webbrowser
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, cast
from urllib.parse import urlsplit

import httpx
import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
    ExportMetricsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from pllm.configuration import Model
from pllm.sources import TinyModel
from pllm.runtime.client import OpenAI, _sampling_temperature
from pllm.runtime.servers import LocalTopology, build_roles
from pllm.runtime.benchmark_history import (
    MAX_LIMIT,
    SCHEMA_VERSION,
    BenchmarkHistory,
)


_RUN_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


def _validate_request_temperature(value: float | None) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 2 or not math.isfinite(value):
        raise ValueError("temperature must be a finite number in [0, 2], not Boolean")
    return float(value)


def _sampling_choice(temperature: float | None) -> dict[str, Any]:
    requested = _validate_request_temperature(temperature)
    effective = _sampling_temperature({"temperature": requested})
    return {
        "requested_temperature": requested,
        "effective_temperature": effective,
        "mode": "greedy" if effective == 0 else "temperature",
        "top_p": None,
    }


def _validate_output_digest_capture(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("capture_output_digest must be Boolean")
    return value


def client_body_placement_snapshot(client: Any, model_id: str) -> dict[str, Any] | None:
    """Shared benchmark sample of public body storage; never a peak-RAM claim."""
    if client is None:
        return None
    core = client._core
    # Direct client execution owns body weights in its engine, outside this bundle sampler.
    if getattr(core, "_local_engine", None) is not None:
        return None
    with core._transformer_state_lock:
        state = core._transformer_states.get(model_id)
    if state is None:
        return None
    bundle = state.bundle
    stages = {
        key: stage for key, stage in bundle.stages.items()
        if stage.layer_index is not None and stage.op == "linear"
    }
    local = {key: stage for key, stage in stages.items() if stage.client_weight is not None}
    from .paged import PagedGEMM
    paged = {key: stage.client_weight for key, stage in local.items()
             if isinstance(stage.client_weight, PagedGEMM)}
    with bundle._local_lock:
        snapshots = set(bundle._local_matrices)
        metal_snapshots = dict(bundle._body_metal_matrices)
    local_macs = sum(stage.in_features * stage.out_features for stage in local.values())
    total_macs = sum(stage.in_features * stage.out_features for stage in stages.values())
    return {
        "schema": "pllm.client_body_placement.v1",
        "sample_boundary": "after-final-measured-response",
        "local_stage_count": len(local),
        "remote_stage_count": len(stages) - len(local),
        "client_body_i8_weight_bytes": sum(stage.client_weight.nbytes for key, stage in local.items() if key not in paged),
        "client_body_paged_weight_bytes": sum(matrix.weight_bytes for matrix in paged.values()),
        "client_body_paged_metadata_bytes": sum(matrix.metadata_bytes for matrix in paged.values()),
        "client_body_paged_transient_weight_bytes": max((matrix.transient_weight_bytes for matrix in paged.values()), default=0),
        "client_body_scale_bytes": sum(stage.client_weight_scales.nbytes for stage in local.values()),
        "native_body_i8_snapshot_bytes": sum(
            stage.client_weight.nbytes for key, stage in local.items() if key in snapshots and key not in paged
        ),
        "metal_body_i8_snapshot_bytes": sum(
            matrix.weight_bytes for key, matrix in metal_snapshots.items() if key in local
        ),
        "declared_body_linear_macs_per_row_client": local_macs,
        "declared_body_linear_macs_per_row_remote": total_macs - local_macs,
        "peak_client_memory_bytes": None,
    }


def _http_origin(host: str, port: int) -> str:
    rendered_host = f"[{host}]" if ":" in host else host
    return f"http://{rendered_host}:{port}"


def _attribute_value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    return getattr(value, kind) if kind else None


def _attributes(items: Any) -> dict[str, Any]:
    return {item.key: _attribute_value(item.value) for item in items}


def _point_value(point: Any) -> float:
    kind = point.WhichOneof("value")
    return float(getattr(point, kind)) if kind else 0.0


class OTelStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: dict[str, dict[tuple[str, tuple[tuple[str, str], ...]], float]] = (
            defaultdict(dict)
        )
        self._history: dict[str, deque[dict[str, float]]] = defaultdict(lambda: deque(maxlen=180))
        self._spans: deque[dict[str, Any]] = deque(maxlen=300)
        self._protocol_spans: deque[dict[str, Any]] = deque(maxlen=65_536)
        self._protocol_sequence = 0
        self._run_windows: dict[str, dict[str, Any]] = {}

    def _has_metric(self, service: str, name: str) -> bool:
        return any(metric_name == name for metric_name, _attrs in self._metrics.get(service, {}))

    def ingest_metrics(self, payload: bytes) -> None:
        message = ExportMetricsServiceRequest.FromString(payload)
        now = time.time()
        with self._lock:
            touched: set[str] = set()
            for resource_metrics in message.resource_metrics:
                resource = _attributes(resource_metrics.resource.attributes)
                service = str(resource.get("service.name", "unknown"))
                touched.add(service)
                for scope in resource_metrics.scope_metrics:
                    for metric in scope.metrics:
                        data_kind = metric.WhichOneof("data")
                        if not data_kind:
                            continue
                        data = getattr(metric, data_kind)
                        for point in data.data_points:
                            attrs = tuple(
                                sorted(
                                    (key, str(value))
                                    for key, value in _attributes(point.attributes).items()
                                )
                            )
                            if data_kind == "histogram":
                                value = float(point.sum)
                            else:
                                value = _point_value(point)
                            self._metrics[service][(metric.name, attrs)] = value
            for service in touched:
                values = self._service_values(service)
                if values["cpu_percent"] is not None and values["memory_bytes"] is not None:
                    self._history[service].append(
                        {
                            "time": now,
                            "cpu": values["cpu_percent"],
                            "memory": values["memory_bytes"],
                        }
                    )
                for window in self._run_windows.values():
                    memory = values["memory_bytes"]
                    if memory is not None:
                        peaks = window["rss_peaks"]
                        previous = peaks.get(service)
                        peaks[service] = memory if previous is None else max(previous, memory)

    def ingest_traces(self, payload: bytes) -> None:
        message = ExportTraceServiceRequest.FromString(payload)
        with self._lock:
            for resource_spans in message.resource_spans:
                resource = _attributes(resource_spans.resource.attributes)
                service = str(resource.get("service.name", "unknown"))
                for scope in resource_spans.scope_spans:
                    for span in scope.spans:
                        attrs = _attributes(span.attributes)
                        flow_bytes = {
                            key.removeprefix("pllm.").removesuffix(".bytes"): int(value)
                            for key, value in attrs.items()
                            if key.startswith("pllm.")
                            and key.endswith(".bytes")
                            and isinstance(value, int)
                        }
                        item = {
                            "service": service,
                            "name": span.name,
                            "duration_ms": max(
                                0.0, (span.end_time_unix_nano - span.start_time_unix_nano) / 1e6
                            ),
                            "status": int(span.status.code),
                            "method": attrs.get("http.request.method", attrs.get("http.method")),
                            "route": attrs.get("http.route", attrs.get("url.path")),
                            "stage": attrs.get("pllm.stage"),
                            "phase": attrs.get("pllm.phase", "online"),
                            "flows": flow_bytes,
                            "start": span.start_time_unix_nano / 1e9,
                            "time": span.end_time_unix_nano / 1e9,
                        }
                        self._spans.append(item)
                        if span.name == "pllm.prepared_linear":
                            self._protocol_sequence += 1
                            self._protocol_spans.append(
                                {**item, "sequence": self._protocol_sequence}
                            )

    def _sum_metric(self, service: str, name: str, **attributes: str) -> float:
        total = 0.0
        for (metric_name, attrs), value in self._metrics.get(service, {}).items():
            if metric_name != name:
                continue
            current = dict(attrs)
            if all(current.get(key) == expected for key, expected in attributes.items()):
                total += value
        return total

    def _service_values(self, service: str) -> dict[str, float | None]:
        return {
            "cpu_percent": self._sum_metric(service, "process.cpu.utilization") * 100.0
            if self._has_metric(service, "process.cpu.utilization")
            else None,
            "cpu_seconds": self._sum_metric(service, "process.cpu.time")
            if self._has_metric(service, "process.cpu.time")
            else None,
            "memory_bytes": self._sum_metric(service, "process.memory.usage")
            if self._has_metric(service, "process.memory.usage")
            else None,
            "virtual_memory_bytes": self._sum_metric(service, "process.memory.virtual")
            if self._has_metric(service, "process.memory.virtual")
            else None,
            "threads": self._sum_metric(service, "process.thread.count")
            if self._has_metric(service, "process.thread.count")
            else None,
        }

    def snapshot(self, protocol_after: int = 0) -> dict[str, Any]:
        with self._lock:
            names = {"pllm-client", "pllm-preparation", "pllm-inference"}
            names.update(
                service
                for service in self._metrics
                if service in {"pllm-worker_a", "pllm-worker_b"}
            )
            services = {
                name: {**self._service_values(name), "history": list(self._history.get(name, ()))}
                for name in sorted(names)
            }
            traffic: dict[str, float] = defaultdict(float)
            operations = 0.0
            for metrics in self._metrics.values():
                for (name, attrs), value in metrics.items():
                    labels = dict(attrs)
                    if name == "pllm.protocol.bytes":
                        traffic[
                            f"{labels.get('source', '?')}->{labels.get('destination', '?')}"
                        ] += value
                    elif name == "pllm.protocol.operations":
                        operations += value
            oldest_protocol_sequence = (
                int(self._protocol_spans[0]["sequence"])
                if self._protocol_spans
                else self._protocol_sequence + 1
            )
            return {
                "services": services,
                "traffic": dict(traffic),
                "operations": int(operations),
                "spans": list(self._spans)[-30:],
                "protocol_spans": [
                    span for span in self._protocol_spans if int(span["sequence"]) > protocol_after
                ],
                "protocol_cursor": self._protocol_sequence,
                "protocol_oldest_sequence": oldest_protocol_sequence,
                "protocol_truncated": protocol_after < oldest_protocol_sequence - 1,
            }

    def protocol_cursor(self) -> int:
        with self._lock:
            return self._protocol_sequence

    def stage_body_snapshot(
        self,
        *,
        client_local: dict[tuple[str, str, str], int] | None = None,
    ) -> dict[tuple[str, str, str], int]:
        """Cumulative, public-stage body counters; never archive protocol spans."""
        with self._lock:
            result: dict[tuple[str, str, str], int] = defaultdict(int)
            for service, metrics in self._metrics.items():
                if client_local is not None and service == "pllm-client":
                    continue
                for (name, attributes), value in metrics.items():
                    if name != "pllm.protocol.bytes":
                        continue
                    labels = dict(attributes)
                    source, destination, stage = (
                        labels.get("source"),
                        labels.get("destination"),
                        labels.get("stage"),
                    )
                    if source and destination and stage and value >= 0 and value.is_integer():
                        result[(source, destination, stage)] += int(value)
            if client_local is not None:
                for key, value in client_local.items():
                    result[key] += value
            return dict(result)

    def begin_run_window(
        self,
        run_id: str,
        *,
        roles: tuple[str, ...] = ("client", "preparation", "inference"),
    ) -> None:
        with self._lock:
            if run_id in self._run_windows:
                raise RuntimeError("OTel run window already exists")
            services = tuple(f"pllm-{role}" for role in roles)
            self._run_windows[run_id] = {
                "roles": {role: f"pllm-{role}" for role in roles},
                "cpu_baselines": {
                    service: self._service_values(service)["cpu_seconds"] for service in services
                },
                "rss_peaks": {
                    service: self._service_values(service)["memory_bytes"] for service in services
                },
                "local_cpu_baseline": time.process_time(),
            }

    def finish_run_window(self, run_id: str) -> dict[str, dict[str, float | int | None]]:
        with self._lock:
            window = self._run_windows.pop(run_id, None)
            if window is None:
                return {}
            result: dict[str, dict[str, float | int | None]] = {}
            for role, service in window["roles"].items():
                values = self._service_values(service)
                baseline_cpu = window["cpu_baselines"].get(service)
                current_cpu = values["cpu_seconds"]
                cpu_delta = (
                    max(0.0, current_cpu - baseline_cpu)
                    if current_cpu is not None and baseline_cpu is not None
                    else None
                )
                rss_values = [
                    value
                    for value in (window["rss_peaks"].get(service), values["memory_bytes"])
                    if value is not None
                ]
                if role == "client" and cpu_delta is None:
                    cpu_delta = max(0.0, time.process_time() - window["local_cpu_baseline"])
                result[role] = {
                    "cpu_seconds": cpu_delta,
                    "rss_peak_bytes": int(max(rss_values)) if rss_values else None,
                }
            return result


@dataclass(frozen=True)
class DashboardConfig:
    host: str
    port: int
    model_path: Path | str | None
    model_id: str
    default_max_output_tokens: int
    history_path: Path | str | None = None
    startup_inventory_rows: int | None = None
    defer_inventory_until_request: bool = False
    bundle_compression: str | None = None
    prefill_cache_mib: int = 0
    prefill_cache_mode: str = "exact"
    prefill_cache_bound_tokens: int | None = None
    experiment: Any | None = None
    otel_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    temperature: float | None = None
    capture_output_digest: bool = False
    docker: bool = False
    docker_image: str | None = None
    docker_network: Any = None
    wan: Any = None
    backend: str | None = None
    memory_budget_bytes: int | None = None
    memory_safety_margin_percent: int = 25
    memory_input_tokens: int | None = None
    request_timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        _validate_request_temperature(self.temperature)
        _validate_output_digest_capture(self.capture_output_digest)
        if (type(self.request_timeout_seconds) not in (int, float)
                or not 0 < self.request_timeout_seconds < float("inf")):
            raise ValueError("request timeout must be finite and positive")
        if type(self.docker) is not bool or (self.docker_image is not None and not self.docker
                                            and self.backend not in {"docker", "auto"}):
            raise ValueError("Docker image requires the Docker role backend")
        if self.backend not in {None, "native", "docker", "auto"}:
            raise ValueError("benchmark backend must be native, docker or auto")


@dataclass(slots=True)
class _RunCapture:
    run_id: str
    max_output_tokens: int
    cold: bool
    started_at_ns: int
    audit_before: dict[str, int]
    started_monotonic_ns: int
    protocol_start_cursor: int
    temperature: float | None = None
    preparation_started_at_ns: int | None = None
    preparation_finished_at_ns: int | None = None
    online_started_at_ns: int | None = None
    first_token_at_ns: int | None = None
    last_token_at_ns: int | None = None
    finished_at_ns: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    token_usage_authoritative: bool = False
    inventory_required: int = 0
    inventory_generated: int = 0
    inventory_reused: int = 0
    inventory_consumed_before: int = 0
    inventory_burned_before: int = 0
    process_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    worker_metrics_before: dict[str, dict[str, Any]] | None = None
    preparation_started_monotonic_ns: int | None = None
    preparation_finished_monotonic_ns: int | None = None
    online_started_monotonic_ns: int | None = None
    first_token_monotonic_ns: int | None = None
    last_token_monotonic_ns: int | None = None
    finished_monotonic_ns: int | None = None
    private_input: bool = False
    report_attempted: bool = False
    window_attempted: bool = False
    window_retired: bool = False


class _IncompleteResponseError(RuntimeError):
    pass


class _AsyncLaunchControl:
    """Neutral launch state. No private owner or payload exists before publish."""

    def __init__(self):
        self.lock = threading.Lock()
        self.scheduling = False
        self.creation_finished = False
        self.creation = None
        self.returned_task = None
        self.coroutine = None
        self.task = None
        self.entry_claimed = False
        self.entered = False
        self.published = False
        self.aborted = False
        self.payload = None
        self.driver_exited = False
        self.result = None
        self.body_transport_cache = _DashboardTransportCache()
        self.transport_cache = _DashboardTransportCache()


def _neutral_schedule_entry(control):
    """Queue target has only neutral control, never a parent-bound callback."""
    from contextvars import Context
    from .planned_client import (_NeutralBoundaryResult, _neutral_boundary_call,
                                 _neutral_empty_context_method_call, _neutral_identity)
    try:
        with control.lock:
            if control.scheduling:
                return
            control.scheduling = True
            control.coroutine = _neutral_task_entry(control)
            coroutine = control.coroutine
        created = _neutral_boundary_call(_neutral_empty_context_method_call,
            (asyncio, "create_task", (coroutine,), {"context": Context()}), {})
    except BaseException as error:
        created = _neutral_boundary_call(_neutral_identity, (error,), {})
    with control.lock:
        control.creation = created
        if created.role == "value":
            control.returned_task = created.value
        control.creation_finished = True


async def _neutral_task_entry(control):
    """Outermost neutral supervisor: no naked BaseException reaches Task machinery."""
    from .planned_client import (_NeutralBoundaryResult, _neutral_boundary_call, _neutral_identity)
    try:
        await _neutral_task_driver(control)
    except BaseException as error:
        exported = _neutral_boundary_call(_neutral_identity, (error,), {})
        with control.lock:
            control.payload = None
            control.result = exported
            control.driver_exited = True


async def _neutral_task_driver(control):
    """Nonblocking gate; adopt policy IN this Task, then sanitize its result."""
    from .planned_client import (_NeutralBoundaryResult, _WorkerOutcome, _capture_async,
        _capture_worker, _neutral_boundary_call, _neutral_empty_context_method_call,
        _neutral_identity, _resolve_owned, _settle_owned)
    payload = context = callback = args = kwargs = outcome = resolved = None
    tokens, resets = [], []
    exported = _NeutralBoundaryResult("value", None)
    entered = False
    try:
        with control.lock:
            if control.entry_claimed:
                return
            control.entry_claimed = entered = True
        current = _neutral_boundary_call(_neutral_empty_context_method_call,
            (asyncio, "current_task", (), {}), {})
        if current.role != "value" or current.value is None:
            exported = current if current.role != "value" else _NeutralBoundaryResult("sanitizeFailed", None)
            return
        with control.lock:
            control.entered = True
            control.task = current.value
        while True:
            with control.lock:
                if control.aborted:
                    break
                if control.published:
                    payload, control.payload = control.payload, None
                    break
            sleeping = _neutral_boundary_call(_neutral_empty_context_method_call,
                (asyncio, "sleep", (0.01,), {}), {})
            if sleeping.role != "value":
                exported = sleeping
                return
            await sleeping.value
        if payload is None:
            return
        context, callback, args, kwargs = payload
        for variable, value in context.items():
            tokens.append((variable, variable.set(value)))

        async def invoke():
            return await callback(*args, **kwargs)
        outcome = _lifecycle_carrier(await _capture_async(invoke()),
                                     cache=control.body_transport_cache)
    except BaseException as error:
        outcome = _WorkerOutcome(error=error)
    finally:
        for variable, token in reversed(tokens):
            resets.append(_capture_worker(lambda: variable.reset(token)))
        if outcome is not None or resets:
            control.transport_cache.raw = (outcome, tuple(resets))
            outcome = _settle_owned(outcome or _WorkerOutcome(), secondary=resets)
            if control.body_transport_cache.started and not control.body_transport_cache.sanitized:
                # Retain reset failures privately too; no dirty payload escapes.
                control.transport_cache.raw = outcome
                exported = _NeutralBoundaryResult("sanitizeFailed", None)
            else:
                exported = _export_dashboard_outcome(outcome, cache=control.transport_cache)
        payload = context = callback = args = kwargs = outcome = resolved = None
        variable = value = token = current = sleeping = None
        tokens.clear()
        resets.clear()
        if entered:
            with control.lock:
                control.payload = None
                control.result = exported
                control.driver_exited = True
    # Task's own return is neutral None, never a private carrier or fatal error.


class _AsyncTaskOwner:
    """Parent-private custody, separate publication and actual Task retirement."""

    def __init__(self, callback, args=(), kwargs=None):
        from contextvars import copy_context
        from .planned_client import _OwnedWaitState, _capture_worker
        self.control = _AsyncLaunchControl()
        self.callback, self.args, self.kwargs = callback, args, kwargs or {}
        self.state = _OwnedWaitState(self._cancel_published)
        copied = _capture_worker(copy_context)
        self.state.fail(copied if copied.error is not None else None)
        self.context = copied.value
        self.loop = None
        self.submitted = self.scheduled = self.creation_seen = False
        self.creation_ok = False
        self.driver_result_seen = False
        self.driver_value = None
        self.task_results = []
        # At most actual Task + distinct returned Task. These and the two
        # control caches share cached_final's owner lifetime, including recovery;
        # take_once/task_retired must not release their physical-only custody.
        self.task_transport_caches = []
        self.returned_task = self.coroutine = None
        self.task_retired = self.consumed = False
        self.cached_final = None
        self.supervised = False
        self.stop_dependent = False
        self.selected_failure = None

    def _boundary(self, result):
        from .planned_client import _WorkerOutcome
        value = self.state.boundary(result)
        if result.role != "value" and self.selected_failure is None and self.state.primary is None:
            self.selected_failure = _launch_primary(self.state.settle(_WorkerOutcome()))
        return value

    def submit(self):
        from contextvars import Context
        from .planned_client import (_capture_worker, _neutral_boundary_call,
                                     _neutral_empty_context_method_call)
        if self.submitted:
            return
        self.submitted = True
        if self.loop is None:
            acquired = _capture_worker(asyncio.get_running_loop)
            self.state.fail(acquired if acquired.error is not None else None)
            self.loop = acquired.value
        if self.loop is None or self.state.failures:
            self.abort_unpublished()
            return
        queued = _neutral_boundary_call(_neutral_empty_context_method_call,
            (self.loop, "call_soon_threadsafe", (_neutral_schedule_entry, self.control),
             {"context": Context()}), {})
        self._boundary(queued)
        self.scheduled = queued.role == "value"
        if not self.scheduled:
            self.abort_unpublished()

    def _creation(self):
        with self.control.lock:
            finished, created = self.control.creation_finished, self.control.creation
            self.coroutine = self.control.coroutine
            exited, result = self.control.driver_exited, self.control.result
        if finished and not self.creation_seen:
            self.creation_seen = True
            self.returned_task = self._boundary(created)
            self.creation_ok = created.role == "value" and self.returned_task is not None
            if not self.creation_ok:
                self.abort_unpublished()
        if exited and not self.driver_result_seen:
            self.driver_result_seen = True
            self.driver_value = self._boundary(result)
            if not self.control.published:
                self.abort_unpublished()

    def abort_unpublished(self):
        with self.control.lock:
            if self.control.published:
                return False
            self.control.aborted = True
        self.callback = self.args = self.kwargs = self.context = None
        return True  # Rejection of payload ONLY; no retirement assertion.

    def _cancel_published(self):
        from .planned_client import _neutral_boundary_call, _neutral_empty_context_method_call
        if self.task_retired:
            return
        if self.abort_unpublished():
            return
        with self.control.lock:
            task = self.control.task
        if task is not None:
            self.state.boundary(_neutral_boundary_call(_neutral_empty_context_method_call,
                (task, "cancel", (), {}), {}))

    async def publish_after_checkpoint(self, waiting=None):
        from .planned_client import _YIELDED
        self._creation()
        with self.control.lock:
            ready = self.control.entered and not self.control.driver_exited
            decided = self.control.published or self.control.aborted
        if decided:
            return self.control.published
        if self.state.primary is not None or self.state.failures:
            self.abort_unpublished()
            return False
        if not (self.scheduled and self.creation_ok and ready):
            return False
        checkpoint = self.state if waiting is None else waiting
        checked = await checkpoint.checkpoint(0)
        self._creation()
        with self.control.lock:
            if (checked is _YIELDED and not self.state.failures and self.state.primary is None
                    and not checkpoint.failures and checkpoint.primary is None
                    and self.control.entered and not self.control.driver_exited
                    and not self.control.aborted and not self.control.published):
                self.control.payload = (self.context, self.callback, self.args, self.kwargs)
                self.control.published = True
                self.context = self.callback = self.args = self.kwargs = None
                return True
        self.abort_unpublished()
        return False

    def poll_retirement(self):
        from .planned_client import (_NeutralBoundaryResult, _neutral_boundary_call,
                                     _neutral_empty_context_method_call)
        if self.task_retired:
            return True
        self._creation()
        with self.control.lock:
            actual, exited = self.control.task, self.control.driver_exited
        if actual is None or not exited:
            return False  # Unknown + abort is always PENDING.
        tasks = (actual,) if self.returned_task is None or self.returned_task is actual else (actual, self.returned_task)
        for task in tasks:
            done = _neutral_boundary_call(_neutral_empty_context_method_call, (task, "done", (), {}), {})
            self.state.boundary(done)
            if done.role != "value" or not done.value:
                return False
        for task in tasks:
            if not any(task is previous for previous, _result in self.task_results):
                # Read and normalize carriers INSIDE the neutral boundary. A
                # returned Task may carry a private failure even when done().
                cache = next((item for item in self.task_transport_caches if item.task is task), None)
                if cache is None:
                    cache = _DashboardTransportCache()
                    cache.task = task
                    # Publish custody before any irreversible consumption. A
                    # later task_results append failure reuses this same slot.
                    self.task_transport_caches.append(cache)
                index = len(self.task_results)
                self.task_results.append((task, _NeutralBoundaryResult("sanitizeFailed", None)))
                inspected = _neutral_boundary_call(_neutral_dashboard_task_result, (task, cache), {})
                if not cache.sanitized:
                    inspected = _NeutralBoundaryResult("sanitizeFailed", None)
                self.task_results[index] = (task, inspected)
                self._boundary(inspected)
        self.task_retired = True
        return True

    def _cache_final(self):
        from .planned_client import _WorkerOutcome, _settle_owned
        if self.cached_final is not None:
            return self.cached_final
        if not self.poll_retirement():
            return None
        self.cached_final = _settle_owned(self.state.settle(_WorkerOutcome(value=self.driver_value)),
            primary=self.selected_failure)
        return self.cached_final

    def take_once(self):
        if self.consumed:
            return None
        outcome = self._cache_final()
        if outcome is None:
            return None
        with self.control.lock:
            self.control.result = None
            self.control.task = self.control.returned_task = self.control.coroutine = None
        self.consumed = True
        self.returned_task = self.coroutine = None
        return self.cached_final

    async def wait(self, *, deadline=None):
        from .planned_client import _OwnedWaitState
        # Cancellation belongs to this waiter, not the shared final result.
        waiting = _OwnedWaitState(self._cancel_published)
        self.submit()
        timed_out = False
        while not self.poll_retirement():
            if deadline is not None and not timed_out and time.monotonic() >= deadline:
                timed_out = True
                waiting.fail(TimeoutError("owned async operation timed out"))
                self._cancel_published()
            await self.publish_after_checkpoint(waiting)
            await waiting.checkpoint(0.01)
        # Finalization has no await: competing waiters reuse the same settlement.
        outcome = self.take_once() or self.cached_final
        await waiting.completion_checkpoint()
        return waiting.settle(outcome) if waiting.primary is not None or waiting.failures else outcome

    def done(self):
        return self.poll_retirement()

    def result(self):
        outcome = self.take_once() or self.cached_final
        if outcome is None:
            raise RuntimeError("owned async operation has not retired")
        return outcome


class _RunJob:
    """Stable request handle; completion means executor request retirement."""

    def __init__(self, runtime, capture, prompt, max_output_tokens):
        self.runtime = runtime
        self.capture = capture
        self.payload = (capture.run_id, prompt, max_output_tokens)
        self.retired = threading.Event()
        self.task = None
        self.orchestration = None
        self.recovering = False
        self.claimed = False
        self.launch = None
        self.outcome = None
        self.submitted = threading.Event()
        self.scheduling = False
        self.orchestration_outcome = None
        self.completion_phase = "waiting"
        self.completion_failures = []
        self.completion_outcome = None
        self.completion_owner = None
        self.completion_release = None

    def is_alive(self):
        return not self.retired.is_set()

    def join(self, timeout=None):
        if threading.get_ident() == self.runtime._asgi_thread:
            raise RuntimeError("cannot wait for a request on its event loop")
        if getattr(self.runtime._request_context, "active", False):
            raise RuntimeError("cannot nest a request wait in its executor")
        self.retired.wait(timeout)


class _DashboardTransportCache:
    """One ingestion's private custody, owned by the ordinary result cache."""

    __slots__ = ("started", "raw", "current", "histories", "consumed", "seen",
                 "normalized", "projection", "sanitized", "outcome", "custody_root", "task")

    def __init__(self):
        self.started = False
        self.raw = self.current = None
        self.histories, self.consumed, self.seen = [], [], []
        self.normalized = self.projection = self.outcome = None
        self.sanitized = False
        self.custody_root = None
        self.task = None

    def __repr__(self):
        return "<private dashboard transport cache>"

    def __reduce__(self):
        return (_DashboardTransportCache, ())


def _lifecycle_carrier(outcome, *, cache):
    """Project live transport first; histories never authorize another take."""
    from .planned_client import (_OwnedFatalCapsule, _WorkerOutcome,
        _owned_parent_transport_envelope, _project_owned_transport,
        _sanitize_owned_transport, _take_owned_fatal)
    if cache.started:
        return cache.outcome
    cache.raw = cache.current = outcome
    # A later unexpected failure must never retry a partially consumed input.
    cache.outcome = _WorkerOutcome(error=RuntimeError("owned transport construction failed"))
    cache.started = True
    try:
        while True:
            outcome = cache.current
            if type(outcome) is not _WorkerOutcome:
                raise RuntimeError("owned dashboard carrier unsupported")
            if any(outcome is previous for previous in cache.seen):
                cache.current = _WorkerOutcome(error=RuntimeError("owned dashboard carrier cycle"))
                break
            cache.seen.append(outcome)
            nested = outcome.error is None and type(outcome.value) is _WorkerOutcome
            capsule = outcome.error
            if capsule is None and type(outcome.value) is _OwnedFatalCapsule:
                capsule = outcome.value
            if not nested and type(capsule) is not _OwnedFatalCapsule:
                if outcome.error is None and isinstance(outcome.value, BaseException):
                    if outcome._ledger is not None:
                        cache.histories.append(outcome._ledger)
                    cache.current = _WorkerOutcome(error=outcome.value)
                break
            if outcome._ledger is not None:
                cache.histories.append(outcome._ledger)
            if nested:
                cache.current = outcome.value
                continue
            if any(capsule is previous for previous in cache.seen):
                cache.current = _WorkerOutcome(error=RuntimeError("owned dashboard carrier cycle"))
                break
            cache.seen.append(capsule)
            cache.current = _take_owned_fatal(capsule, trusted_boundary=True)
            # Only a successful take of this exact module class grants authority.
            # Store the extracted carrier BEFORE the fallible identity append.
            # This does not promise arbitrary asynchronous bytecode atomicity.
            cache.consumed.append(capsule)
        cache.normalized, cache.projection = _project_owned_transport(
            cache.current, histories=tuple(cache.histories), consumed=tuple(cache.consumed))
        sanitized = _sanitize_owned_transport(cache.projection)
        if sanitized.role != "value" or sanitized.value is not None:
            return cache.outcome
        cache.sanitized = True
        cache.outcome = _owned_parent_transport_envelope(
            cache.projection, value=cache.normalized.value)
    except BaseException:
        # Neither an internal error nor dirty input becomes a public payload.
        # Raw custody and successful-take identities remain in the cache.
        pass
    return cache.outcome


def _resolve_dashboard_transport(outcome, cache):
    """Private normalization and full-history sanitation before parent transfer."""
    from .planned_client import _resolve_owned
    outcome = _lifecycle_carrier(outcome, cache=cache)
    if not cache.sanitized:
        return None  # Caller publishes only fixed sanitizeFailed/None.
    return _resolve_owned(outcome)


def _export_dashboard_outcome(outcome, *, cache):
    from .planned_client import (_NeutralBoundaryResult, _capture_worker,
                                 _neutral_boundary_call, _neutral_identity)
    resolved = _capture_worker(_resolve_dashboard_transport, outcome, cache)
    if not cache.sanitized:
        return _NeutralBoundaryResult("sanitizeFailed", None)
    value = resolved.error if resolved.error is not None else resolved.value
    return _neutral_boundary_call(_neutral_identity, (value,), {})


def _neutral_dashboard_task_result(task, cache):
    from .planned_client import _capture_worker, _neutral_empty_context_method_call
    outcome = _capture_worker(_neutral_empty_context_method_call, task, "result", (), {})
    return _resolve_dashboard_transport(outcome, cache)


def _launch_primary(outcome):
    if outcome is None:
        return None
    return outcome._ledger.primary if outcome._ledger is not None else outcome.error


def _dashboard_transport_disposition(outcome):
    from . import planned_client
    disposition = planned_client._owned_transport_disposition(outcome)
    return disposition.kind, disposition.exit_code


def _dashboard_has_control_flow(outcome):
    kind, _code = _dashboard_transport_disposition(outcome)
    return kind != "ordinary"


def _raise_dashboard_boundary(outcome, *, cache, ordinary_error=RuntimeError):
    """Trusted CLI owner: preserve control disposition, never format originals."""
    from .response_execution import _raise_owned_presentation
    if cache.custody_root is None or not any(cache is item for item in cache.custody_root):
        _raise_owned_presentation(RuntimeError("owned dashboard boundary custody unavailable"))
    outcome = _lifecycle_carrier(outcome, cache=cache)
    if outcome.error is None:
        return outcome.value
    kind, code = _dashboard_transport_disposition(outcome)
    if kind == "cancel":
        disposition = asyncio.CancelledError()
    elif kind == "interrupt":
        disposition = KeyboardInterrupt()
    elif kind == "exit":
        disposition = SystemExit(code)
    else:
        disposition = ordinary_error("owned dashboard operation failed")
    # Private custody survives classification; ordinary traceback formatting
    # sees only the fixed object, never raw children or args.
    disposition._pllm_private_outcome = outcome
    disposition._pllm_private_transport_cache = cache
    _raise_owned_presentation(disposition)


class DashboardRuntime:
    _CLIENT_CLOSE_TIMEOUT_SECONDS = 2.0
    _WORKER_JOIN_TIMEOUT_SECONDS = 5.0
    _BACKGROUND_JOIN_TIMEOUT_SECONDS = 1.0

    def __init__(
        self,
        config: DashboardConfig,
        store: OTelStore,
        history: BenchmarkHistory | None = None,
    ) -> None:
        self.config = config
        _validate_request_temperature(getattr(config, "temperature", None))
        _validate_output_digest_capture(getattr(config, "capture_output_digest", False))
        self._bundle_compression = getattr(config, "bundle_compression", None)
        experiment = getattr(config, "experiment", None)
        profile = experiment.resolve() if experiment is not None else None
        self._delegated = getattr(profile, "client_runtime", None) in {"compiled_gkm_v1", "compiled_replicated_v1", "compiled_fss_v1"}
        self._fss = getattr(profile, "client_runtime", None) == "compiled_fss_v1"
        self._replicated = getattr(profile, "client_runtime", None) == "compiled_replicated_v1"
        self._worker_roles = (("worker_a", "worker_b", "dealer") if self._fss else
                              ("worker_a", "worker_b", "worker_c") if self._replicated else ("worker_a", "worker_b"))
        self._runtime_contract = None
        if self._delegated:
            from .benchmark_delegated import admit_options

            if config.startup_inventory_rows not in (None, 0):
                raise ValueError("buffered role benchmarking has no preparation inventory")
            admit_options(experiment, backend=config.backend, docker=config.docker,
                docker_image=config.docker_image, docker_network=config.docker_network,
                emulate_wan=config.wan is not None,
                cache_bytes=config.prefill_cache_mib << 20, cache_mode=config.prefill_cache_mode,
                cache_bound=config.prefill_cache_bound_tokens,
                inventory_policy="request-sized" if config.defer_inventory_until_request else None,
                bundle_compression=config.bundle_compression, temperature=config.temperature,
                output_tokens=config.default_max_output_tokens)
        if profile is not None and "delivery" in experiment.pipeline.components:
            if (
                self._bundle_compression is not None
                and self._bundle_compression != profile.bundle_compression
            ):
                raise ValueError("dashboard bundle encoding conflicts with immutable Experiment")
            self._bundle_compression = profile.bundle_compression
        self._bundle_compression = self._bundle_compression or "none"
        if self._bundle_compression not in {"none", "zlib", "artifacts", "artifacts-zlib"}:
            raise ValueError("bundle_compression must be none, zlib, artifacts, or artifacts-zlib")
        self._prefill_cache_mib = getattr(config, "prefill_cache_mib", 0)
        if type(self._prefill_cache_mib) is not int or not 0 <= self._prefill_cache_mib <= 256:
            raise ValueError("prefill_cache_mib must be in [0, 256]")
        self._prefill_cache_mode = getattr(config, "prefill_cache_mode", "exact")
        self._prefill_cache_bound_tokens = getattr(config, "prefill_cache_bound_tokens", None)
        if self._prefill_cache_mode not in {"exact", "prefix"}:
            raise ValueError("prefill cache mode must be exact or prefix")
        experiment = getattr(config, "experiment", None)
        self.store = store
        self.history = history
        self._lock = threading.Lock()
        # Runtime-private custody survives result delivery and stop/recovery.
        # Never cleared by task retirement, take_once, or lifecycle draining.
        self._transport_custody = []
        self._transport_custody_lock = threading.Lock()
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._topology: LocalTopology | None = None
        self._topology_close_identity: int | None = None
        self._topology_close_outcome = "incomplete"
        self._topology_close_snapshot: bytes | None = None
        self._client: OpenAI | None = None
        self._state: dict[str, Any] = {
            "phase": "starting",
            "startup_step": "dashboard",
            "model_id": config.model_id,
            "tiny": config.model_path is None and experiment is None,
            "prompt": "Explain why neither server can see the prompt.",
            "text": "",
            "tokens": 0,
            "run_id": None,
            "started_at": None,
            "first_token_at": None,
            "last_token_at": None,
            "finished_at": None,
            "error": None,
            "inventory": {},
            "online_traffic": {},
            "preparation_online_cpu_seconds": 0.0,
            "configured_max_output_tokens": config.default_max_output_tokens,
            "protocol_start_cursor": 0,
        }
        if self._delegated:
            from .benchmark_delegated import output_contract

            delivery, reason = output_contract(experiment)
            self._state.update(output_delivery=delivery, decode_tps_supported=False,
                               decode_tps_unavailable_reason=reason)
        configured_inventory_rows = getattr(config, "startup_inventory_rows", None)
        self._defer_inventory = getattr(config, "defer_inventory_until_request", False)
        self._background_inventory_refill = profile.background_inventory_refill if profile is not None and profile.inventory_refill is not None else False
        if profile is not None and "inventory" in experiment.pipeline.components:
            if (
                configured_inventory_rows is not None
                and configured_inventory_rows != profile.prepared_inventory_rows
            ):
                raise ValueError("dashboard inventory rows conflict with immutable Experiment")
            configured_inventory_rows = profile.prepared_inventory_rows
            self._defer_inventory = profile.inventory_policy == "request-sized"
        self._inventory_rows = (
            configured_inventory_rows
            if configured_inventory_rows is not None
            else (256 if config.model_path is None and experiment is None else 64)
        )
        if self._delegated:
            self._inventory_rows = 0
        if type(self._inventory_rows) is not int or self._inventory_rows < (0 if self._delegated else 1):
            raise ValueError("startup inventory rows must be positive")
        if type(getattr(config, "defer_inventory_until_request", False)) is not bool:
            raise ValueError("deferred inventory selection must be Boolean")
        self._online_traffic_baseline: dict[str, float] = {}
        self._preparation_cpu_baseline: float | None = None
        self._online_traffic_final: dict[str, float | None] | None = None
        self._preparation_online_cpu_final: float | None = None
        self._preparation_attempts_baseline = 0
        self._preparation_online_operations = 0
        self._inventory_burned_total = 0
        self._inventory_consumed_total = 0
        self._worker: threading.Thread | None = None
        self._active_run: _RunCapture | None = None
        self._has_started_run = False
        self._model_fingerprint: str | None = None
        self.source_lock_digest: str | None = None
        self._stopping = threading.Event()
        self.memory_preflight = None
        self._memory_guard = None
        self._benchmark_failure_diagnostics = None
        self._stop_started = False
        self._stop_finished = threading.Event()
        self._stop_active = False
        self._stop_phase = "unblock"
        self._stop_outcome = None
        self._stop_primary = None
        self._stop_failures = []
        self._stop_resources = None
        self._supervisor_outcome = None
        self._loop_jobs = []
        self._background_threads: set[threading.Thread] = set()
        self._background_jobs = []
        self._lifecycle_outcomes = []
        self._run_outcomes = {}
        self._run_workers = {}
        self._request_shutdown = None
        self._asgi_loop = None
        self._asgi_thread = None
        self._request_context = threading.local()
        self._supervisor_stopped = False
        self._startup_owner = None
        self._startup_outcome = None
        self._last_privacy_delta: dict[str, int] = {}
        self._initial_preparation_audit: dict[str, int] | None = None
        self._cold_cpu_start_ns: int | None = None
        self._role_births: dict[str, tuple[int, float]] = {}
        self._startup_cpu: dict[str, float | None] | None = None
        self._cold_first_response_cpu: dict[str, float | None] | None = None

    def _retain_transport_cache(self, cache):
        with self._transport_custody_lock:
            # A CLI presentation retaining its cache also retains the runtime's
            # other physical-only histories after the calling frame has gone.
            cache.custody_root = self._transport_custody
            if not any(cache is previous for previous in self._transport_custody):
                self._transport_custody.append(cache)
        return cache

    def _new_transport_cache(self):
        return self._retain_transport_cache(_DashboardTransportCache())

    def _retain_async_transport(self, owner):
        # Call BEFORE removing any owner root. Partial transfer is retryable:
        # identity dedup keeps completed inserts, and the caller keeps owner.
        if owner is not None:
            self._retain_transport_cache(owner.control.body_transport_cache)
            self._retain_transport_cache(owner.control.transport_cache)
            for cache in owner.task_transport_caches:
                self._retain_transport_cache(cache)

    def _retain_run_job_transport(self, job):
        self._retain_async_transport(job.orchestration)
        self._retain_async_transport(job.completion_owner)

    def _release_empty_transport_poll(self, cache, outcome):
        # Only explicit poll consumers call this AFTER using the returned value.
        # Meaningful history and every failure remain rooted for runtime life.
        projection = cache.projection
        if (not cache.sanitized or cache.histories or cache.consumed
                or projection is None or projection.primary is not None
                or projection.originals or projection.generated or projection.consumed
                or projection.custody or cache.normalized is None
                or cache.normalized.error is not None or cache.outcome is not outcome
                or outcome.error is not None):
            return
        with self._transport_custody_lock:
            for index, previous in enumerate(self._transport_custody):
                if previous is cache:
                    del self._transport_custody[index]
                    cache.custody_root = None
                    break

    def initial_preparation_audit(self) -> dict[str, int] | None:
        """Only numeric startup deltas; no prompt, token or correction payloads."""
        with self._lock:
            return (
                None
                if self._initial_preparation_audit is None
                else dict(self._initial_preparation_audit)
            )

    def client_model_ownership(self) -> dict[str, int | None] | None:
        topology = self._topology
        if topology is None or topology.statuses:
            return None
        return topology.client_model_ownership()

    def client_body_placement(self) -> dict[str, Any] | None:
        """Sample public body storage and declared per-row matrix work, not peak RAM."""
        if self._delegated:
            return None  # Native request owners have no persistent W8A8 bundle.
        return client_body_placement_snapshot(self._client, self.config.model_id)

    def cold_process_cpu(self) -> dict[str, dict[str, float | None] | None]:
        """CPU from benchmark startup through the first response, including import/preparation.

        The dashboard process includes client execution and local control work. Role
        children are sampled from their birth, not from the later OTLP run window.
        Missing or replaced processes stay unknown rather than becoming zero CPU.
        """
        with self._lock:
            return {
                "startup": None if self._startup_cpu is None else dict(self._startup_cpu),
                "first_response": (
                    None
                    if self._cold_first_response_cpu is None
                    else dict(self._cold_first_response_cpu)
                ),
            }

    def _sample_lifetime_cpu(self) -> dict[str, float | None]:
        since = self._cold_cpu_start_ns
        result: dict[str, float | None] = {
            "client": (
                max(0.0, (time.process_time_ns() - since) / 1_000_000_000)
                if since is not None
                else None
            )
        }
        topology = self._topology
        if topology is None:
            return result
        for status in topology.statuses:
            identity = self._role_births.get(status.role)
            if identity is None or not status.running or status.pid != identity[0]:
                result[status.role] = None
                continue
            try:
                process = psutil.Process(status.pid)
                if process.create_time() != identity[1]:
                    result[status.role] = None
                    continue
                times = process.cpu_times()
                result[status.role] = times.user + times.system
            except (psutil.Error, OSError):
                result[status.role] = None
        return result

    def _services_healthy(self) -> bool:
        topology = getattr(self, "_topology", None)
        return (
            self._client is not None
            and topology is not None
            and topology.started
            and not topology.closed
            and (
                all(status.running for status in topology.statuses)
                if topology.statuses
                else topology.is_healthy()
            )
        )

    async def _background_call(
        self, callback: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        from .planned_client import (_WorkerOutcome, _capture_async, _capture_worker,
                                     _owned_thread, _settle_owned)
        from .telemetry import private_input_job

        job = {"completion": None, "delivered": None, "consumed": False}
        body = _WorkerOutcome()
        executed = _WorkerOutcome()

        def call():
            nonlocal body
            body = _capture_worker(callback, *args, **kwargs)

        # Construction captures the caller policy; body is captured INSIDE that
        # policy, so an exit failure cannot erase its original control flow.
        wrapper = _capture_worker(private_input_job, call)

        def invoke():
            nonlocal executed
            outcome = wrapper
            if wrapper.error is None:
                policy = _capture_worker(wrapper.value)
                outcome = _settle_owned(body, secondary=(policy,))
            executed = outcome
            return outcome

        async def supervise():
            transported = await _capture_async(_owned_thread(invoke, cancel=lambda: None))
            if transported.error is not None:
                return _settle_owned(transported, secondary=(executed, body, wrapper))
            return transported.value

        owner = _AsyncTaskOwner(supervise)
        job["completion"] = owner
        with self._lock:
            self._background_jobs.append(job)
            self._loop_jobs.append(owner)
        # The waiting parent pumps publication/checkpoints, never awaits a child
        # Task or closes an ambiguously accepted coroutine.
        outcome = await owner.wait()
        job["delivered"] = outcome
        return outcome

    def _background_result(self, outcome):
        """Inspect carriers in async consumers; fatal delivery belongs to owner."""
        from .planned_client import _OwnedFatalCapsule, _resolve_owned
        with self._lock:
            for job in self._background_jobs:
                if job.get("delivered") is outcome:
                    self._retain_async_transport(job["completion"])
                    job["consumed"] = True
                    break
            self._background_jobs[:] = [job for job in self._background_jobs if not job["consumed"]]
        if outcome.error is not None:
            with self._lock:
                self._lifecycle_outcomes.append(outcome)
            self._stopping.set()
            shutdown = self._request_shutdown
            if shutdown is not None:
                from .planned_client import _capture_worker, _settle_owned
                notified = _capture_worker(shutdown)
                outcome = _settle_owned(outcome, secondary=(notified,))
            from .response_execution import _raise_owned_presentation
            _raise_owned_presentation(_OwnedFatalCapsule(outcome))
        return _resolve_owned(outcome)

    def _take_lifecycle_outcome(self):
        """Only after stable joins; never expose these private values in snapshots."""
        from .planned_client import _WorkerOutcome, _settle_owned
        with self._lock:
            jobs = tuple(self._background_jobs)
            workers = tuple(self._run_workers.values())
        for worker in workers:
            # The server owner can collect on the former ASGI thread. A
            # retired worker already has durable completion proof.
            if worker.is_alive():
                worker.join()
        for job in jobs:
            completion = job["completion"]
            if not job["consumed"] and job["delivered"] is None and (
                    completion is None or not completion.done()):
                raise RuntimeError("dashboard lifecycle has pending requests")
        with self._lock:
            for worker in workers:
                self._retain_run_job_transport(worker)
            for job in jobs:
                self._retain_async_transport(job["completion"])
            outcomes, self._lifecycle_outcomes = self._lifecycle_outcomes, []
            outcomes.extend(self._run_outcomes.values())
            self._run_outcomes.clear()
            self._run_workers.clear()
            for job in jobs:
                if not job["consumed"]:
                    outcome = job["delivered"] or job["completion"].result()
                    outcomes.append(outcome)
                    job["consumed"] = True
            self._background_jobs[:] = [job for job in self._background_jobs if not job["consumed"]]
        return _settle_owned(_WorkerOutcome(), secondary=outcomes)

    async def _retire_lifecycle(self, *, take=True):
        # Bounded shutdown waits are not worker-retirement evidence. Embedded
        # owners wait for actual completion before grouped control-flow delivery.
        from .planned_client import _OwnedWaitState, _WorkerOutcome, _capture_async
        state = _OwnedWaitState()
        while True:
            await self._recover_lifecycle_jobs()
            with self._lock:
                owners = tuple(self._loop_jobs)
            for owner in owners:
                async def pump(owner=owner):
                    owner.submit()
                    await owner.publish_after_checkpoint(state)
                    if owner.poll_retirement():
                        with self._lock:
                            request_owner = any(job.orchestration is owner for job in self._run_workers.values())
                        if request_owner:
                            return  # Same Root recovery owns consumption and handoff.
                        self._retain_async_transport(owner)
                        if not owner.consumed:
                            result = owner.take_once()
                            with self._lock:
                                self._lifecycle_outcomes.append(result)
                        with self._lock:
                            if owner in self._loop_jobs:
                                self._loop_jobs.remove(owner)
                poll_cache = self._new_transport_cache()
                pumped = _lifecycle_carrier(await _capture_async(pump()), cache=poll_cache)
                if pumped.error is not None:
                    state.fail(pumped)
                    with self._lock:
                        self._lifecycle_outcomes.append(pumped)
                self._release_empty_transport_poll(poll_cache, pumped)
            with self._lock:
                pending = bool(self._loop_jobs) or any(job.is_alive() for job in self._run_workers.values()) or any(
                    not job["consumed"] and job["delivered"] is None and (
                        job["completion"] is None or not job["completion"].done())
                    for job in self._background_jobs)
            if not pending:
                if not take:
                    return state.settle(_WorkerOutcome())
                return state.settle(self._take_retired_lifecycle_outcome())
            await state.checkpoint(0.01)

    def _take_retired_lifecycle_outcome(self):
        # Async owner already verified retirement; never block its own loop.
        with self._lock:
            for job in self._run_workers.values():
                self._retain_run_job_transport(job)
            workers, self._run_workers = self._run_workers, {}
        try:
            return self._take_lifecycle_outcome()
        finally:
            workers.clear()

    async def _recover_run_job(self, job):
        from .planned_client import _capture_async, _settle_owned
        with self._lock:
            if job.recovering or job.retired.is_set() or job.completion_phase == "blocked":
                return
            owner = job.orchestration
            if job.orchestration_outcome is None:
                if owner is None:
                    if job.launch is None or job.scheduling or not job.submitted.is_set():
                        return
                    job.orchestration_outcome = job.launch
                else:
                    if not owner.poll_retirement():
                        return
                    # Root caches the final BEFORE consuming owner custody.
                    # Already-consumed owners still expose the same cached final.
                    self._retain_async_transport(owner)
                    job.orchestration_outcome = owner._cache_final()
                    owner.take_once()
                job.claimed = True
            job.recovering = True
        try:
            completion_cache = self._new_transport_cache()
            completed = _lifecycle_carrier(await _capture_async(
                self._complete_run_job(job, job.orchestration_outcome)), cache=completion_cache)
            if completed.error is not None and not job.retired.is_set():
                job.completion_failures.append(completed)
                with self._lock:
                    self._lifecycle_outcomes.append(completed)
            self._release_empty_transport_poll(completion_cache, completed)
        finally:
            with self._lock:
                job.recovering = False
                if owner is not None and owner.consumed and owner in self._loop_jobs:
                    self._retain_async_transport(owner)
                    self._loop_jobs.remove(owner)

    async def _recover_lifecycle_jobs(self):
        from .planned_client import _capture_async, _capture_worker
        with self._lock:
            jobs = tuple(self._run_workers.values())
        for job in jobs:
            recovery_cache = self._new_transport_cache()
            recovered = _lifecycle_carrier(await _capture_async(self._recover_run_job(job)),
                                           cache=recovery_cache)
            if recovered.error is not None:
                with self._lock:
                    job.completion_failures.append(recovered)
                    self._lifecycle_outcomes.append(recovered)
                self._stopping.set()
                if self._request_shutdown is not None:
                    requested = _capture_worker(self._request_shutdown)
                    with self._lock:
                        self._lifecycle_outcomes.append(requested)
            self._release_empty_transport_poll(recovery_cache, recovered)

    async def _supervise_lifecycle(self):
        from .planned_client import _OwnedWaitState, _WorkerOutcome, _capture_async, _capture_worker, _settle_owned
        supervisor_cache = self._new_transport_cache()
        outcome = _lifecycle_carrier(await _capture_async(self._supervise_lifecycle_body()),
                                     cache=supervisor_cache)
        if outcome.error is not None:
            self._stopping.set()
            requested = _capture_worker(lambda: self._request_shutdown() if self._request_shutdown is not None else None)
            outcome = _settle_owned(outcome, secondary=(requested,))
            with self._lock:
                self._lifecycle_outcomes.append(outcome)
                self._supervisor_outcome = outcome
            if self._request_shutdown is None:
                # Embedded runtimes have no server shutdown callback. The same
                # shared coordinator must recover pending requests/resources;
                # this supervisor remains rooted, but is not its own prerequisite.
                recovery = _OwnedWaitState()
                while True:
                    stop_cache = self._new_transport_cache()
                    stopped = _lifecycle_carrier(await _capture_async(self.stop()), cache=stop_cache)
                    outcome = _settle_owned(outcome, primary=_launch_primary(outcome), secondary=(stopped,))
                    self._supervisor_outcome = outcome
                    if self._stop_phase in {"completed", "blocked"}:
                        break
                    await recovery.checkpoint(0.01)
                outcome = _settle_owned(outcome, primary=_launch_primary(outcome),
                    secondary=(recovery.settle(_WorkerOutcome()),))
        self._supervisor_outcome = outcome
        return outcome

    async def _supervise_lifecycle_body(self):
        from .planned_client import _WorkerOutcome, _capture_async, _capture_worker, _settle_owned

        shutdown_requested = False
        while True:
            if self._supervisor_stopped:
                return _WorkerOutcome()
            with self._lock:
                jobs = tuple(self._run_workers.values())
                loop_jobs = tuple(self._loop_jobs)
            # Parent-only publication. Queues and child Tasks see control only.
            for owner in loop_jobs:
                async def pump(owner=owner):
                    if owner.supervised:
                        owner.submit()
                        await owner.publish_after_checkpoint()
                    owner.poll_retirement()
                    if owner.consumed:
                        with self._lock:
                            if owner in self._loop_jobs:
                                self._retain_async_transport(owner)
                                self._loop_jobs.remove(owner)
                poll_cache = self._new_transport_cache()
                pumped = _lifecycle_carrier(await _capture_async(pump()), cache=poll_cache)
                if pumped.error is not None:
                    with self._lock:
                        self._lifecycle_outcomes.append(pumped)
                self._release_empty_transport_poll(poll_cache, pumped)
            def take_startup():
                startup = self._startup_owner
                if startup is not None and startup.poll_retirement() and self._startup_outcome is None:
                    self._retain_async_transport(startup)
                    self._startup_outcome = startup.take_once() or startup.cached_final
                    with self._lock:
                        self._lifecycle_outcomes.append(self._startup_outcome)
            started = _capture_worker(take_startup)
            if started.error is not None:
                with self._lock:
                    self._lifecycle_outcomes.append(started)
            await self._recover_lifecycle_jobs()
            with self._lock:
                fatal = any(item.error is not None for item in self._lifecycle_outcomes) or any(
                    item.error is not None and _dashboard_has_control_flow(item)
                    for item in self._run_outcomes.values())
                background = tuple(self._background_jobs)
            for job in background:
                def inspect(job=job):
                    owner = job["completion"]
                    if job["consumed"] or owner is None or not owner.done():
                        return False
                    self._retain_async_transport(owner)
                    outcome = owner.result()
                    return outcome.error is not None and _dashboard_has_control_flow(outcome)
                inspected = _capture_worker(inspect)
                if inspected.error is not None:
                    with self._lock:
                        self._lifecycle_outcomes.append(inspected)
                fatal |= inspected.error is not None or bool(inspected.value)
            if fatal:
                self._stopping.set()
                if self._request_shutdown is not None and not shutdown_requested:
                    shutdown_requested = True
                    requested = _capture_worker(self._request_shutdown)
                    with self._lock:
                        self._lifecycle_outcomes.append(requested)
                elif self._request_shutdown is None and not any(job.is_alive() for job in jobs):
                    stop_cache = self._new_transport_cache()
                    stopped = _lifecycle_carrier(await _capture_async(self.stop()), cache=stop_cache)
                    with self._lock:
                        self._lifecycle_outcomes.append(stopped)
                    return _settle_owned(_WorkerOutcome(), secondary=(stopped,))
            await asyncio.sleep(0.01)

    def _set(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def _audit_snapshot(self, *, _client=...) -> dict[str, int]:
        client = self._client if _client is Ellipsis else _client
        audit = client.privacy_audit if client is not None else None
        if audit is None:
            return {}
        if hasattr(audit, "to_dict"):
            values = audit.to_dict()
        else:
            try:
                values = asdict(audit)
            except TypeError:
                values = vars(audit)
        return {
            str(key): int(value) for key, value in values.items() if isinstance(value, (bool, int))
        }

    def _inventory_totals(self, inventory: dict[str, Any]) -> tuple[int, int]:
        return (
            int(inventory.get("consumed", 0)) + self._inventory_consumed_total,
            int(inventory.get("burned", 0)) + self._inventory_burned_total,
        )

    def _discover_model_identity(self) -> tuple[str | None, str | None]:
        if self._delegated:
            from collections.abc import Mapping

            def canonical_digest(value: Any) -> bool:
                return (
                    isinstance(value, str)
                    and len(value) == 64
                    and all(char in "0123456789abcdef" for char in value)
                )

            if self._client is None:
                raise ValueError("delegated model discovery requires a client")
            contract = self._runtime_contract
            if not isinstance(contract, Mapping):
                raise ValueError("delegated model discovery requires an expected runtime contract")
            # Discovery corroborates admission; advertised labels are not authority.
            # Keep transport exceptions intact for the ordinary startup owner.
            models = self._client.models.list().get("data", [])
            for model in models:
                if not isinstance(model, Mapping) or model.get("id") != self.config.model_id:
                    continue
                runtime = model.get("runtime")
                if not isinstance(runtime, Mapping):
                    raise ValueError("delegated model discovery requires runtime metadata")
                for key in ("checkpoint_digest", "source_lock_digest", "tokenizer_digest"):
                    expected, advertised = contract.get(key), runtime.get(key)
                    if not canonical_digest(expected) or not canonical_digest(advertised):
                        raise ValueError(f"delegated model discovery requires canonical {key}")
                    if advertised != expected:
                        raise ValueError(f"delegated model discovery {key} mismatch")
                fingerprint = contract.get("model_fingerprint")
                if not canonical_digest(fingerprint):
                    raise ValueError("delegated model discovery requires canonical model_fingerprint")
                return fingerprint, contract["source_lock_digest"]
            raise ValueError("delegated model discovery did not find the selected model")
        if self._client is None:
            return None, None
        try:
            models = self._client.models.list().get("data", [])
        except Exception:
            return None, None
        for model in models:
            if not isinstance(model, dict) or model.get("id") != self.config.model_id:
                continue
            raw_runtime = model.get("runtime")
            runtime: dict[str, Any] = raw_runtime if isinstance(raw_runtime, dict) else {}
            lock = runtime.get("source_lock_digest")
            source_lock = (
                lock
                if isinstance(lock, str)
                and len(lock) == 64
                and all(char in "0123456789abcdef" for char in lock)
                else None
            )
            value = (
                runtime.get("body_fingerprint")
                or model.get("fingerprint")
                or runtime.get("fingerprint")
            )
            if value is not None:
                fingerprint = str(value)
                if (
                    fingerprint
                    and len(fingerprint) <= 256
                    and not any(ord(char) < 32 for char in fingerprint)
                ):
                    return fingerprint, source_lock
        return None, None

    async def start(self) -> None:
        self._asgi_loop = asyncio.get_running_loop()
        self._asgi_thread = threading.get_ident()
        from .telemetry import private_input_telemetry
        with private_input_telemetry(bool(getattr(self, "_input_bindings", ()))):
            await self._start_with_policy()

    async def _start_with_policy(self) -> None:
        try:
            self._cold_cpu_start_ns = time.process_time_ns()
            self._temporary = tempfile.TemporaryDirectory(prefix="pllm-dashboard-")
            root = Path(self._temporary.name)
            experiment = self.config.experiment
            tiny = self.config.model_path is None and experiment is None
            if experiment is not None:
                topology_source = experiment
            elif tiny:
                topology_source = TinyModel(model_id=self.config.model_id)
            else:
                candidate = Path(self.config.model_path).expanduser()
                topology_source = (
                    Model.path(str(candidate.resolve()), model_id=self.config.model_id)
                    if candidate.exists()
                    else Model.hf(str(self.config.model_path), model_id=self.config.model_id)
                )
            if self._stopping.is_set():
                return
            from .benchmark_memory import execution_memory_admission, require_admission, MemoryWatchdog

            self._set(startup_step="memory preflight")
            input_preflight = getattr(self, "_input_preflight", None)
            if input_preflight is not None:
                input_preflight()
            self.memory_preflight = self._background_result(await self._background_call(
                execution_memory_admission, topology_source,
                max_input_tokens=self.config.memory_input_tokens,
                max_output_tokens=self.config.default_max_output_tokens,
                inventory_rows=self._inventory_rows,
                cache_bytes=self._prefill_cache_mib << 20,
                cache_bound_tokens=self._prefill_cache_bound_tokens,
                backend=self.config.backend or ("docker" if self.config.docker else "native"),
                enforced_wan=self.config.wan is not None or self.config.docker_network is not None,
                memory_budget_bytes=self.config.memory_budget_bytes,
                memory_safety_margin_percent=self.config.memory_safety_margin_percent,
            ))
            require_admission(self.memory_preflight)
            if input_preflight is not None:
                input_preflight()
            if self._delegated:
                from .benchmark_delegated import inspect_runtime

                self._runtime_contract, _ = self._background_result(await self._background_call(inspect_runtime, experiment))
            if self._stopping.is_set():
                return
            use_docker = self.memory_preflight["selected_backend"] == "docker"
            if input_preflight is not None:
                input_preflight()
            self._topology = build_roles(
                topology_source,
                model_id=self.config.model_id,
                rendezvous_capacity=131_072,
                rendezvous_max_bytes=1_073_741_824,
                hf_cache_dir=str(root / "model-cache") if tiny else None,
                log_dir=root,
                telemetry_endpoint=_http_origin(self.config.host, self.config.port),
                telemetry_token=self.config.otel_token,
                credential_prefix="dash",
                startup_timeout=self.config.request_timeout_seconds,
                progress=lambda role: self._set(startup_step=role),
                memory_limits=self.memory_preflight["estimate"][
                    "docker_provider_peak_bytes" if use_docker else "provider_peak_bytes"
                ],
                **({"docker": True, "docker_image": self.config.docker_image} if use_docker else {}),
                docker_network=self.config.docker_network,
                wan=self.config.wan,
                **({"memory_budget_bytes": self.config.memory_budget_bytes,
                    "memory_safety_margin_percent": self.config.memory_safety_margin_percent}
                   if self._fss else {}),
            )
            def memory_abort(reason):
                from .benchmark_failure import capture_failure
                self._stopping.set()
                if hasattr(self._topology, "request_stop"):
                    self._topology.request_stop()
                capture_failure(self)
                self._set(phase="error", error=reason)
                # Stop providers immediately, including a partially loaded role.
                # Client/session cleanup follows the ordinary shutdown path.
                self._topology.close()

            if hasattr(self._topology, "_failure_observer"):
                from .benchmark_failure import capture_failure
                self._topology._failure_observer = lambda: capture_failure(self)
            self._memory_guard = MemoryWatchdog(self.memory_preflight, memory_abort)
            self._memory_guard.start()
            if input_preflight is not None:
                input_preflight()
            self._background_result(await self._background_call(self._topology.start))
            if self._stopping.is_set():
                return
            if input_preflight is not None:
                input_preflight()
            complete_admission = getattr(self._topology, "memory_admission", None)
            if self._fss and complete_admission is not None:
                require_admission(complete_admission)
                # Preserve monitoring from before qualification, including swap
                # history; a stronger final floor takes effect without a gap.
                self._memory_guard.report = {
                    **self._memory_guard.report,
                    "runtime_floor_bytes": max(
                        self.memory_preflight["runtime_floor_bytes"],
                        complete_admission["runtime_floor_bytes"],
                    ),
                }
                self._memory_guard.check()
                self.memory_preflight = complete_admission
            for status in self._topology.statuses:
                pid = getattr(status, "pid", None)
                if pid is not None and status.running:
                    try:
                        self._role_births[status.role] = (
                            pid,
                            psutil.Process(pid).create_time(),
                        )
                    except (psutil.Error, OSError):
                        pass
            request_timeout = self.config.request_timeout_seconds
            if self._fss:
                from .fss_transport import timeout_limit
                from pllm.profiles import _fss_policy

                capacity = _fss_policy(experiment.pipeline).capacity
                request_timeout = min(request_timeout, timeout_limit(capacity))
            client_options: dict[str, Any] = {"timeout": request_timeout}
            if not self._delegated:
                client_options["bundle_compression"] = self._bundle_compression
                client_options["prefill_cache_bytes"] = self._prefill_cache_mib << 20
                client_options["prefill_cache_mode"] = self._prefill_cache_mode
                client_options["prefill_cache_bound_tokens"] = self._prefill_cache_bound_tokens
                if self._topology.statuses:
                    client_options["bundle_cache_dir"] = root / "bundle-cache"
            if self._topology.requires_preparation and not self._fss:
                client_options.update(
                    prepared_inventory_rows=(
                        self._inventory_rows
                        if self.config.experiment is not None
                        and "inventory" in self.config.experiment.pipeline.components
                        else 1
                        if self._defer_inventory
                        else self._inventory_rows
                    ),
                    background_inventory_refill=self._background_inventory_refill,
                )
            if hasattr(self._topology, "_startup_step"):
                self._topology._startup_step("client_startup", "client")
            if input_preflight is not None:
                input_preflight()
            self._client = self._topology.client(**client_options)
            if input_preflight is not None:
                input_preflight()
            # Bind the existing benchmark owner at the actual in-process client
            # creator, before its prewarm/paging/refill work. No extra sampler.
            from .client_memory_scope import declare_builtin_client_lifetime
            declare_builtin_client_lifetime(self)
            if self._fss:
                collector = getattr(self, "_benchmark_failure_diagnostics", None)
                if collector is not None:
                    try:
                        collector.bind_fss_client(self._client._core)
                    except BaseException:
                        pass  # Optional local diagnostics never gate startup.
            if self._stopping.is_set():
                raise RuntimeError("dashboard stopped during startup")
            endpoints = {status.role: status.url for status in self._topology.statuses}
            before_offset_startup = (
                self._audit_snapshot() if set(endpoints) == set(self._worker_roles) else None
            )
            self._set(
                phase="preparing",
                startup_step=(
                    "inventory"
                    if self._topology.requires_preparation and not self._fss
                    else ("client" if not endpoints else "inference")
                ),
                endpoints=endpoints,
            )
            if self._topology.requires_preparation and not self._fss:
                before_preparation = self._audit_snapshot()
                if not self._defer_inventory:
                    if input_preflight is not None:
                        input_preflight()
                    self._background_result(await self._background_call(
                        self._client.preprocess,
                        self.config.model_id,
                        count=self._inventory_rows,
                    ))
                    if input_preflight is not None:
                        input_preflight()
                after_preparation = self._audit_snapshot()
                with self._lock:
                    self._initial_preparation_audit = {
                        key: max(0, count - before_preparation.get(key, 0))
                        for key, count in after_preparation.items()
                    }
            if input_preflight is not None:
                input_preflight()
            self._model_fingerprint, self.source_lock_digest = self._background_result(await self._background_call(
                self._discover_model_identity
            ))
            if before_offset_startup is not None:
                after_offset_startup = self._audit_snapshot()
                with self._lock:
                    self._initial_preparation_audit = {
                        key: count - before_offset_startup.get(key, 0)
                        for key, count in after_offset_startup.items()
                    }
                    if self._delegated:
                        # Metadata listing performs no worker I/O. These zeros
                        # are known before any request/publication exists.
                        self._initial_preparation_audit.update({
                            f"role_link.{role}.{phase}_{direction}_bytes": 0
                            for role in self._worker_roles
                            for phase in ("setup", "online", "teardown")
                            for direction in ("upload", "download")})
                        if self._replicated:
                            from .replicated_protocol import PEER_COUNTERS
                            self._initial_preparation_audit.update(dict.fromkeys(PEER_COUNTERS, 0))
                        if self._fss:
                            from .fss_protocol import PEER_COUNTERS
                            self._initial_preparation_audit.update(dict.fromkeys(PEER_COUNTERS, 0))
            await asyncio.sleep(0.6)
            if self._stopping.is_set():
                raise RuntimeError("dashboard stopped during startup")
            startup_cpu = self._sample_lifetime_cpu()
            with self._lock:
                self._startup_cpu = startup_cpu
            self._set(
                phase="ready",
                startup_step="ready",
                inventory=(
                    self._client.prepared_inventory_status(self.config.model_id)
                    if self._topology.requires_preparation and not self._fss
                    else {"required": False}
                ),
            )
        except Exception as exc:
            from .planned_client import _OwnedFatalCapsule, _WorkerOutcome, _capture_worker, _settle_owned
            from .benchmark_failure import capture_failure
            diagnosed = _capture_worker(lambda: capture_failure(self))
            def display():
                private = bool(getattr(self, "_input_bindings", ()))
                self._set(phase="error", error="local input startup failed" if private
                          else f"startup failed: {type(exc).__name__}: {exc}")
            displayed = _capture_worker(display)
            outcome = _settle_owned(_WorkerOutcome(error=exc), secondary=(diagnosed, displayed))
        else:
            return
        from .response_execution import _raise_owned_presentation
        _raise_owned_presentation(_OwnedFatalCapsule(outcome))

    def begin(
        self,
        prompt: str | list[dict[str, str]],
        max_output_tokens: int,
        request_id: str | None = None,
        *,
        temperature: float | None = None,
    ) -> str:
        run_id, _ = self._begin_run(prompt, max_output_tokens, request_id, temperature=temperature)
        return run_id

    def _begin_run(self, prompt, max_output_tokens, request_id=None, *, temperature=None):
        """Return the launched run's stable handle; public begin still returns its ID."""
        from .prompt_input import is_token_input, reject_prepared_input
        reject_prepared_input(prompt)
        private_input = is_token_input(prompt)
        admission = getattr(self, "memory_preflight", None)
        if admission is not None and max_output_tokens > admission["estimate"]["max_output_tokens"]:
            raise ValueError("output cap exceeds the memory-admitted workload")
        temperature = _validate_request_temperature(temperature)
        if temperature is None:
            temperature = _validate_request_temperature(getattr(self.config, "temperature", None))
        if getattr(self, "_delegated", False):
            if temperature not in (None, 0):
                raise ValueError("buffered role benchmarking requires fixed-length greedy generation")
            temperature = 0.0
        started_at_ns = time.time_ns()
        started_monotonic_ns = time.monotonic_ns()
        run_id = request_id or "run_" + secrets.token_hex(16)
        if not _RUN_ID.fullmatch(run_id):
            raise ValueError("request_id is invalid")
        if self._asgi_loop is None or self._asgi_loop.is_closed():
            raise RuntimeError("dashboard request loop is unavailable")
        with self._lock:
            for previous_id, previous in tuple(self._run_workers.items()):
                if not previous.is_alive() and previous_id not in self._run_outcomes:
                    self._run_workers.pop(previous_id)
            if self.history is not None and self.history.contains(run_id):
                raise RuntimeError("request_id already belongs to a completed run")
            if self._active_run is not None or self._state["phase"] != "ready":
                raise RuntimeError("prepared inventory is not ready")
            if self._stopping.is_set() or not self._services_healthy():
                raise RuntimeError("benchmark services are not healthy")
            capture = _RunCapture(
                run_id=run_id,
                max_output_tokens=max_output_tokens,
                cold=not self._has_started_run,
                started_at_ns=started_at_ns,
                audit_before={},
                started_monotonic_ns=started_monotonic_ns,
                protocol_start_cursor=0,
                temperature=temperature,
                private_input=private_input,
            )
            self._has_started_run = True
            window = getattr(self, "_benchmark_barrier_window", None)
            if window is not None and (window.run_id != run_id or window.capture is not None):
                # Even a later run that retires before the read returns breaks
                # attribution. Invalidate, never wait for diagnostic I/O.
                self._benchmark_barrier_window = None
            self._active_run = capture
            self._state.update(
                phase="preparing",
                run_id=run_id,
                # Only the owned worker closure receives local token input.
                prompt=None if private_input else prompt,
                text="",
                tokens=0,
                started_at=None,
                first_token_at=None,
                last_token_at=None,
                finished_at=None,
                error=None,
                max_output_tokens=max_output_tokens,
                full_started_at=started_at_ns / 1_000_000_000,
                protocol_start_cursor=capture.protocol_start_cursor,
                preparation_started_at=None,
                preparation_finished_at=None,
                sampling=_sampling_choice(temperature),
                generation=None,
            )
            self._online_traffic_baseline = {}
            self._online_traffic_final = None
            self._preparation_cpu_baseline = None
            self._preparation_online_cpu_final = None
            self._preparation_online_operations = 0
            self._last_privacy_delta = {}
            worker = _RunJob(self, capture, prompt, max_output_tokens)
            self._worker = worker
            self._run_workers[run_id] = worker
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
        # Only a neutral module entry/control pair is queued. The supervisor
        # retains the association between this private owner and the same Root.
        scheduled = _capture_worker(lambda: self._schedule_run(worker))
        if scheduled.error is not None:
            with self._lock:
                worker.launch = _settle_owned(scheduled, secondary=(worker.launch or _WorkerOutcome(),))
        worker.submitted.set()
        return run_id, worker

    def _schedule_run(self, job):
        with self._lock:
            if job.claimed or job.scheduling or job.task is not None or job.retired.is_set():
                return
            job.scheduling = True
        owner = _AsyncTaskOwner(self._drive_run, (job,))
        owner.supervised = True
        owner.loop = self._asgi_loop
        with self._lock:
            job.orchestration = owner
            self._loop_jobs.append(owner)
        owner.submit()
        with self._lock:
            job.scheduling = False

    async def _drive_run(self, job):
        from .planned_client import (_OwnedWaitState, _WorkerOutcome, _capture_async, _capture_worker,
                                     _owned_thread, _settle_owned)
        launch_wait = _OwnedWaitState()
        while not job.submitted.is_set():
            await launch_wait.checkpoint(0.01)
        original_launch = job.launch
        waited = launch_wait.settle(_WorkerOutcome())
        job.launch = _settle_owned(original_launch or _WorkerOutcome(),
            primary=_launch_primary(original_launch),
            secondary=(waited,))
        with self._lock:
            if job.claimed:
                return _WorkerOutcome()
            job.claimed = True

        executed = _WorkerOutcome()

        def invoke():
            nonlocal executed
            self._request_context.active = True
            try:
                from .response_execution import execute_run
                executed = execute_run(self, *job.payload, initial=job.launch)
                return executed
            finally:
                self._request_context.active = False

        transported = await _capture_async(_owned_thread(invoke, cancel=self._stopping.set))
        outcome = transported if transported.error is not None else transported.value
        if not isinstance(outcome, _WorkerOutcome):
            outcome = _WorkerOutcome(error=RuntimeError("response completion missing"))
        outcome = _settle_owned(outcome,
            primary=_launch_primary(original_launch),
            secondary=(executed, job.launch))
        return outcome

    async def _complete_run_job(self, job, outcome):
        """Same Root completion owner, AFTER the request Task has been taken."""
        from .planned_client import _OwnedWaitState, _WorkerOutcome, _capture_async, _capture_worker, _settle_owned
        if job.completion_phase == "waiting":
            waiting = _OwnedWaitState()
            while not job.submitted.is_set():
                await waiting.checkpoint(0.01)
            job.completion_outcome = _settle_owned(outcome,
                primary=_launch_primary(job.launch),
                secondary=(job.launch or _WorkerOutcome(), waiting.settle(_WorkerOutcome())))
            job.completion_phase = "fallback"
        outcome = _settle_owned(job.completion_outcome, secondary=job.completion_failures)
        # Pre-publication failure still belongs to this reserved Root. No
        # request ran in the executor; complete its acquisition/report handoff.
        if job.completion_phase == "fallback" and self._active_run is job.capture and not job.capture.report_attempted:
            from .response_execution import execute_run
            def complete_failed_launch():
                return execute_run(self, *job.payload, initial=outcome)
            if job.completion_owner is None:
                job.completion_owner = _AsyncTaskOwner(self._background_call, (complete_failed_launch,))
                with self._lock:
                    self._loop_jobs.append(job.completion_owner)
            fallback = await job.completion_owner.wait()
            outcome = _settle_owned(outcome, secondary=(fallback,
                fallback.value if isinstance(fallback.value, _WorkerOutcome) else _WorkerOutcome()))
            job.completion_outcome = outcome
            job.completion_phase = "report"
        elif job.completion_phase == "fallback":
            job.completion_phase = "report"
        if job.completion_phase == "report":
            from .response_execution import execute_run
            job.completion_phase = "release"
            if not job.capture.report_attempted:
                # The executor rejected the completion callback. This failed-
                # launch path cannot execute a request body; attempt its report
                # and independent cleanup on the existing loop instead.
                direct = _capture_worker(lambda: execute_run(self, *job.payload, initial=outcome))
                outcome = _settle_owned(outcome, secondary=(direct,
                    direct.value if isinstance(direct.value, _WorkerOutcome) else _WorkerOutcome()))
            job.completion_outcome = outcome
        if job.completion_phase == "release" and job.capture.report_attempted:
            from .response_execution import execute_run
            job.completion_phase = "releasing"
            job.completion_release = _capture_worker(lambda: execute_run(self, *job.payload, _retired=outcome))
        if job.completion_phase == "releasing":
            # The invocation is irreversible; only settlement may resume. Cache
            # survives a settlement failure without replaying execute_run.
            if job.completion_release is None:
                job.completion_release = _WorkerOutcome(error=RuntimeError("dashboard release result unavailable"))
            released = job.completion_release
            outcome = _settle_owned(outcome, secondary=(released,
                released.value if isinstance(released.value, _WorkerOutcome) else _WorkerOutcome()))
            job.completion_outcome = outcome
            job.completion_phase = "handoff" if released.error is None else "blocked"
        if job.completion_phase == "release":
            job.completion_phase = "blocked"
        with self._lock:
            job.outcome = outcome
            self._run_outcomes[job.capture.run_id] = outcome
            if job.completion_phase == "handoff":
                job.payload = None
                job.retired.set()
            else:
                self._lifecycle_outcomes.append(outcome)
            if outcome.error is not None and _dashboard_has_control_flow(outcome):
                self._stopping.set()
        return outcome

    def _execute_run(self, run_id: str, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        from .response_execution import execute_run
        execute_run(self, run_id, prompt, max_output_tokens)

    def _execute_scoped_run(self, run_id: str, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        from .response_execution import execute_prepared_run
        return execute_prepared_run(self, run_id, prompt, max_output_tokens)

    @staticmethod
    def _completed_usage(event: Any) -> tuple[int, int] | None:
        from .response_execution import completed_usage
        return completed_usage(event)

    def _run_chat(self, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        from .response_execution import run_chat
        return run_chat(self, prompt, max_output_tokens)

    def _capture_online_telemetry(self) -> None:
        from pllm.runtime.telemetry import force_flush_telemetry

        with suppress(Exception):
            force_flush_telemetry()
        telemetry = self.store.snapshot()
        audit = self._audit_snapshot()
        with self._lock:
            active_run = getattr(self, "_active_run", None)
            audit_before = active_run.audit_before if active_run is not None else {}
            self._online_traffic_final = {
                "client->inference": float(
                    max(
                        0,
                        audit.get("masked_online_upload_bytes", 0)
                        - audit_before.get("masked_online_upload_bytes", 0),
                    )
                ),
                "inference->client": float(
                    max(
                        0,
                        audit.get("masked_online_download_bytes", 0)
                        - audit_before.get("masked_online_download_bytes", 0),
                    )
                ),
            }
            if getattr(self, "_delegated", False):
                self._online_traffic_final = {
                    edge: (float(audit[key] - audit_before.get(key, 0)) if key in audit else None)
                    for role in self._worker_roles
                    for edge, key in ((f"client->{role}", f"role_link.{role}.online_upload_bytes"),
                                      (f"{role}->client", f"role_link.{role}.online_download_bytes"))}
            preparation_cpu_value = telemetry["services"]["pllm-preparation"].get("cpu_seconds")
            preparation_cpu = (
                None if preparation_cpu_value is None else float(preparation_cpu_value)
            )
            baseline_cpu = self._preparation_cpu_baseline
            self._preparation_online_cpu_final = (
                None
                if baseline_cpu is None or preparation_cpu is None
                else max(0.0, preparation_cpu - baseline_cpu)
            )
            self._preparation_online_operations = max(
                0,
                audit.get("preparation_attempts", 0) - self._preparation_attempts_baseline,
            )

    def _finish_legacy_run(self, finished_at_ns: int, error: Exception | None) -> None:
        self._set(
            finished_at=finished_at_ns / 1_000_000_000,
            error=f"{type(error).__name__}: {error}" if error is not None else None,
        )
        time.sleep(0.6)
        self._capture_online_telemetry()
        client = self._client
        assert client is not None
        inventory = client.prepared_inventory_status(self.config.model_id)
        self._set(
            phase="ready" if error is None and self._services_healthy() else "error",
            inventory=inventory,
        )

    def _finish_run(
        self,
        capture: _RunCapture,
        status: str,
        error: Exception | None,
    ) -> None:
        from .response_execution import finish_run
        return finish_run(self, capture, status, error)

    def snapshot(self, protocol_after: int = 0) -> dict[str, Any]:
        with self._lock:
            state = dict(self._state)
        now = state.get("last_token_at") or state.get("finished_at") or time.time()
        started = state.get("started_at")
        first = state.get("first_token_at")
        state["ttft_seconds"] = first - started if first and started else None
        if getattr(self, "_fss", False):
            state["final_disclosure_seconds"] = state["ttft_seconds"]
            state["ttft_seconds"] = None
        generated_after_first = max(0, int(state.get("tokens", 0)) - 1)
        state["tps"] = (
            generated_after_first / max(0.001, now - first)
            if first and generated_after_first and not getattr(self, "_delegated", False)
            else None
        )
        topology = getattr(self, "_topology", None)
        statuses = () if topology is None else topology.statuses
        state["processes"] = {
            status.role: {"pid": status.pid, "running": status.running} for status in statuses
        }
        audit = self._audit_snapshot()
        with self._lock:
            active_capture = getattr(self, "_active_run", None)
        state["privacy"] = (
            {
                key: max(0, value - active_capture.audit_before.get(key, 0))
                for key, value in audit.items()
            }
            if active_capture is not None
            else getattr(self, "_last_privacy_delta", {})
            if state.get("run_id")
            else audit
        )
        state["privacy_cumulative"] = audit
        protocol_floor = int(state.get("protocol_start_cursor", 0))
        telemetry = self.store.snapshot(max(protocol_after, protocol_floor))
        if self._client is not None:
            inventory = dict(state.get("inventory", {}))
            inventory["burned"] = int(inventory.get("burned", 0)) + self._inventory_burned_total
            inventory["consumed"] = (
                int(inventory.get("consumed", 0)) + self._inventory_consumed_total
            )
            state["inventory"] = inventory
        state["online_traffic"] = self._online_traffic_final or {
            "client->inference": float(state["privacy"].get("masked_online_upload_bytes", 0)),
            "inference->client": float(state["privacy"].get("masked_online_download_bytes", 0)),
        }
        if getattr(self, "_delegated", False) and self._online_traffic_final is None:
            state["online_traffic"] = {
                edge: state["privacy"].get(key)
                for role in self._worker_roles
                for edge, key in ((f"client->{role}", f"role_link.{role}.online_upload_bytes"),
                                  (f"{role}->client", f"role_link.{role}.online_download_bytes"))}
        preparation_cpu_value = telemetry["services"]["pllm-preparation"].get("cpu_seconds")
        preparation_cpu = None if preparation_cpu_value is None else float(preparation_cpu_value)
        state["preparation_online_cpu_seconds"] = (
            self._preparation_online_cpu_final
            if self._preparation_online_cpu_final is not None
            else None
            if self._preparation_cpu_baseline is None or preparation_cpu is None
            else max(0.0, preparation_cpu - self._preparation_cpu_baseline)
        )
        state["preparation_online_operations"] = self._preparation_online_operations
        telemetry["services"].setdefault("pllm-client", {})["status"] = "live"
        for service, role in (
            ("pllm-preparation", "preparation"),
            ("pllm-inference", "inference"),
        ):
            process = state["processes"].get(role)
            status = "live" if process and process["running"] else "offline"
            telemetry["services"].setdefault(service, {})["status"] = status
        return {"run": state, "otel": telemetry}

    @property
    def owned_provider_retirement(self) -> dict[str, Any]:
        from ._retirement_observation import UNAVAILABLE, report

        try:
            with self._lock:
                topology = self._topology
                snapshot = getattr(topology, "_retirement_snapshot", UNAVAILABLE)
                matched = (topology is not None and id(topology) == self._topology_close_identity
                           and snapshot is self._topology_close_snapshot)
                outcome = self._topology_close_outcome if matched else "incomplete"
                if not matched:
                    snapshot = UNAVAILABLE
            # The topology retains only immutable scalar bytes for transfer.
            return report(snapshot, outcome,
                          topology_error=getattr(topology, "_retirement_close_error", False))
        except BaseException:
            return report(UNAVAILABLE)

    def _settle_stop_outcome(self, outcome):
        """Shared stop primary is sticky; later faults only add lifetime history."""
        from .planned_client import _WorkerOutcome, _settle_owned
        if self._stop_primary is None:
            for previous in (self._stop_outcome, *self._stop_failures, outcome):
                selected = _launch_primary(previous)
                if selected is not None:
                    self._stop_primary = selected
                    break
        settled = _settle_owned(self._stop_outcome or _WorkerOutcome(),
            primary=self._stop_primary, secondary=(*self._stop_failures, outcome))
        # Preserve the selected transport envelope if historical originals were
        # imported; never promote an external original over that fresh envelope.
        selected = _launch_primary(settled)
        if selected is not None:
            self._stop_primary = selected
        return settled

    async def stop(self) -> None:
        from .planned_client import (_OwnedFatalCapsule, _OwnedWaitState, _WorkerOutcome,
                                     _capture_async, _settle_owned)
        waiting = _OwnedWaitState()
        while True:
            with self._lock:
                self._stopping.set()
                if not self._stop_active and self._stop_phase in {"completed", "blocked"}:
                    outcome = self._stop_outcome or _WorkerOutcome()
                    break
                leader = not self._stop_active
                if leader:
                    # An idle unfinished phase is recoverable. Followers claim
                    # custody atomically, rather than treating a failed attempt
                    # as completed resource shutdown.
                    self._stop_active = True
                    self._stop_started = True
            if not leader:
                await waiting.checkpoint(0.01)
                continue
            try:
                stop_cache = self._new_transport_cache()
                outcome = _lifecycle_carrier(await _capture_async(self._stop_owned_resources(waiting)),
                                             cache=stop_cache)
                outcome = self._settle_stop_outcome(outcome)
                self._stop_outcome = outcome
                if outcome.error is not None:
                    with self._lock:
                        self._lifecycle_outcomes.append(outcome)
                    self._stop_failures.append(outcome)
            except BaseException as error:
                # Settlement/bookkeeping failures also become a shared attempt
                # result; the finally below always relinquishes coordination.
                failed = _WorkerOutcome(error=error)
                self._stop_failures.append(failed)
                outcome = self._settle_stop_outcome(failed)
                self._stop_outcome = outcome
                self._stop_failures.append(outcome)
                with self._lock:
                    self._lifecycle_outcomes.append(outcome)
            finally:
                # Relinquish coordination, not responsibility for recoverable
                # phases. Yield below so a waiting follower can claim custody.
                with self._lock:
                    self._stop_active = False
                    self._stop_started = self._stop_phase == "completed"
            if self._stop_phase not in {"completed", "blocked"}:
                await waiting.checkpoint(0.01)
        await waiting.completion_checkpoint()
        outcome = waiting.settle(outcome) if waiting.primary is not None or waiting.failures else outcome
        if outcome.error is not None:
            from .response_execution import _raise_owned_presentation
            _raise_owned_presentation(_OwnedFatalCapsule(outcome))

    async def _stop_owned_resources(self, state):
        from .planned_client import (_OwnedFatalCapsule, _OwnedWaitState, _WorkerOutcome,
                                     _capture_async, _capture_worker, _owned_thread,
                                     _settle_owned)
        failures = self._stop_failures
        # Unblock startup first. Cancellation is a request, never quiescence.
        startup = self._startup_owner
        if self._stop_phase == "unblock":
            self._stop_phase = "inventory"
            if startup is not None and self._startup_outcome is None:
                failures.append(_capture_worker(startup._cancel_published))
        if self._stop_resources is None:
            self._stop_resources = ({}, [], set(), {})
        acquired, entries, reconciled, dependent = self._stop_resources
        if self._stop_phase == "inventory":
            # Each getter is an independent acquisition; failed custody stays rooted.
            for name in ("_memory_guard", "_topology", "_client", "_temporary"):
                if name not in acquired:
                    item = _capture_worker(lambda name=name: getattr(self, name, None))
                    acquired[name] = item
                    failures.append(item)
            self._stop_phase = "initial_closes"

        async def close_owner(entry):
            # Method lookup belongs INSIDE capture, not argument evaluation.
            def close():
                with entry["lock"]:
                    if entry["rejected"] or entry["attempted"]:
                        return None
                    entry["attempted"] = True
                value = entry["owner"].close()
                entry["closed"] = True
                return value
            async def launch():
                return await _owned_thread(close, cancel=lambda: None)
            close_cache = self._new_transport_cache()
            result = _lifecycle_carrier(await _capture_async(launch()), cache=close_cache)
            with entry["lock"]:
                fallback = not entry["attempted"]
                if fallback:
                    # Revoke the callback before any direct call. An ambiguously
                    # accepted executor callback can no longer call owner.close.
                    entry["rejected"] = True
                    entry["attempted"] = True
            if fallback:
                def direct_close():
                    value = entry["owner"].close()
                    entry["closed"] = True
                    return value
                direct = _capture_worker(direct_close)
                result = _settle_owned(result, secondary=(direct,))
            entry["outcome"] = result
            if entry["provider"]:
                self._topology_close_outcome = "completed" if entry["closed"] else "error"
                def retain_snapshot():
                    from ._retirement_observation import MAX_SUMMARY_BYTES
                    snapshot = getattr(entry["owner"], "_retirement_snapshot", None)
                    self._topology_close_snapshot = (snapshot if type(snapshot) is bytes
                        and len(snapshot) <= MAX_SUMMARY_BYTES else None)
                result = _settle_owned(result, secondary=(_capture_worker(retain_snapshot),))
            return result

        async def launch_closes(inventory):
            added = []
            for name, provider in (("_topology", True), ("_client", False)):
                acquisition = inventory[name]
                if acquisition.error is not None or acquisition.value is None:
                    continue
                owner = acquisition.value
                if any(entry["owner"] is owner for entry in entries):
                    continue
                entry = dict(owner=owner, provider=provider, attempted=False,
                             closed=False, outcome=None, task=None,
                             lock=threading.Lock(), rejected=False)
                entries.append(entry)
                if provider:
                    self._topology_close_identity = id(owner)
                    self._topology_close_outcome = "incomplete"
                    self._topology_close_snapshot = None
                added.append(entry)
            # Resume publication of previously rooted entries after a fault.
            added = [entry for entry in entries if not entry.get("publication_finished")]
            for entry in added:
                if entry["task"] is None:
                    entry["task"] = _AsyncTaskOwner(close_owner, (entry,))
                task = entry["task"]
                with self._lock:
                    if task not in self._loop_jobs:
                        self._loop_jobs.append(task)
                task.submit()
            # Pump EVERY independent close before waiting for any retirement.
            while True:
                undecided = False
                for entry in added:
                    task = entry["task"]
                    await task.publish_after_checkpoint(state)
                    with task.control.lock:
                        undecided |= not (task.control.published or task.control.aborted)
                if not undecided:
                    break
                await state.checkpoint(0.01)
            for entry in added:
                task = entry["task"]
                with task.control.lock:
                    aborted = task.control.aborted
                if aborted and not entry["attempted"]:
                    # Aborted payload cannot run later. Actual ambiguous Task
                    # custody remains rooted; this is NOT its retirement proof.
                    fallback_cache = self._new_transport_cache()
                    failures.append(_lifecycle_carrier(await _capture_async(close_owner(entry)),
                                                        cache=fallback_cache))
                entry["publication_finished"] = True

        if self._stop_phase == "initial_closes":
            await launch_closes(acquired)
            self._stop_phase = "startup"
        if self._stop_phase == "startup":
            if startup is not None:
                # Cached outcome alone never substitutes for actual Task retirement.
                started = await startup.wait()
                if started is not startup.cached_final and started.error is not None:
                    state.fail(started)
                if self._startup_outcome is None:
                    self._startup_outcome = startup.cached_final or started
                    self._lifecycle_outcomes.append(self._startup_outcome)
            self._stop_phase = "final_inventory"
        # Startup is now physically quiescent. Reconcile successful acquisitions
        # for late handoff; a failed getter is never implicitly retried.
        if self._stop_phase == "final_inventory":
            for name, previous in tuple(acquired.items()):
                if previous.error is None and name not in reconciled:
                    current = _capture_worker(lambda name=name: getattr(self, name, None))
                    failures.append(current)
                    acquired[name] = current
                    reconciled.add(name)
            self._stop_phase = "late_closes"
        if self._stop_phase == "late_closes":
            await launch_closes(acquired)
            self._stop_phase = "close_retirement"
        if self._stop_phase == "close_retirement":
            for entry in entries:
                if not entry.get("collected"):
                    result = await entry["task"].wait()
                    self._retain_async_transport(entry["task"])
                    if result is not entry["task"].cached_final and result.error is not None:
                        state.fail(result)
                    failures.append(entry["task"].cached_final or result)
                    entry["collected"] = True
            self._stop_phase = "requests"

        # Cancellation never authorizes dependent directory/guard release.
        while self._stop_phase == "requests":
            # Shutdown drives recovery even after supervisor has failed.
            await self._recover_lifecycle_jobs()
            with self._lock:
                owners = tuple(self._loop_jobs)
            pending_owners = False
            for owner in owners:
                if owner is startup:
                    continue
                async def pump(owner=owner):
                    owner.submit()
                    await owner.publish_after_checkpoint(state)
                    return owner.poll_retirement()
                poll_cache = self._new_transport_cache()
                pumped = _lifecycle_carrier(await _capture_async(pump()), cache=poll_cache)
                if pumped.error is not None:
                    failures.append(pumped)
                # Coordination owners await stop itself. Keep them rooted and
                # pump publication, but join them only in the final drain.
                if not owner.stop_dependent:
                    pending_owners |= pumped.error is not None or not pumped.value
                self._release_empty_transport_poll(poll_cache, pumped)
            with self._lock:
                blocked = (any(item.error is not None for item in acquired.values())
                    or any(not entry["closed"] for entry in entries)
                    or any(job.completion_phase == "blocked" for job in self._run_workers.values()))
                pending = (pending_owners or any(job.is_alive() for job in self._run_workers.values()) or any(
                    not job["consumed"] and job["delivered"] is None and (
                        job["completion"] is None or not job["completion"].done())
                    for job in self._background_jobs))
            if blocked:
                self._stop_phase = "blocked"
                return self._settle_stop_outcome(_WorkerOutcome(
                    error=RuntimeError("dashboard stop retains unretired resources")))
            if not pending:
                self._stop_phase = "dependent"
                break
            await state.checkpoint(0.01)
        temporary = acquired["_temporary"].value
        guard = acquired["_memory_guard"].value
        if temporary is not None and (acquired["_topology"].value is None
                or self._topology_close_outcome == "completed"):
            if "temporary" not in dependent:
                dependent["temporary"] = _capture_worker(lambda: temporary.cleanup())
                failures.append(dependent["temporary"])
        if guard is not None and "guard" not in dependent:
            dependent["guard"] = _capture_worker(lambda: guard.close())
            failures.append(dependent["guard"])
        # An unsuccessful dependent retirement is still owned, not a finished
        # stop. Do not retry a failed getter/call or advertise a refunded owner.
        if any(item.error is not None for item in dependent.values()):
            self._stop_phase = "blocked"
            return self._settle_stop_outcome(_WorkerOutcome())
        outcome = self._settle_stop_outcome(_WorkerOutcome())
        with self._lock:
            self._stop_phase = "completed"
            self._stop_finished.set()
        return outcome

    def has_live_worker(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()


async def _bounded_body(request: Request, maximum: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > maximum:
                raise HTTPException(status_code=413, detail="request body is too large")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid content-length") from exc
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > maximum:
            raise HTTPException(status_code=413, detail="request body is too large")
        chunks.append(chunk)
    return b"".join(chunks)


def _loopback_request(request: Request, port: int) -> bool:
    try:
        host = urlsplit(f"http://{request.headers['host']}")
        if host.hostname not in {"127.0.0.1", "localhost", "::1"}:
            return False
        if host.port not in {None, port}:
            return False
        origin_value = request.headers.get("origin")
        if origin_value is None:
            return True
        origin = urlsplit(origin_value)
        return (
            origin.scheme == "http"
            and origin.hostname in {"127.0.0.1", "localhost", "::1"}
            and (origin.port or 80) == port
        )
    except (KeyError, ValueError):
        return False


def create_dashboard_app(config: DashboardConfig) -> FastAPI:
    store = OTelStore()
    history = BenchmarkHistory(config.history_path)
    runtime = DashboardRuntime(config, store, history)
    assets = Path(__file__).resolve().parent.parent / "dashboard"

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        from .planned_client import (_OwnedFatalCapsule, _OwnedWaitState, _WorkerOutcome, _capture_async,
                                     _capture_worker, _drain_owned, _settle_owned)

        async def start():
            async def invoke():
                return await runtime.start()
            startup_cache = runtime._new_transport_cache()
            outcome = _lifecycle_carrier(await _capture_async(invoke()), cache=startup_cache)
            if outcome.error is not None:
                displayed = _capture_worker(lambda: runtime._set(phase="error", error="dashboard startup failed"))
                outcome = _settle_owned(outcome, secondary=(displayed,))
            return outcome

        # Each neutral owner is durable before creation. Its trampoline captures
        # the WHOLE coroutine, including startup bookkeeping/getter failures.
        startup = _AsyncTaskOwner(start)
        runtime._loop_jobs.append(startup)
        runtime._startup_owner = startup
        supervisor = _AsyncTaskOwner(lambda: runtime._supervise_lifecycle())
        supervisor.stop_dependent = True
        runtime._supervisor_owner = supervisor
        runtime._loop_jobs.append(supervisor)
        startup.submit()
        supervisor.submit()
        boot = _OwnedWaitState()
        while True:
            await startup.publish_after_checkpoint()
            await supervisor.publish_after_checkpoint()
            if boot.primary is not None or boot.failures:
                startup._cancel_published()
                supervisor._cancel_published()
            with startup.control.lock:
                start_decided = startup.control.published or startup.control.aborted
            with supervisor.control.lock:
                supervise_decided = supervisor.control.published or supervisor.control.aborted
            if start_decided and supervise_decided:
                break
            await boot.checkpoint(0.01)
        creation_failed = startup.control.aborted or supervisor.control.aborted
        body = _WorkerOutcome()
        if not creation_failed:
            try:
                yield
            except BaseException as error:
                body_cache = runtime._new_transport_cache()
                body = _lifecycle_carrier(_WorkerOutcome(error=error), cache=body_cache)
        # All framework delivery happens below, OUTSIDE active handlers. Child
        # Tasks only ever return private carriers, including KeyboardInterrupt.
        cancelled = _capture_worker(startup._cancel_published)
        stop_cache = runtime._new_transport_cache()
        stopped = _lifecycle_carrier(await _capture_async(runtime.stop()), cache=stop_cache)
        started = runtime._startup_outcome
        runtime._supervisor_stopped = True
        supervised = await supervisor.wait()
        with runtime._lock:
            runtime._lifecycle_outcomes.extend((boot.settle(body), stopped, cancelled, supervised))
        drain_cache = runtime._new_transport_cache()
        drained = _lifecycle_carrier(await _capture_async(runtime._retire_lifecycle(take=False)),
                                     cache=drain_cache)
        closed = _capture_worker(lambda: history.close())
        with runtime._lock:
            runtime._lifecycle_outcomes.extend((drained, closed))
        if creation_failed:
            # Never reach ASGI's "generator did not yield" presentation, and
            # never consume the private lifecycle owner's originals here.
            outcome = _settle_owned(_WorkerOutcome(), secondary=(boot.settle(body),
                stopped, started or _WorkerOutcome(), cancelled, supervised, drained, closed))
            from .response_execution import _raise_owned_presentation
            _raise_owned_presentation(_OwnedFatalCapsule(outcome))
        if runtime._request_shutdown is None:
            retired_cache = runtime._new_transport_cache()
            retired = await _capture_async(runtime._retire_lifecycle())
            outcome = _lifecycle_carrier(retired, cache=retired_cache)
            if outcome.error is not None:
                from .response_execution import _raise_owned_presentation
                _raise_owned_presentation(_OwnedFatalCapsule(outcome))

    app = FastAPI(title="PLLM Live Protocol", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.dashboard_runtime = runtime
    app.state.benchmark_history = history

    @app.middleware("http")
    async def enforce_loopback_boundary(request: Request, call_next: Any) -> Response:
        if not _loopback_request(request, config.port):
            return Response("loopback origin required", status_code=403)
        if request.url.path in {"/v1/metrics", "/v1/traces"} and not secrets.compare_digest(
            request.headers.get("x-pllm-otel-token", ""), config.otel_token
        ):
            return Response("invalid telemetry credential", status_code=401)
        return await call_next(request)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(assets / "index.html")

    @app.get("/assets/{name}")
    async def asset(name: str) -> FileResponse:
        if name not in {"app.js", "style.css"}:
            raise HTTPException(status_code=404)
        return FileResponse(assets / name)

    @app.get("/api/config")
    async def dashboard_config() -> dict[str, Any]:
        return {
            "model_id": config.model_id,
            "default_max_output_tokens": config.default_max_output_tokens,
            "history_limit": MAX_LIMIT,
        }

    @app.get("/api/snapshot")
    async def snapshot(protocol_after: int = 0) -> dict[str, Any]:
        return runtime.snapshot(protocol_after)

    @app.get("/api/runs")
    async def runs(
        limit: int = Query(default=50, ge=1, le=MAX_LIMIT),
        model_id: str | None = None,
        status: str | None = None,
        context_tokens: int | None = Query(default=None, ge=0),
        min_context_tokens: int | None = Query(default=None, ge=0),
        max_context_tokens: int | None = Query(default=None, ge=0),
        cold: bool | None = None,
        before_started_at_ns: int | None = Query(default=None, gt=0),
        before_run_id: str | None = Query(default=None, min_length=1, max_length=128),
    ) -> dict[str, Any]:
        if (
            min_context_tokens is not None
            and max_context_tokens is not None
            and min_context_tokens > max_context_tokens
        ):
            raise HTTPException(
                status_code=400,
                detail="min_context_tokens cannot exceed max_context_tokens",
            )
        if (before_started_at_ns is None) != (before_run_id is None):
            raise HTTPException(
                status_code=400,
                detail="both pagination cursor fields are required",
            )
        try:
            records = history.list(
                limit=limit,
                model_id=model_id,
                status=status,
                context_tokens=context_tokens,
                min_context_tokens=min_context_tokens,
                max_context_tokens=max_context_tokens,
                cold=cold,
                before_started_at_ns=before_started_at_ns,
                before_run_id=before_run_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        next_cursor = None
        if len(records) == limit:
            last = records[-1]
            next_cursor = {
                "before_started_at_ns": int(last["timestamps"]["started_at_ns"]),
                "before_run_id": str(last["run_id"]),
            }
        return {
            "schema_version": SCHEMA_VERSION,
            "runs": records,
            "next_cursor": next_cursor,
        }

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        record = history.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="benchmark run not found")
        return record

    @app.post("/api/run", status_code=202)
    async def run(request: Request) -> dict[str, Any]:
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != (
            "application/json"
        ):
            raise HTTPException(status_code=415, detail="application/json is required")
        try:
            body = json.loads(await _bounded_body(request, 20_000))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        if set(body).difference({"prompt", "max_output_tokens", "request_id", "temperature"}):
            raise HTTPException(status_code=400, detail="JSON body contains unsupported fields")
        prompt_value = body.get("prompt", "")
        from .benchmark_context import validate_context
        try:
            prompt = validate_context(prompt_value.strip() if isinstance(prompt_value, str) else prompt_value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        maximum_value = body.get("max_output_tokens", config.default_max_output_tokens)
        if type(maximum_value) is not int:
            raise HTTPException(status_code=400, detail="max_output_tokens must be an integer")
        maximum = maximum_value
        if not 1 <= maximum <= 512:
            raise HTTPException(
                status_code=400, detail="max_output_tokens must be between 1 and 512"
            )
        request_id = body.get("request_id")
        if request_id is not None and (
            not isinstance(request_id, str) or not _RUN_ID.fullmatch(request_id)
        ):
            raise HTTPException(status_code=400, detail="request_id is invalid")
        try:
            temperature = _validate_request_temperature(body.get("temperature"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            options = {"temperature": temperature} if temperature is not None else {}
            run_id = runtime.begin(prompt, maximum, request_id, **options)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "status": "started",
            "run_id": run_id,
            "protocol_cursor": store.protocol_cursor(),
        }

    @app.post("/v1/metrics")
    async def metrics(request: Request) -> Response:
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != (
            "application/x-protobuf"
        ):
            raise HTTPException(status_code=415, detail="protobuf body is required")
        try:
            store.ingest_metrics(await _bounded_body(request, 16 * 1024 * 1024))
        except (ValueError, DecodeError) as exc:
            raise HTTPException(status_code=400, detail="invalid metrics payload") from exc
        return Response(
            ExportMetricsServiceResponse().SerializeToString(),
            media_type="application/x-protobuf",
        )

    @app.post("/v1/traces")
    async def traces(request: Request) -> Response:
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != (
            "application/x-protobuf"
        ):
            raise HTTPException(status_code=415, detail="protobuf body is required")
        try:
            store.ingest_traces(await _bounded_body(request, 16 * 1024 * 1024))
        except (ValueError, DecodeError) as exc:
            raise HTTPException(status_code=400, detail="invalid traces payload") from exc
        return Response(
            ExportTraceServiceResponse().SerializeToString(),
            media_type="application/x-protobuf",
        )

    return app


def run_dashboard(args: Any) -> None:
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("benchmark dashboard must bind to a loopback host")
    if not 1 <= args.port <= 65_535:
        raise SystemExit("--port must be between 1 and 65535")
    if not 1 <= args.max_output_tokens <= 512:
        raise SystemExit("--max-output-tokens must be between 1 and 512")
    experiment = None
    experiment_config = getattr(args, "experiment_config", None)
    if experiment_config is not None:
        from pllm.configuration import load_configuration

        experiment = load_configuration(experiment_config)
        experiment.resolve()
        if args.tiny:
            raise SystemExit("--experiment-config cannot be combined with --tiny")
        args.model = experiment.pipeline.model.source
        args.model_id = args.model
    model: Path | str | None = None
    if not args.tiny:
        candidate = Path(args.model).expanduser()
        model = candidate.resolve() if candidate.exists() else args.model
    model_id = args.model_id or ("pllm-benchmark-tiny" if args.tiny else str(args.model))
    config = DashboardConfig(
        host=args.host,
        port=args.port,
        model_path=model,
        model_id=model_id,
        default_max_output_tokens=args.max_output_tokens,
        history_path=getattr(args, "history_db", None),
        startup_inventory_rows=getattr(args, "startup_inventory_rows", None),
        experiment=experiment,
    )
    dashboard_origin = _http_origin(args.host, args.port)
    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = dashboard_origin
    os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"x-pllm-otel-token={config.otel_token}"
    # Child roles override this to 500 ms after the collector is listening.
    os.environ["OTEL_METRIC_EXPORT_INTERVAL"] = "2000"
    os.environ["OTEL_SERVICE_NAME"] = "pllm-client"
    from pllm.runtime.telemetry import configure_telemetry, shutdown_telemetry

    configure_telemetry("pllm-client", shutdown_on_exit=False)
    if not args.no_open:
        threading.Timer(1.0, webbrowser.open, args=(dashboard_origin,)).start()
    import uvicorn

    dashboard_app = create_dashboard_app(config)

    class DashboardServer(uvicorn.Server):
        _flushing = False
        _flush_task = None
        _flush_outcome = None

        def handle_exit(self, sig: int, frame: Any) -> None:
            from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
            if self._flushing:
                repeated = _capture_worker(lambda: super(DashboardServer, self).handle_exit(sig, frame))
                self._flush_outcome = _settle_owned(self._flush_outcome or _WorkerOutcome(), secondary=(repeated,))
                return
            self._flushing = True
            # Unblock ASGI shutdown now; synchronous signal code only registers
            # a private owner. Its supervisor later queues neutral control.
            exited = _capture_worker(lambda: super(DashboardServer, self).handle_exit(sig, frame))
            def register():
                owner = _AsyncTaskOwner(self._flush_then_exit, (sig, None))
                owner.supervised = True
                owner.stop_dependent = True
                self._flush_task = owner
                dashboard_app.state.dashboard_runtime._loop_jobs.append(owner)
            registered = _capture_worker(register)
            self._flush_outcome = _settle_owned(self._flush_outcome or _WorkerOutcome(),
                secondary=(exited, registered))

        async def _flush_then_exit(self, sig: int, frame: Any) -> None:
            from .planned_client import _WorkerOutcome, _capture_async, _capture_worker, _settle_owned
            runtime = dashboard_app.state.dashboard_runtime
            outcome = _WorkerOutcome()
            try:
                stop_cache = runtime._new_transport_cache()
                stopped = _lifecycle_carrier(await _capture_async(runtime.stop()), cache=stop_cache)
                outcome = _settle_owned(outcome, secondary=(stopped,))
                telemetry_owner = _AsyncTaskOwner(runtime._background_call, (shutdown_telemetry,))
                runtime._loop_jobs.append(telemetry_owner)
                flushed = await _capture_async(telemetry_owner.wait(deadline=time.monotonic() + 5))
                if flushed.error is None:
                    # Carrier inspection only: never raise fatal in detached task.
                    outcome = _settle_owned(outcome, secondary=(flushed.value,))
                else:
                    outcome = _settle_owned(outcome, secondary=(flushed,))
            finally:
                # First signal already reached Uvicorn. Repeating it here would
                # incorrectly turn one SIGINT into force_exit.
                self._flush_outcome = _settle_owned(outcome,
                    secondary=(self._flush_outcome or _WorkerOutcome(),))
            return self._flush_outcome

    server = DashboardServer(
        uvicorn.Config(
            dashboard_app,
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    )
    runtime = dashboard_app.state.dashboard_runtime
    runtime._request_shutdown = lambda: setattr(server, "should_exit", True)
    from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
    primary = None
    try:
        server.run()
    except BaseException as error:
        primary = error
    retired_cache = runtime._new_transport_cache()
    retired = _capture_worker(runtime._take_lifecycle_outcome)
    outcome = _lifecycle_carrier(retired, cache=retired_cache)
    flush = server._flush_outcome or _WorkerOutcome()
    boundary_cache = runtime._new_transport_cache()
    _raise_dashboard_boundary(_settle_owned(outcome, primary=primary, secondary=(flush,)),
                               cache=boundary_cache)
