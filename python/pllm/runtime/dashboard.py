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
    BenchmarkRun,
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


class _IncompleteResponseError(RuntimeError):
    pass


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
        self._background_threads: set[threading.Thread] = set()
        self._last_privacy_delta: dict[str, int] = {}
        self._initial_preparation_audit: dict[str, int] | None = None
        self._cold_cpu_start_ns: int | None = None
        self._role_births: dict[str, tuple[int, float]] = {}
        self._startup_cpu: dict[str, float | None] | None = None
        self._cold_first_response_cpu: dict[str, float | None] | None = None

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
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()

        def deliver(result: Any, error: BaseException | None) -> None:
            if future.done():
                return
            if error is None:
                future.set_result(result)
            else:
                future.set_exception(error)

        def invoke() -> None:
            result: Any = None
            error: BaseException | None = None
            try:
                result = callback(*args, **kwargs)
            except BaseException as exc:
                error = exc
            finally:
                with self._lock:
                    self._background_threads.discard(thread)
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(deliver, result, error)

        thread = threading.Thread(target=invoke, name="pllm-dashboard-call", daemon=True)
        with self._lock:
            self._background_threads.add(thread)
        thread.start()
        return await future

    def _set(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def _audit_snapshot(self) -> dict[str, int]:
        client = self._client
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
            self.memory_preflight = await asyncio.to_thread(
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
            )
            require_admission(self.memory_preflight)
            if self._delegated:
                from .benchmark_delegated import inspect_runtime

                self._runtime_contract, _ = await asyncio.to_thread(inspect_runtime, experiment)
            if self._stopping.is_set():
                return
            use_docker = self.memory_preflight["selected_backend"] == "docker"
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
            await asyncio.to_thread(self._topology.start)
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

                capacity = experiment.pipeline.components["linear"].params.get("capacity", "capsule")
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
            self._client = self._topology.client(**client_options)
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
                    await self._background_call(
                        self._client.preprocess,
                        self.config.model_id,
                        count=self._inventory_rows,
                    )
                after_preparation = self._audit_snapshot()
                with self._lock:
                    self._initial_preparation_audit = {
                        key: max(0, count - before_preparation.get(key, 0))
                        for key, count in after_preparation.items()
                    }
            self._model_fingerprint, self.source_lock_digest = await self._background_call(
                self._discover_model_identity
            )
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
            from .benchmark_failure import capture_failure
            capture_failure(self)
            self._set(phase="error", error=f"startup failed: {type(exc).__name__}: {exc}")

    def begin(
        self,
        prompt: str | list[dict[str, str]],
        max_output_tokens: int,
        request_id: str | None = None,
        *,
        temperature: float | None = None,
    ) -> str:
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
        with self._lock:
            if self.history is not None and self.history.contains(run_id):
                raise RuntimeError("request_id already belongs to a completed run")
            if self._state["phase"] != "ready":
                raise RuntimeError("prepared inventory is not ready")
            if self._stopping.is_set() or not self._services_healthy():
                raise RuntimeError("benchmark services are not healthy")
            capture = _RunCapture(
                run_id=run_id,
                max_output_tokens=max_output_tokens,
                cold=not self._has_started_run,
                started_at_ns=started_at_ns,
                audit_before=self._audit_snapshot(),
                started_monotonic_ns=started_monotonic_ns,
                protocol_start_cursor=self.store.protocol_cursor(),
                temperature=temperature,
            )
            if self._topology is not None and {
                status.role for status in self._topology.statuses
            } in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"}, {"worker_a", "worker_b", "dealer"}):
                try:
                    capture.worker_metrics_before = self._topology.worker_process_metrics()
                except (httpx.HTTPError, ValueError, RuntimeError):
                    capture.worker_metrics_before = None
            roles = (
                ("client", *(status.role for status in self._topology.statuses))
                if self._topology is not None
                else ("client",)
            )
            self.store.begin_run_window(run_id, roles=roles)
            self._has_started_run = True
            self._active_run = capture
            self._state.update(
                phase="preparing",
                run_id=run_id,
                prompt=prompt,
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
            worker = threading.Thread(
                target=self._execute_run,
                args=(run_id, prompt, max_output_tokens),
                daemon=True,
                name="pllm-dashboard-chat",
            )
            self._worker = worker
            worker.start()
        return run_id

    def _execute_run(self, run_id: str, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        assert self._client is not None
        capture = self._active_run
        if capture is None or capture.run_id != run_id:
            return
        # Counting owns and retires its own tokenizer before execution borrows one.
        # One worker still owns admission through stream closure.
        preflight_complete = False
        try:
            admission = getattr(self, "memory_preflight", None)
            if admission is not None:
                from .client import ProtocolError

                try:
                    count = self._client._core._response_input_tokens(self.config.model_id, prompt)
                except ProtocolError as exc:
                    exc.annotate_request_failure({"stage": "input_count", "role": "client",
                                                 "code": "input_count_failed", "http_status": None})
                    raise
                if count > admission["estimate"]["max_input_tokens"]:
                    raise ValueError("input exceeds the memory-admitted workload")
            preflight_complete = True
            with self._client.tokenizer_scope():
                self._execute_scoped_run(run_id, prompt, max_output_tokens)
        except Exception as exc:
            from .benchmark_failure import capture_failure
            capture_failure(self, phase="request", error=exc)
            capture = self._active_run
            if capture is not None and capture.run_id == run_id:
                if not preflight_complete:
                    if capture.preparation_finished_at_ns is None:
                        capture.preparation_finished_at_ns = time.time_ns()
                    capture.finished_at_ns = time.time_ns()
                    capture.finished_monotonic_ns = time.monotonic_ns()
                self._finish_run(capture, "failed", exc)

    def _execute_scoped_run(self, run_id: str, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        assert self._client is not None
        capture = self._active_run
        if capture is None or capture.run_id != run_id:
            return
        try:
            if self._topology is not None and self._topology.requires_preparation and not getattr(self, "_fss", False):
                capture.preparation_started_at_ns = time.time_ns()
                capture.preparation_started_monotonic_ns = time.monotonic_ns()
                self._set(preparation_started_at=capture.preparation_started_at_ns / 1_000_000_000)
                previous_inventory = self._client.prepared_inventory_status(self.config.model_id)
                (
                    capture.inventory_consumed_before,
                    capture.inventory_burned_before,
                ) = self._inventory_totals(previous_inventory)
                required = self._client.prepared_rows_for_response(
                    prompt,
                    max_output_tokens,
                    model=self.config.model_id,
                )
                capture.inventory_required = int(required)
                capture.input_tokens = max(0, required - max(0, max_output_tokens - 1))
                admission = getattr(self, "memory_preflight", None)
                if admission is not None and capture.input_tokens > admission["estimate"]["max_input_tokens"]:
                    raise ValueError("input exceeds the memory-admitted workload")
                preparation = self._client.prepare_response(prompt, max_output_tokens, model=self.config.model_id) or {}
                capture.inventory_generated = max(0, int(preparation.get("generated", 0)))
                current_inventory = self._client.prepared_inventory_status(self.config.model_id)
                same_inventory = current_inventory.get("id") == previous_inventory.get("id")
                if not same_inventory:
                    self._inventory_burned_total += int(previous_inventory.get("burned", 0))
                    self._inventory_consumed_total += int(previous_inventory.get("consumed", 0))
                if same_inventory:
                    capture.inventory_reused = min(
                        required,
                        max(0, int(previous_inventory.get("available", 0))),
                    )
                (
                    capture.inventory_consumed_before,
                    capture.inventory_burned_before,
                ) = self._inventory_totals(current_inventory)
                capture.preparation_finished_at_ns = time.time_ns()
                capture.preparation_finished_monotonic_ns = time.monotonic_ns()
                self._set(
                    preparation_finished_at=(capture.preparation_finished_at_ns / 1_000_000_000)
                )
            else:
                current_inventory = {"required": False}

            time.sleep(0.6)
            telemetry = self.store.snapshot()
            capture.online_started_at_ns = time.time_ns()
            capture.online_started_monotonic_ns = time.monotonic_ns()
            audit = self._audit_snapshot()
            preparation_cpu = telemetry["services"]["pllm-preparation"].get("cpu_seconds")
            with self._lock:
                self._online_traffic_baseline = dict(telemetry["traffic"])
                self._preparation_cpu_baseline = (
                    None if preparation_cpu is None else float(preparation_cpu)
                )
                self._preparation_attempts_baseline = audit.get("preparation_attempts", 0)
                self._online_traffic_final = None
                self._preparation_online_cpu_final = None
                self._preparation_online_operations = 0
                self._state.update(
                    phase="online",
                    started_at=capture.online_started_at_ns / 1_000_000_000,
                    inventory=current_inventory,
                )
        except Exception as exc:
            from .benchmark_failure import capture_failure
            capture_failure(self, phase="request", error=exc)
            if capture.preparation_finished_at_ns is None:
                capture.preparation_finished_at_ns = time.time_ns()
            capture.finished_at_ns = time.time_ns()
            capture.finished_monotonic_ns = time.monotonic_ns()
            self._finish_run(capture, "failed", exc)
            return
        self._run_chat(prompt, max_output_tokens)

    @staticmethod
    def _completed_usage(event: Any) -> tuple[int, int] | None:
        response = (
            event.get("response") if isinstance(event, dict) else getattr(event, "response", None)
        )
        if response is None:
            return None
        usage = (
            response.get("usage")
            if isinstance(response, dict)
            else getattr(response, "usage", None)
        )
        if usage is None:
            return None
        try:
            if isinstance(usage, dict):
                input_tokens = int(usage["input_tokens"])
                output_tokens = int(usage["output_tokens"])
            else:
                input_tokens = int(usage.input_tokens)
                output_tokens = int(usage.output_tokens)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if input_tokens < 0 or output_tokens < 0:
            return None
        return input_tokens, output_tokens

    def _run_chat(self, prompt: str | list[dict[str, str]], max_output_tokens: int) -> None:
        assert self._client is not None
        capture = getattr(self, "_active_run", None)
        delta_count = 0
        authoritative_usage: tuple[int, int] | None = None
        completed_at_ns: int | None = None
        completed_monotonic_ns: int | None = None
        saw_completed = False
        response_id = None
        stream = None
        temperature = _validate_request_temperature(
            capture.temperature
            if capture is not None
            else getattr(self.config, "temperature", None)
        )
        if getattr(self, "_delegated", False):
            temperature = 0.0 if temperature is None else temperature
        capture_output_digest = _validate_output_digest_capture(
            getattr(self.config, "capture_output_digest", False)
        )
        self._set(
            sampling=_sampling_choice(temperature), capture_output_digest=capture_output_digest
        )
        try:
            from opentelemetry import trace

            with trace.get_tracer("pllm.dashboard").start_as_current_span("pllm.chat") as span:
                span.set_attribute("gen_ai.request.model", self.config.model_id)
                span.set_attribute("gen_ai.request.max_tokens", max_output_tokens)
                sampling_options = {"temperature": temperature} if temperature is not None else {}
                stream = self._client.responses.create(
                    model=self.config.model_id,
                    input=prompt,
                    max_output_tokens=max_output_tokens,
                    stream=True,
                    **sampling_options,
                )
                for event in cast(Iterable[Any], stream):
                    event_type = event.get("type") if isinstance(event, dict) else event.type
                    now_ns = time.time_ns()
                    if event_type in {"response.created", "response.completed", "response.incomplete"}:
                        response_value = event.get("response") if isinstance(event, dict) else event.response
                        response_id = (response_value.get("id") if isinstance(response_value, dict)
                                       else getattr(response_value, "id", None)) or response_id
                    if event_type in {"response.completed", "response.incomplete"}:
                        saw_completed = True
                        authoritative_usage = self._completed_usage(event)
                        completed_at_ns = now_ns
                        completed_monotonic_ns = time.monotonic_ns()
                        response = (
                            event.get("response") if isinstance(event, dict) else event.response
                        )
                        if isinstance(response, dict):
                            terminal_status = response.get(
                                "status",
                                "incomplete"
                                if event_type == "response.incomplete"
                                else "completed",
                            )
                        else:
                            terminal_status = getattr(response, "status", None)
                        generation = {"response_status": terminal_status}
                        if event_type == "response.incomplete" and terminal_status == "incomplete":
                            details = (response.get("incomplete_details") if isinstance(response, dict)
                                       else getattr(response, "incomplete_details", None))
                            reason = details.get("reason") if isinstance(details, dict) else None
                            # Snapshot the terminal issuer's public enum now; do
                            # not retain its mutable dict, callbacks or payloads.
                            if type(reason) is str and reason in {"max_output_tokens", "content_filter"}:
                                generation["incomplete_details"] = {"reason": reason}
                        if capture_output_digest:
                            # Public-task verification only; ordinary runs never fingerprint output.
                            text = (
                                "".join(
                                    str(content.get("text", ""))
                                    for item in response.get("output", [])
                                    if item.get("type") == "message"
                                    for content in item.get("content", [])
                                    if content.get("type") == "output_text"
                                )
                                if isinstance(response, dict)
                                else getattr(response, "output_text", None)
                            )
                            generation["output_text_digest"] = (
                                hashlib.sha256(
                                    json.dumps(text, sort_keys=True).encode()
                                ).hexdigest()
                                if isinstance(text, str)
                                else None
                            )
                        self._set(generation=generation)
                        continue
                    if event_type != "response.output_text.delta":
                        continue
                    delta_count += 1
                    if capture is not None:
                        capture.first_token_at_ns = capture.first_token_at_ns or now_ns
                        capture.last_token_at_ns = now_ns
                        token_monotonic_ns = time.monotonic_ns()
                        capture.first_token_monotonic_ns = (
                            capture.first_token_monotonic_ns or token_monotonic_ns
                        )
                        capture.last_token_monotonic_ns = token_monotonic_ns
                    delta = event.get("delta") if isinstance(event, dict) else event.delta
                    with self._lock:
                        self._state["text"] += delta or ""
                        self._state["tokens"] = delta_count
                        self._state["first_token_at"] = (
                            self._state["first_token_at"] or now_ns / 1_000_000_000
                        )
                        self._state["last_token_at"] = now_ns / 1_000_000_000
            if not saw_completed:
                raise _IncompleteResponseError("response stream ended before a terminal response")
        except Exception as exc:
            from .benchmark_failure import capture_failure
            capture_failure(self, phase="request", error=exc)
            finished_at_ns = time.time_ns()
            if capture is None:
                self._finish_legacy_run(finished_at_ns, exc)
                return
            capture.finished_at_ns = finished_at_ns
            capture.finished_monotonic_ns = time.monotonic_ns()
            capture.output_tokens = delta_count
            self._finish_run(capture, "failed", exc)
            return
        finally:
            # Dashboard requests supply complete contexts, never a previous
            # response ID. Retire response-owned KV/history after collecting the
            # result; qualified prefix-cache blocks have independent ownership.
            if stream is not None and callable(getattr(stream, "close", None)):
                with suppress(Exception):
                    stream.close()
            core = getattr(self._client, "_core", None)
            if response_id and callable(getattr(core, "evict_response", None)):
                core.evict_response(response_id)

        finished_at_ns = completed_at_ns or time.time_ns()
        if capture is None:
            self._finish_legacy_run(finished_at_ns, None)
            return
        capture.finished_at_ns = finished_at_ns
        capture.finished_monotonic_ns = completed_monotonic_ns or time.monotonic_ns()
        if authoritative_usage is not None:
            capture.input_tokens, capture.output_tokens = authoritative_usage
            capture.token_usage_authoritative = True
        else:
            capture.output_tokens = delta_count
        self._set(
            tokens=capture.output_tokens,
            finished_at=finished_at_ns / 1_000_000_000,
        )
        self._finish_run(capture, "completed", None)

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
        from .benchmark_failure import capture_failure

        failure_diagnostics = (capture_failure(self, phase="request", error=error)
                               if error is not None else None)
        if capture.finished_at_ns is None:
            capture.finished_at_ns = time.time_ns()
        if capture.finished_monotonic_ns is None:
            capture.finished_monotonic_ns = time.monotonic_ns()
        display_error = f"{type(error).__name__}: {error}" if error is not None else None
        self._set(
            finished_at=capture.finished_at_ns / 1_000_000_000,
            error=display_error,
        )
        try:
            time.sleep(0.6)
            if capture.online_started_at_ns is not None:
                self._capture_online_telemetry()
        except Exception as telemetry_error:
            if display_error is None:
                display_error = f"telemetry failed: {type(telemetry_error).__name__}"

        try:
            capture.process_metrics = self.store.finish_run_window(capture.run_id)
            if self._topology is not None and (not self._topology.requires_preparation or getattr(self, "_fss", False)):
                capture.process_metrics.pop("preparation", None)
            if self._topology is not None and {
                status.role for status in self._topology.statuses
            } in ({"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"}, {"worker_a", "worker_b", "dealer"}):
                try:
                    after = self._topology.worker_process_metrics()
                except (httpx.HTTPError, ValueError, RuntimeError):
                    after = {}
                for role in (status.role for status in self._topology.statuses):
                    before_value = (capture.worker_metrics_before or {}).get(role, {})
                    after_value = after.get(role, {})
                    before_cpu = before_value.get("cpu_ns")
                    after_cpu = after_value.get("cpu_ns")
                    capture.process_metrics[role] = {
                        "cpu_seconds": (
                            max(0.0, (after_cpu - before_cpu) / 1_000_000_000)
                            if before_cpu is not None
                            and after_cpu is not None
                            and after_cpu >= before_cpu
                            else None
                        ),
                        "rss_peak_bytes": after_value.get("peak_rss_bytes"),
                    }
                    if getattr(self, "_fss", False):
                        from .benchmark_delegated import fss_phase_timing_delta

                        timing = fss_phase_timing_delta(
                            before_value.get("phase_timing"), after_value.get("phase_timing"))
                        if timing is not None:
                            capture.process_metrics[role]["phase_timing"] = timing
        except Exception as telemetry_error:
            capture.process_metrics = {}
            if display_error is None:
                display_error = f"telemetry failed: {type(telemetry_error).__name__}"
        inventory: dict[str, Any] = {}
        client = self._client
        if client is not None and getattr(self, "_fss", False) and status == "completed":
            from .benchmark_delegated import completed_fss_contract

            manifest = getattr(client._core, "_completed_program", None)
            if manifest is not None:
                self._runtime_contract = completed_fss_contract(self._runtime_contract, manifest)
        if client is not None and not getattr(self, "_fss", False) and (self._topology is None or self._topology.requires_preparation):
            try:
                inventory = client.prepared_inventory_status(self.config.model_id)
            except Exception:
                pass
        try:
            consumed, burned = self._inventory_totals(inventory)
        except (TypeError, ValueError):
            consumed = capture.inventory_consumed_before
            burned = capture.inventory_burned_before
            if display_error is None:
                display_error = "inventory metrics were invalid"
        try:
            audit_after = self._audit_snapshot()
            privacy_delta = {
                key: max(0, value - capture.audit_before.get(key, 0))
                for key, value in audit_after.items()
            }
            self._last_privacy_delta = privacy_delta
            from .topology_accounting import measured_decode_window

            roles = (
                ("client", *(item.role for item in self._topology.statuses))
                if self._topology is not None else ("client", "preparation", "inference")
            )
            decode_measured = (
                not getattr(self, "_fss", False) and status == "completed" and capture.token_usage_authoritative
                and capture.output_tokens is not None and capture.output_tokens > 0
            )
            decode_bytes = decode_tokens = None
            if decode_measured:
                assert capture.output_tokens is not None
                window = measured_decode_window(privacy_delta, output_tokens=capture.output_tokens, roles=roles)
                if window is not None:
                    decode_bytes, decode_tokens = window
            run = BenchmarkRun(
                run_id=capture.run_id,
                status=status,
                model_id=self.config.model_id,
                model_fingerprint=self._model_fingerprint,
                max_output_tokens=capture.max_output_tokens,
                cold=capture.cold,
                warm=not capture.cold,
                started_at_ns=capture.started_at_ns,
                preparation_started_at_ns=capture.preparation_started_at_ns,
                preparation_finished_at_ns=capture.preparation_finished_at_ns,
                online_started_at_ns=capture.online_started_at_ns,
                first_token_at_ns=capture.first_token_at_ns,
                last_token_at_ns=capture.last_token_at_ns,
                finished_at_ns=capture.finished_at_ns,
                full_seconds=(capture.finished_monotonic_ns - capture.started_monotonic_ns)
                / 1_000_000_000,
                preparation_seconds=(
                    (
                        capture.preparation_finished_monotonic_ns
                        - capture.preparation_started_monotonic_ns
                    )
                    / 1_000_000_000
                    if capture.preparation_started_monotonic_ns is not None
                    and capture.preparation_finished_monotonic_ns is not None
                    else None
                ),
                transition_seconds=(
                    (
                        capture.online_started_monotonic_ns
                        - capture.preparation_finished_monotonic_ns
                    )
                    / 1_000_000_000
                    if capture.preparation_finished_monotonic_ns is not None
                    and capture.online_started_monotonic_ns is not None
                    else None
                ),
                online_seconds=(
                    (capture.finished_monotonic_ns - capture.online_started_monotonic_ns)
                    / 1_000_000_000
                    if capture.online_started_monotonic_ns is not None
                    else None
                ),
                ttft_seconds=(
                    (capture.first_token_monotonic_ns - capture.online_started_monotonic_ns)
                    / 1_000_000_000
                    if capture.online_started_monotonic_ns is not None
                    and capture.first_token_monotonic_ns is not None
                    else None
                ),
                generation_seconds=(
                    (capture.last_token_monotonic_ns - capture.first_token_monotonic_ns)
                    / 1_000_000_000
                    if capture.first_token_monotonic_ns is not None
                    and capture.last_token_monotonic_ns is not None
                    else None
                ),
                input_tokens=capture.input_tokens,
                output_tokens=capture.output_tokens,
                token_usage_authoritative=capture.token_usage_authoritative,
                decode_online_body_bytes=decode_bytes,
                decode_output_tokens=decode_tokens,
                inventory_required=capture.inventory_required,
                inventory_generated=capture.inventory_generated,
                inventory_reused=capture.inventory_reused,
                inventory_consumed=max(0, consumed - capture.inventory_consumed_before),
                inventory_burned=max(0, burned - capture.inventory_burned_before),
                privacy_delta=privacy_delta,
                process_metrics=capture.process_metrics,
                failure_type=type(error).__name__ if error is not None else None,
                failure_diagnostics=failure_diagnostics,
                output_delivery=self._state.get("output_delivery", "incremental"),
            )
            if self.history is not None:
                self.history.add(run)
            if getattr(self, "_fss", False):
                from .benchmark_delegated import fss_body_accounting
                self._set(body_accounting=fss_body_accounting({"privacy": privacy_delta, "processes": capture.process_metrics}),
                          preparation_roles=["dealer"], ttft_scope="sdk_call_to_final_disclosure_including_preprocessing")
        except Exception as history_error:
            if display_error is None:
                display_error = f"history write failed: {type(history_error).__name__}"
        if capture.cold:
            cold_cpu = self._sample_lifetime_cpu()
            with self._lock:
                self._cold_first_response_cpu = cold_cpu
        with self._lock:
            if self._active_run is capture:
                self._active_run = None
            self._worker = None
            self._state.update(
                phase="ready" if self._services_healthy() else "error",
                inventory=inventory,
                error=display_error,
            )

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

    async def stop(self) -> None:
        with self._lock:
            if self._stop_started:
                return
            self._stop_started = True
            self._stopping.set()
            worker = self._worker
        guard = getattr(self, "_memory_guard", None)
        if self._client is not None:
            try:
                await asyncio.wait_for(
                    self._background_call(self._client.close),
                    timeout=self._CLIENT_CLOSE_TIMEOUT_SECONDS,
                )
            except Exception:
                pass
        topology = getattr(self, "_topology", None)
        if topology is not None:
            try:
                with self._lock:
                    self._topology_close_identity = id(topology)
                    self._topology_close_outcome = "incomplete"
                    self._topology_close_snapshot = None
            except BaseException:
                self._topology_close_snapshot = None
            outcome = "error"
            try:
                await asyncio.to_thread(topology.close)
            except Exception:
                pass
            else:
                outcome = "completed"
            finally:
                # Retain bounded metadata, not another topology/process root.
                # Its identity also rules out reuse of an old topology's id().
                try:
                    from ._retirement_observation import MAX_SUMMARY_BYTES
                    snapshot = getattr(topology, "_retirement_snapshot", None)
                    if type(snapshot) is not bytes or len(snapshot) > MAX_SUMMARY_BYTES:
                        snapshot = None
                except BaseException:
                    snapshot = None
                try:
                    with self._lock:
                        self._topology_close_outcome = outcome
                        self._topology_close_snapshot = snapshot
                except BaseException:
                    self._topology_close_snapshot = None
        if worker is not None and worker.is_alive():
            await asyncio.to_thread(worker.join, self._WORKER_JOIN_TIMEOUT_SECONDS)
        worker_alive = worker is not None and worker.is_alive()
        with self._lock:
            background_threads = list(self._background_threads)
        for thread in background_threads:
            await asyncio.to_thread(thread.join, self._BACKGROUND_JOIN_TIMEOUT_SECONDS)
        background_alive = any(thread.is_alive() for thread in background_threads)
        try:
            if self._temporary is not None and not worker_alive and not background_alive:
                self._temporary.cleanup()
        finally:
            if guard is not None:
                guard.close()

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
        startup = asyncio.create_task(runtime.start())
        try:
            yield
        finally:
            try:
                await runtime.stop()
                await asyncio.wait_for(asyncio.shield(startup), timeout=10)
            except TimeoutError:
                startup.cancel()
            except Exception:
                pass
            if not runtime.has_live_worker():
                history.close()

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

        def handle_exit(self, sig: int, frame: Any) -> None:
            if self._flushing:
                super().handle_exit(sig, frame)
                return
            self._flushing = True
            asyncio.get_running_loop().create_task(self._flush_then_exit(sig, frame))

        async def _flush_then_exit(self, sig: int, frame: Any) -> None:
            runtime = dashboard_app.state.dashboard_runtime
            try:
                with suppress(Exception):
                    await runtime.stop()
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.wait_for(runtime._background_call(shutdown_telemetry), timeout=5)
            finally:
                super().handle_exit(sig, frame)

    server = DashboardServer(
        uvicorn.Config(
            dashboard_app,
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    )
    try:
        server.run()
    except KeyboardInterrupt:
        pass
