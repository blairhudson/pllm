from __future__ import annotations

import os
import threading
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from collections import defaultdict
from typing import Any

_lock = threading.Lock()
_configured = False
_protocol_bytes: Any = None
_protocol_operations: Any = None
_meter_provider: Any = None
_trace_provider: Any = None
_stage_body_lock = threading.Lock()
_stage_body_totals: dict[tuple[str, str, str], int] = defaultdict(int)
_MAX_STAGE_BODY_KEYS = 1024
_stage_body_overflow = False
_STAGE_BODY_OVERFLOW = ("telemetry", "overflow", "stage")
_private_input = ContextVar("pllm_private_input_telemetry", default=False)


def _private_http_suppression():
    """Lazy public API selection; a broken installation is not absence."""
    from importlib import import_module
    from importlib.util import find_spec
    try:
        if find_spec("opentelemetry") is None or find_spec("opentelemetry.instrumentation") is None:
            return nullcontext
        utilities = import_module("opentelemetry.instrumentation.utils")
        for name in ("suppress_http_instrumentation", "suppress_instrumentation"):
            helper = getattr(utilities, name, None)
            if callable(helper):
                return helper
    except Exception:
        raise RuntimeError("private input telemetry compatibility unavailable") from None
    raise RuntimeError("private input telemetry compatibility unavailable")


@contextmanager
def private_input_telemetry(private=True):
    """Request privacy only; never transfers admission or material authority."""
    if not private and not _private_input.get():
        yield
        return
    suppression = _private_http_suppression()
    token = _private_input.set(True)
    try:
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned, _resolve_owned

        try:
            manager = suppression()
            exit_suppression = type(manager).__exit__
            type(manager).__enter__(manager)
        except Exception:
            raise RuntimeError("private input telemetry compatibility unavailable") from None
        body = _WorkerOutcome()
        try:
            yield
        except BaseException as error:
            body = _WorkerOutcome(error=error)
        exit_args = ((None, None, None) if body.error is None else
                     (type(body.error), body.error,
                      BaseException.__traceback__.__get__(body.error, type(body.error))))
        exited = _capture_worker(exit_suppression, manager, *exit_args)
        if body.error is None and exited.error is not None:
            body = _WorkerOutcome(error=RuntimeError("private input telemetry compatibility unavailable"))
        _resolve_owned(_settle_owned(body, secondary=(exited,)))
    finally:
        _private_input.reset(token)


def private_input_job(function):
    """Capture one job's policy without copying unrelated owner contexts."""
    private = _private_input.get()
    def run(*args, **kwargs):
        with private_input_telemetry(private):
            return function(*args, **kwargs)
    return run


@contextmanager
def private_span_errors(span, private):
    try:
        yield
    except Exception:
        if private:
            try:
                _PrivateProtocolSpan(span).record_exception(None)
            except Exception:
                pass
        raise


class _PrivateProtocolSpan:
    """Creation-bound policy, including explicit recording in later threads."""
    _accounting = frozenset(("pllm.client_preparation.bytes", "pllm.client_inference.bytes",
        "pllm.preparation_inference.bytes", "pllm.preparation_client.bytes", "pllm.inference_client.bytes"))

    def __init__(self, span):
        self._span = span

    def record_exception(self, exception, attributes=None, timestamp=None, escaped=False):
        from opentelemetry.trace import Status, StatusCode
        self._span.add_event("exception", {"exception.type": "private_input_error",
            "exception.message": "local input request failed"})
        self._span.set_status(Status(StatusCode.ERROR, "local input request failed"))

    def set_attribute(self, key, value):
        if type(key) is str and key in self._accounting and type(value) is int and 0 <= value < 1 << 63:
            self._span.set_attribute(key, value)

    def set_status(self, status, description=None):
        from opentelemetry.trace import Status, StatusCode
        code = getattr(status, "status_code", status)
        if isinstance(code, StatusCode):
            self._span.set_status(Status(code))

    def end(self, end_time=None):
        self._span.end(end_time=end_time if type(end_time) is int and 0 <= end_time < 1 << 64 else None)


def configure_telemetry(service_name: str | None = None, *, shutdown_on_exit: bool = True) -> bool:
    """Enable OTLP telemetry only when an exporter endpoint is configured."""
    global _configured, _meter_provider, _protocol_bytes, _protocol_operations, _trace_provider
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return False
    with _lock:
        if _configured:
            return True
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.semconv.resource import ResourceAttributes

        name = service_name or os.getenv("OTEL_SERVICE_NAME", "pllm")
        resource = Resource.create({ResourceAttributes.SERVICE_NAME: name})
        base = endpoint.rstrip("/")
        interval = max(250, int(os.getenv("OTEL_METRIC_EXPORT_INTERVAL", "500")))
        meter_provider = MeterProvider(
            resource=resource,
            shutdown_on_exit=shutdown_on_exit,
            metric_readers=[
                PeriodicExportingMetricReader(
                    OTLPMetricExporter(endpoint=f"{base}/v1/metrics", timeout=2),
                    export_interval_millis=interval,
                )
            ],
        )
        metrics.set_meter_provider(meter_provider)
        trace_provider = TracerProvider(resource=resource, shutdown_on_exit=shutdown_on_exit)
        trace_provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(endpoint=f"{base}/v1/traces", timeout=2),
                schedule_delay_millis=200,
            )
        )
        trace.set_tracer_provider(trace_provider)
        meter = metrics.get_meter("pllm.protocol")
        _protocol_bytes = meter.create_counter(
            "pllm.protocol.bytes", unit="By", description="Bytes crossing a PLLM trust boundary"
        )
        _protocol_operations = meter.create_counter(
            "pllm.protocol.operations", description="Prepared linear protocol operations"
        )
        HTTPXClientInstrumentor().instrument()
        SystemMetricsInstrumentor(
            config={
                "process.cpu.time": ["user", "system"],
                "process.cpu.utilization": None,
                "process.memory.usage": None,
                "process.memory.virtual": None,
                "process.thread.count": None,
            }
        ).instrument()
        _meter_provider = meter_provider
        _trace_provider = trace_provider
        _configured = True
        return True


def shutdown_telemetry() -> None:
    """Flush configured providers while their collector is still available."""
    if _meter_provider is not None:
        _meter_provider.shutdown()
    if _trace_provider is not None:
        _trace_provider.shutdown()


def force_flush_telemetry(timeout_millis: int = 2_000) -> bool:
    """Export current process samples before a benchmark window is archived."""
    flushed = True
    if _meter_provider is not None:
        flushed = bool(_meter_provider.force_flush(timeout_millis)) and flushed
    if _trace_provider is not None:
        flushed = bool(_trace_provider.force_flush(timeout_millis)) and flushed
    return flushed


def instrument_fastapi(app: Any) -> None:
    if not _configured:
        return
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app)


def record_protocol_bytes(source: str, destination: str, amount: int, stage: str) -> None:
    global _stage_body_overflow
    if amount <= 0:
        return
    key = (source, destination, stage)
    with _stage_body_lock:
        if key in _stage_body_totals or len(_stage_body_totals) < _MAX_STAGE_BODY_KEYS:
            _stage_body_totals[key] += amount
        else:
            _stage_body_overflow = True
    if _protocol_bytes is None:
        return
    attributes = {"source": source, "destination": destination, "stage": stage}
    _protocol_bytes.add(amount, attributes)


def local_stage_body_snapshot() -> dict[tuple[str, str, str], int]:
    """In-process stage-only bodies for the trusted dashboard client."""
    with _stage_body_lock:
        snapshot = dict(_stage_body_totals)
        if _stage_body_overflow:
            snapshot[_STAGE_BODY_OVERFLOW] = 1
        return snapshot


def record_protocol_operation(stage: str) -> None:
    if _protocol_operations is not None:
        _protocol_operations.add(1, {"stage": stage})


def start_protocol_span(
    stage: str,
    preparation_bytes: int,
    inference_bytes: int,
    *,
    phase: str = "online",
) -> Any:
    from opentelemetry import trace

    private = _private_input.get()
    attributes = {
        "pllm.stage": "private" if private else stage,
        "pllm.phase": (phase if not private or type(phase) is str and phase in ("online", "preparation") else "private"),
        "pllm.client_preparation.bytes": preparation_bytes,
        "pllm.client_inference.bytes": inference_bytes,
    }
    if private:
        attributes = {key: value for key, value in attributes.items()
                      if key in ("pllm.stage", "pllm.phase") or type(value) is int and 0 <= value < 1 << 63}
    span = trace.get_tracer("pllm.protocol").start_span(
        "pllm.prepared_linear",
        attributes=attributes,
    )
    return _PrivateProtocolSpan(span) if private else span
