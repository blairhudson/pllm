import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from pllm.runtime import response_execution
from pllm.runtime.benchmark_cli import LoopbackBenchmarkError, _accepted_response_record
from pllm.runtime.benchmark_failure import SCHEMA as FAILURE_SCHEMA
from pllm.runtime.benchmark_history import BenchmarkHistory
from pllm.runtime.dashboard import (
    DashboardConfig, DashboardRuntime, OTelStore, _RunCapture,
)
from pllm.runtime.response_execution import _IncompleteResponseError
from pllm.runtime.types import Response, ResponseEvent, response_events


@pytest.fixture
def execute(monkeypatch):
    monkeypatch.setattr(response_execution, "time", SimpleNamespace(
        time_ns=time.time_ns, monotonic_ns=time.monotonic_ns, sleep=lambda _: None))
    monkeypatch.setattr("pllm.runtime.benchmark_failure.capture_failure", lambda *a, **kw: None)
    history = BenchmarkHistory(":memory:")

    def run(events, *, evict=lambda _: None, telemetry=lambda: None, numeric_witness=None, private=False,
            error_snapshots=None, create=None):
        runtime = DashboardRuntime(
            DashboardConfig("127.0.0.1", 0, None, "fixture", 2), OTelStore(), history)
        capture = _RunCapture("terminal", 2, False, time.time_ns(), {}, time.monotonic_ns(), 0,
                              private_input=private)
        if numeric_witness is not None:
            runtime._benchmark_numeric_request = numeric_witness
            numeric_witness.history = history
        runtime._active_run = capture
        runtime._client = SimpleNamespace(
            responses=SimpleNamespace(create=create if create is not None else lambda **_: events),
            tokenizer_scope=nullcontext, privacy_audit=None, prepared_inventory_status=lambda _: {},
            _core=SimpleNamespace(evict_response=evict),
        )
        monkeypatch.setattr(runtime, "_capture_online_telemetry", telemetry)
        monkeypatch.setattr(runtime, "_services_healthy", lambda: True)
        if error_snapshots is not None:
            original_set = runtime._set

            def set_state(**values):
                original_set(**values)
                if values.get("error"):
                    error_snapshots.append((numeric_witness.code, runtime.snapshot()))

            monkeypatch.setattr(runtime, "_set", set_state)

        outcome = response_execution.execute_run(runtime, capture.run_id, "fixture prompt", 2)
        assert capture.report_attempted and capture.window_retired
        record = history.get(capture.run_id)
        assert record is not None
        return outcome, record, runtime._state

    try:
        yield run
    finally:
        history.close()


def _response(status="incomplete", output_tokens=2):
    response = Response.text_response(
        model="fixture", text="ab", input_tokens=3, output_tokens=output_tokens, response_id="resp_fixture")
    response.status = status
    if status == "incomplete":
        response.incomplete_details = {"reason": "max_output_tokens"}
    return response


@pytest.mark.parametrize("representation", ["sdk", "wire", "typed-response", "wire-without-total"])
def test_token_limit_completes_report_without_rewriting_terminal(execute, representation):
    response = _response()
    events = list(response_events(response, ["ab"]))
    if representation in {"wire", "wire-without-total"}:
        events = [event.to_dict() for event in events]
        if representation == "wire-without-total":
            del events[-1]["response"]["usage"]["total_tokens"]
    elif representation == "typed-response":
        events[-1] = ResponseEvent("response.incomplete", events[-1].sequence_number, {"response": response})

    outcome, record, state = execute(events)
    assert outcome.value == "incomplete" and outcome.error is None
    assert record["status"] == "completed"
    assert record["tokens"] == {
        "input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "authoritative": True,
    }
    assert state["phase"] == "ready" and state["error"] is None
    assert _accepted_response_record(record, state, capture_output_digest=False)["generation"] == {
        "response_status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
    }


@pytest.mark.parametrize("change,kind,status,authoritative", [
    ({"incomplete_details": {"reason": "content_filter"}}, "incomplete", "incomplete", True),
    ({"incomplete_details": {"reason": ["max_output_tokens"]}}, "incomplete", "incomplete", True),
    ({"usage": None}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": 3, "output_tokens": 1}}, "incomplete", "incomplete", True),
    ({"usage": {"input_tokens": 3, "output_tokens": 3}}, "incomplete", "incomplete", True),
    ({"usage": {"input_tokens": 3, "output_tokens": "2"}}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": 3, "output_tokens": 2.9}}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": True, "output_tokens": 2}}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 4}}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": "5"}}, "incomplete", "incomplete", False),
    ({"usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": None}}, "incomplete", "incomplete", False),
    ({"status": None}, "incomplete", None, False),
    ({"status": "incomplete"}, "completed", "incomplete", True),
    ({"status": "completed"}, "incomplete", "completed", True),
    ({"error": {"code": "unexpected"}}, "incomplete", "incomplete", True),
    ({"status": "completed", "error": {"code": "unexpected"}}, "completed", "completed", True),
    ({"status": "cancelled"}, "cancelled", "cancelled", True),
    ({"status": "failed"}, "failed", "failed", True),
], ids=[
    "filtered", "malformed-reason", "delta-count-is-not-usage", "short", "over",
    "string-count", "fractional-count", "boolean-count", "wrong-total", "string-total", "null-total",
    "invalid-status", "mismatched-completed-event", "mismatched-completed-payload",
    "incomplete-error-payload", "completed-error-payload", "cancelled", "failed",
])
def test_unexpected_terminal_persists_failed(execute, change, kind, status, authoritative):
    events = list(response_events(_response(), ["a", "b"]))
    events[-1] = {"type": f"response.{kind}", "response": {**events[-1].response, **change}}
    outcome, record, state = execute(events)

    assert record["status"] == "failed"
    assert record["tokens"]["authoritative"] is authoritative
    if status is None:
        assert isinstance(outcome.error, _IncompleteResponseError)
    else:
        assert outcome.error is None and outcome.value == status
        assert state["generation"]["response_status"] == status
    assert state["phase"] == "ready"
    with pytest.raises(LoopbackBenchmarkError, match="benchmark run failed:"):
        _accepted_response_record(record, state, capture_output_digest=False)


def test_missing_payload_status_is_not_canonical(execute):
    events = list(response_events(_response(), ["ab"]))
    del events[-1].response["status"]
    outcome, record, state = execute(events)
    assert outcome.error is None and outcome.value == "incomplete"
    assert record["status"] == "failed"
    assert state["generation"]["response_status"] == "incomplete"


@pytest.mark.parametrize("statuses", [
    ("incomplete", "incomplete"), ("incomplete", "completed"), ("failed", "incomplete"),
])
def test_duplicate_terminals_cannot_complete_report(execute, statuses):
    events = list(response_events(_response(statuses[0]), ["ab"]))
    events[-1].type = f"response.{statuses[0]}"
    events.append(ResponseEvent(f"response.{statuses[1]}", events[-1].sequence_number + 1,
                                {"response": _response(statuses[1]).to_dict()}))
    outcome, record, state = execute(events)
    assert outcome.error is None and outcome.value == statuses[-1]
    assert state["generation"]["response_status"] == statuses[-1]
    assert record["status"] == "failed"


@pytest.mark.parametrize("status", ["incomplete", "completed"])
def test_mismatched_terminal_does_not_replace_cleanup_response_id(execute, status):
    events = list(response_events(_response(status), ["ab"]))
    events[-1].response["id"] = "resp_other"
    evicted = []
    outcome, record, _ = execute(events, evict=evicted.append)
    assert outcome.error is None and outcome.value == status
    assert record["status"] == "failed"
    assert evicted == ["resp_fixture"]


@pytest.mark.parametrize("status", ["incomplete", "completed"])
@pytest.mark.parametrize("before_terminal", [True, False])
def test_provider_error_event_prevents_benchmark_success(execute, status, before_terminal):
    events = list(response_events(_response(status), ["ab"]))
    events.insert(len(events) - int(before_terminal), {
        "type": "error", "code": "provider_error", "message": "not for benchmark history",
    })
    outcome, record, state = execute(events)
    assert outcome.error is None and outcome.value == status
    assert record["status"] == "failed"
    assert state["generation"]["response_status"] == status


def test_provider_error_event_does_not_mask_iterator_error_or_diagnostics(execute, monkeypatch):
    error = RuntimeError("iterator failed")
    captured = []

    def capture_failure(runtime, *, phase, error):
        captured.append((phase, error))
        return {"schema_version": FAILURE_SCHEMA, "phase": phase, "role": "client"}

    def stream():
        yield from response_events(_response(), ["ab"])
        yield ResponseEvent("error", 100, {"code": "provider_error"})
        raise error

    monkeypatch.setattr("pllm.runtime.benchmark_failure.capture_failure", capture_failure)
    outcome, record, state = execute(stream())
    assert outcome.error is error
    assert captured == [("request", error)]
    assert record["status"] == "failed"
    assert record["failure"]["type"] == "RuntimeError"
    assert record["failure"]["diagnostics"]["role"] == "client"
    with pytest.raises(LoopbackBenchmarkError, match="benchmark run failed: RuntimeError") as caught:
        _accepted_response_record(record, state, capture_output_digest=False)
    assert caught.value.failure_diagnostics == record["failure"]["diagnostics"]


def test_persisted_capped_response_not_accepted_after_telemetry_fault(execute):
    error = RuntimeError("telemetry failed")

    def fail_telemetry():
        raise error

    outcome, record, state = execute(response_events(_response(), ["ab"]), telemetry=fail_telemetry)
    assert outcome.error is error
    assert record["status"] == "completed"
    assert state["generation"]["response_status"] == "incomplete"
    assert state["phase"] == "error" and state["error"] == "response finalization failed"
    with pytest.raises(LoopbackBenchmarkError, match="benchmark execution failed"):
        _accepted_response_record(record, state, capture_output_digest=False)


def test_stream_cleanup_error_wins_over_valid_terminal(execute):
    error = RuntimeError("stream close failed")

    class Stream:
        def __iter__(self):
            return response_events(_response(), ["ab"])

        def close(self):
            raise error

    outcome, record, state = execute(Stream())
    assert outcome.error is error
    assert record["status"] == "failed"
    assert record["failure"] == {"type": "RuntimeError"}
    assert state["generation"]["response_status"] == "incomplete"


@pytest.mark.parametrize("kind", ["exact", "same_name", "text", "wire", "wrong_id",
                                  "missing_row", "stream_cleanup", "accounting", "cleanup_note", "cancel"])
def test_checked_refusal_requires_exact_live_error_and_clean_failed_row(execute, monkeypatch, kind):
    from asyncio import CancelledError
    from pllm.runtime import quality_outcomes

    NativeRefusal = type("NumericDomainRejected", (ValueError,), {})
    SameName = type("NumericDomainRejected", (ValueError,), {})
    monkeypatch.setattr(quality_outcomes._native, "NumericDomainRejected", NativeRefusal, raising=False)
    secret = "numeric_domain_rejected; private source detail"
    error = (SameName if kind == "same_name" else RuntimeError if kind == "text" else NativeRefusal)(secret)
    if kind == "cleanup_note":
        error.add_note("replicated cleanup failed: RuntimeError")
    if kind == "missing_row":
        monkeypatch.setattr(BenchmarkHistory, "_has_failed_run", lambda *_: False)
    witness = response_execution._BenchmarkNumericRequest(
        "other" if kind == "wrong_id" else "terminal", None)

    class Stream:
        def __iter__(self):
            if kind == "wire":
                yield {"type": "error", "code": "numeric_domain_rejected", "message": secret}
            else:
                raise error

        def close(self):
            if kind == "stream_cleanup":
                raise RuntimeError("stream cleanup failed")
            if kind == "cancel":
                raise CancelledError()

    def accounting():
        if kind == "accounting":
            raise RuntimeError("accounting failed")

    outcome, record, state = execute(Stream(), telemetry=accounting, numeric_witness=witness, private=True)
    assert record["status"] == "failed"
    assert record["failure"] == {"type": "private_input_error"}
    assert secret not in str(record) and secret not in str(state)
    if kind == "exact":
        assert witness.code == "numeric_domain_rejected"
        assert outcome.error is None and outcome.value is None
    else:
        assert witness.code is None and outcome.error is not None
        if kind == "cancel":
            assert any(type(branch) is CancelledError for branch in outcome._ledger.errors)


def test_completed_response_still_allows_early_stop(execute):
    outcome, record, state = execute(response_events(_response("completed", output_tokens=1), ["a"]))
    assert outcome.error is None and outcome.value == "completed"
    assert record["status"] == "completed" and record["tokens"]["output_tokens"] == 1
    assert state["generation"] == {"response_status": "completed"}


@pytest.mark.parametrize("accounting_fails", [False, True])
def test_plain_text_numeric_refusal_redacted_before_snapshot_publication(execute, monkeypatch, accounting_fails):
    import json
    from pllm.runtime import quality_outcomes

    native_refusal = type("NumericDomainRejected", (ValueError,), {})
    monkeypatch.setattr(quality_outcomes._native, "NumericDomainRejected", native_refusal, raising=False)
    secret = "plain text refusal detail that must never reach dashboard"
    witness = response_execution._BenchmarkNumericRequest("terminal", None)
    snapshots = []

    def events():
        yield from ()
        raise native_refusal(secret)

    def accounting():
        if accounting_fails:
            raise RuntimeError("simultaneous accounting fault")

    outcome, row, state = execute(events(), telemetry=accounting, numeric_witness=witness,
                                  error_snapshots=snapshots)
    assert snapshots and all(code is None for code, _ in snapshots)
    for _, payload in snapshots:
        assert payload["run"]["error"] == "RuntimeError: benchmark response request failed"
        assert secret not in json.dumps(payload)
    assert secret not in json.dumps({"row": row, "state": state})
    assert row["status"] == "failed"
    if accounting_fails:
        assert witness.code is None and outcome.error is not None
    else:
        assert witness.code == "numeric_domain_rejected" and outcome.error is None


@pytest.fixture
def recording_chat_spans(monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON

    provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    try:
        yield exporter
    finally:
        provider.shutdown()


@pytest.mark.parametrize("mode", [
    "create", "iterate", "convert", "chained", "cleanup_cancel", "ordinary_candidate", "ordinary_dashboard",
])
def test_recording_chat_span_redacts_only_exact_candidate_error(
        execute, monkeypatch, recording_chat_spans, mode):
    from asyncio import CancelledError
    from opentelemetry.trace import StatusCode
    from pllm.runtime import quality_outcomes

    native_refusal = type("NumericDomainRejected", (ValueError,), {})
    monkeypatch.setattr(quality_outcomes._native, "NumericDomainRejected", native_refusal, raising=False)
    secret = "SENSITIVE_CHAT_SPAN_NUMERIC_INPUT"
    error = RuntimeError(secret) if mode == "ordinary_candidate" else native_refusal(secret)
    if mode == "chained":
        error.__cause__ = RuntimeError("SENSITIVE_CHAT_SPAN_NUMERIC_CAUSE")
    witness = (None if mode == "ordinary_dashboard" else
               response_execution._BenchmarkNumericRequest("terminal", None))

    class BrokenEvent:
        @property
        def type(self):
            raise error

    class Stream:
        def __iter__(self):
            if mode == "convert":
                yield BrokenEvent()
            else:
                raise error

        def close(self):
            if mode == "cleanup_cancel":
                raise CancelledError()

    def create(**_):
        if mode == "create":
            raise error
        return Stream()

    outcome, row, state = execute(None, numeric_witness=witness, create=create)
    span, = [span for span in recording_chat_spans.get_finished_spans() if span.name == "pllm.chat"]
    event, = span.events
    assert event.name == "exception"
    assert span.status.status_code is StatusCode.ERROR
    if mode in {"ordinary_candidate", "ordinary_dashboard"}:
        assert secret in event.attributes["exception.message"]
        assert secret in event.attributes["exception.stacktrace"]
        assert secret in span.status.description
    else:
        assert dict(event.attributes) == {
            "exception.type": "benchmark_response_error",
            "exception.message": "benchmark response request failed",
        }
        assert span.status.description == "benchmark response request failed"
        assert secret not in str((row, state))
    assert row["status"] == "failed"
    if mode == "cleanup_cancel":
        assert witness.code is None
        assert any(type(branch) is CancelledError for branch in outcome._ledger.errors)
    elif mode in {"create", "iterate"}:
        assert witness.code == "numeric_domain_rejected" and outcome.error is None
    else:
        assert outcome.error is error and (witness is None or witness.code is None)
