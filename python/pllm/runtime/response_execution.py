"""Shared ordinary response lifecycle. No HTTP prompt transport or UI rendering.

The runtime supplies its existing capture, telemetry and retirement owners. Both
dashboard requests and owned benchmark-worker dispatch execute these same calls.
"""
import hashlib
import json
import math
import time
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from pathlib import Path


_NUMERIC_REFUSAL = "numeric_domain_rejected"
_BENCHMARK_REQUEST_FAILED = "benchmark response request failed"


class _IncompleteResponseError(RuntimeError):
    pass


def _validate_request_temperature(value: float | None) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not 0 <= value <= 2 or not math.isfinite(value):
        raise ValueError("temperature must be a finite number in [0, 2], not Boolean")
    return float(value)


def _sampling_choice(temperature: float | None) -> dict[str, float | str | None]:
    from .client import _sampling_temperature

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


class _LoopbackRefusalAttempt:
    """One invocation's identity witness for the new, already-redacted marker."""

    __slots__ = ("marker",)

    def __init__(self):
        self.marker = None


class _BenchmarkNumericRequest:
    """Private one-request witness. Never stores an exception or row payload."""

    __slots__ = ("run_id", "history", "code")

    def __init__(self, run_id, history):
        self.run_id, self.history, self.code = run_id, history, None


class _ResponseCompletionCapture:
    __slots__ = ("root", "terminal_status", "benchmark_terminal_accepted", "numeric_request",
                 "numeric_candidate", "redact_numeric")

    def __init__(self, root, numeric_request=None):
        self.root = root
        self.terminal_status = None
        self.benchmark_terminal_accepted = None
        self.numeric_request = numeric_request
        self.numeric_candidate = False
        self.redact_numeric = False


_response_completion_capture = ContextVar("_response_completion_capture", default=None)


def _normalize_token_response_experiment(model, *, fss_exact=False):
    """Reconstruct exact inline declaration without native or source admission."""
    from pllm.configuration import Experiment
    from pllm.profiles import resolve_runtime_composition

    identity = model.get("_input_identity")
    if (type(identity) is not dict or set(identity) != {"canonical", "profile"}
            or type(identity["canonical"]) is not str
            or identity["profile"] is not None and type(identity["profile"]) is not str):
        raise ValueError("token input requires its original construction identity")
    experiment = Experiment.from_spec(model["experiment"])
    if experiment.canonical_bytes().decode("utf-8") != identity["canonical"]:
        raise ValueError("token input complete construction Experiment changed")
    label = identity["profile"]
    if model["profile"] is not None and model["profile"] != label:
        raise ValueError("token input profile conflicts with construction label")
    source = experiment.pipeline.model
    if fss_exact:
        from .fss_benchmark_audit import is_pinned_continuation

        if not is_pinned_continuation(experiment):
            raise ValueError("exact FuseFSS benchmark requires the pinned continuation")
    elif source.kind != "huggingface" or not Path(source.source).is_absolute():
        raise ValueError("token input requires an unchanged absolute local Hugging Face locator")
    if resolve_runtime_composition(experiment.pipeline) is None:
        raise ValueError("token input composition is unsupported")
    # Label is independently retained metadata, never semantic/budget proof.
    experiment = experiment.with_params(pipeline__profile=label)
    if experiment.canonical_bytes().decode("utf-8") != identity["canonical"]:
        raise ValueError("token input complete construction Experiment changed")
    return experiment


def preflight_response_inputs(parameters, inputs):
    from .prompt_input import preflight_response
    return preflight_response(parameters, inputs, experiment_loader=_normalize_token_response_experiment)


def preflight_token_source(experiment, contexts, *, fss_exact=False):
    """Config-only preview, not source authority or permission to materialize.

    Refuse remote/generated forms before source discovery. Original locked-plan
    and source owners still admit the selected source and preserve its lock.
    """
    from .prompt_input import admit_input, check_vocabulary
    admitted = [value for value in contexts if isinstance(value, dict)]
    if not admitted:
        return None
    budget = None if experiment is None else experiment.budget
    admitted = [admit_input(value, budget) for value in admitted]
    from .tokenizer_admission import _read_named, _json_metadata
    model = experiment.pipeline.model
    location = Path(model.source)
    if not location.is_absolute():
        from .fss_benchmark_audit import active_exact_check, is_pinned_continuation, pinned_snapshot

        if (fss_exact or active_exact_check.get() is not None) and is_pinned_continuation(experiment):
            location = pinned_snapshot()
    root = location
    if (model.kind != "huggingface" or not location.is_absolute()
            or location.is_symlink() or not root.is_dir()):
        raise ValueError("token input requires an absolute existing local Hugging Face directory")
    root = root.resolve(strict=True)
    info = root.stat()
    root_identity = (info.st_dev, info.st_ino)
    raw, identity = _read_named(root, "config.json", 16 << 10)
    config = _json_metadata(raw, error=ValueError, label="token input config")
    cfg = config.get("text_config") if type(config.get("text_config")) is dict else config
    vocabulary = cfg.get("vocab_size")
    for value in admitted:
        check_vocabulary(value, vocabulary)
    def recheck():
        if location.resolve(strict=True) != root:
            raise ValueError("token input source locator changed during admission")
        info = root.stat()
        if (info.st_dev, info.st_ino) != root_identity:
            raise ValueError("token input source directory changed during admission")
        current, current_identity = _read_named(root, "config.json", 16 << 10)
        if current != raw or current_identity != identity:
            raise ValueError("token input source config changed during admission")
    return root, config, recheck


def _raise_owned_presentation(presentation):
    """Raise ONLY a newly owned presentation, without inherited handler context."""
    try:
        raise presentation from None
    except BaseException as raised:
        if raised is presentation:
            BaseException.__dict__["__cause__"].__set__(presentation, None)
            BaseException.__dict__["__context__"].__set__(presentation, None)
        raise


def _public_failure(capture, error):
    if error is not None and (getattr(capture, "private_input", False)
                              or not isinstance(error, Exception)):
        return RuntimeError("local input request failed")
    return error


def _capture_before_cleanup(runtime, capture, error):
    # Freeze cached observations while the failing request still owns them.
    # History-only diagnostics, including runs without a collector, are
    # handled at report time.
    with suppress(BaseException):
        if (error is not None and capture is not None
                and getattr(runtime, "_benchmark_failure_diagnostics", None) is not None):
            from .benchmark_failure import capture_failure
            capture_failure(runtime, phase="request", error=_public_failure(capture, error))


def finish_run(self, capture, status, error):
    """One benchmark report attempt; independent diagnostics and sampler retirement."""
    from .planned_client import _WorkerOutcome, _capture_worker, _resolve_owned
    if capture.report_attempted:
        raise RuntimeError("response report already attempted")
    capture.report_attempted = True
    attempted = False
    retirement = None

    def retire_window():
        nonlocal attempted, retirement
        attempted = True  # An unsuccessful retirement is not retried implicitly.
        capture.window_attempted = True
        def finish_window():
            return self.store.finish_run_window(capture.run_id)
        retirement = _capture_worker(finish_window)
        capture.window_retired = retirement.error is None
        return _resolve_owned(retirement)

    def diagnostics():
        if error is not None:
            from .benchmark_failure import capture_failure
            return capture_failure(self, phase="request", error=_public_failure(capture, error))

    diagnostic = _capture_worker(diagnostics)
    report = _WorkerOutcome()
    failures = []
    try:
        report = _capture_worker(lambda: _finish_run_report(self, capture, status,
            _public_failure(capture, error), retire_window, diagnostic.value, failures))
    finally:
        if not attempted:
            fallback = _capture_worker(retire_window)
        else:
            fallback = _WorkerOutcome()
    return _resolve_owned(report, secondary=(*failures, diagnostic, fallback,
        retirement if retirement is not None else _WorkerOutcome()))


def _finish_run_report(self, capture, status, error, retire_window, failure_diagnostics=None, failures=None):
    """Retire sampler window and stage the ordinary measured report.

    Persistence here remains private worker staging. Suite/controller acceptance
    and publication continue to be the existing resource-owner's responsibility.
    """
    from .planned_client import _capture_worker
    if failures is None:
        failures = []
    unavailable = object()
    display_error = None

    def stage(function, default=None):
        nonlocal display_error
        result = _capture_worker(function)  # Getter AND argument construction.
        failures.append(result)  # Full carriers, even for successful stages.
        if result.error is not None:
            if display_error is None:
                display_error = "response finalization data unavailable"
            return default
        return result.value

    def timestamps():
        if capture.finished_at_ns is None:
            capture.finished_at_ns = time.time_ns()
        if capture.finished_monotonic_ns is None:
            capture.finished_monotonic_ns = time.monotonic_ns()
        return capture.finished_at_ns, capture.finished_monotonic_ns
    finished_at_ns, finished_monotonic_ns = stage(timestamps, (None, None))
    private = stage(lambda: getattr(capture, "private_input", False), True)
    display_error = stage(lambda: ("local input request failed" if private
        else f"{type(error).__name__}: {error}") if error is not None else None,
        "response finalization data unavailable") or display_error
    stage(lambda: self._set(finished_at=finished_at_ns / 1_000_000_000, error=display_error))

    def online_telemetry():
        time.sleep(0.6)
        if capture.online_started_at_ns is not None:
            self._capture_online_telemetry()
    stage(online_telemetry)
    metrics = stage(retire_window, {})  # Exactly one attempt.
    stage(lambda: setattr(capture, "process_metrics", metrics))

    # Cache EACH independent acquisition once. A failed getter is unavailable,
    # never implicitly retried by a later, otherwise independent stage.
    client = stage(lambda: self._client, unavailable)
    topology = stage(lambda: self._topology, unavailable)
    fss = stage(lambda: getattr(self, "_fss", False), unavailable)
    model_id = stage(lambda: self.config.model_id, unavailable)
    requires_preparation = (stage(lambda: topology.requires_preparation, unavailable)
        if topology is not None and topology is not unavailable else unavailable)
    roles = stage(lambda: tuple(item.role for item in topology.statuses), None) if (
        topology is not None and topology is not unavailable) else (
        () if topology is None else None)

    def filter_metrics():
        if requires_preparation is False or fss is True:
            metrics.pop("preparation", None)
    stage(filter_metrics)
    worker_roles = stage(lambda: roles is not None and set(roles) in (
        {"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"}, {"worker_a", "worker_b", "dealer"}), False)
    after = stage(lambda: topology.worker_process_metrics(), {}) if worker_roles else {}

    def worker_metrics():
        if worker_roles:
            for role in roles:
                before_value = (capture.worker_metrics_before or {}).get(role, {})
                after_value = after.get(role, {})
                before_cpu, after_cpu = before_value.get("cpu_ns"), after_value.get("cpu_ns")
                metrics[role] = {
                    "cpu_seconds": (max(0.0, (after_cpu - before_cpu) / 1_000_000_000)
                                    if before_cpu is not None and after_cpu is not None
                                    and after_cpu >= before_cpu else None),
                    "rss_peak_bytes": after_value.get("peak_rss_bytes"),
                }
                if fss is True:
                    from .benchmark_delegated import fss_phase_timing_delta
                    timing = fss_phase_timing_delta(
                        before_value.get("phase_timing"), after_value.get("phase_timing"))
                    if timing is not None:
                        metrics[role]["phase_timing"] = timing
    stage(worker_metrics)

    def completed_contract():
        if client is not None and client is not unavailable and fss is True and status == "completed":
            from .benchmark_delegated import completed_fss_contract
            manifest = getattr(client._core, "_completed_program", None)
            if manifest is not None:
                self._runtime_contract = completed_fss_contract(self._runtime_contract, manifest)
    stage(completed_contract)

    def inventory_status():
        if (client is not None and client is not unavailable and fss is False
                and model_id is not unavailable and (topology is None or requires_preparation is True)):
            return client.prepared_inventory_status(model_id)
        return {}
    inventory = stage(inventory_status, {})
    baseline = stage(lambda: (capture.inventory_consumed_before, capture.inventory_burned_before), (None, None))
    consumed, burned = stage(lambda: self._inventory_totals(inventory), baseline)
    audit_after = stage(lambda: self._audit_snapshot(
        _client=None if client is unavailable else client), {})
    privacy_delta = stage(lambda: {key: max(0, value - capture.audit_before.get(key, 0))
        for key, value in audit_after.items()}, {})
    stage(lambda: setattr(self, "_last_privacy_delta", privacy_delta))

    def decode_window():
        from .topology_accounting import measured_decode_window
        decode_roles = ("client", *roles) if topology is not None and roles is not None else (
            ("client", "preparation", "inference") if topology is None else None)
        decode_measured = (fss is False and decode_roles is not None and status == "completed"
            and capture.token_usage_authoritative and capture.output_tokens is not None
            and capture.output_tokens > 0)
        decode_bytes = decode_tokens = None
        if decode_measured:
            window = measured_decode_window(privacy_delta, output_tokens=capture.output_tokens, roles=decode_roles)
            if window is not None:
                decode_bytes, decode_tokens = window
        return decode_bytes, decode_tokens
    decode_bytes, decode_tokens = stage(decode_window, (None, None))

    def persist_report():
        from .benchmark_history import BenchmarkRun
        if model_id is unavailable:
            raise RuntimeError("response report model unavailable")
        run = BenchmarkRun(
            run_id=capture.run_id, status=status, model_id=model_id,
            model_fingerprint=self._model_fingerprint, max_output_tokens=capture.max_output_tokens,
            cold=capture.cold, warm=not capture.cold, started_at_ns=capture.started_at_ns,
            preparation_started_at_ns=capture.preparation_started_at_ns,
            preparation_finished_at_ns=capture.preparation_finished_at_ns,
            online_started_at_ns=capture.online_started_at_ns, first_token_at_ns=capture.first_token_at_ns,
            last_token_at_ns=capture.last_token_at_ns, finished_at_ns=finished_at_ns,
            full_seconds=(finished_monotonic_ns - capture.started_monotonic_ns) / 1_000_000_000,
            preparation_seconds=((capture.preparation_finished_monotonic_ns - capture.preparation_started_monotonic_ns)
                / 1_000_000_000 if capture.preparation_started_monotonic_ns is not None
                and capture.preparation_finished_monotonic_ns is not None else None),
            transition_seconds=((capture.online_started_monotonic_ns - capture.preparation_finished_monotonic_ns)
                / 1_000_000_000 if capture.preparation_finished_monotonic_ns is not None
                and capture.online_started_monotonic_ns is not None else None),
            online_seconds=((finished_monotonic_ns - capture.online_started_monotonic_ns)
                / 1_000_000_000 if capture.online_started_monotonic_ns is not None else None),
            ttft_seconds=((capture.first_token_monotonic_ns - capture.online_started_monotonic_ns)
                / 1_000_000_000 if capture.online_started_monotonic_ns is not None
                and capture.first_token_monotonic_ns is not None else None),
            generation_seconds=((capture.last_token_monotonic_ns - capture.first_token_monotonic_ns)
                / 1_000_000_000 if capture.first_token_monotonic_ns is not None
                and capture.last_token_monotonic_ns is not None else None),
            input_tokens=capture.input_tokens, output_tokens=capture.output_tokens,
            token_usage_authoritative=capture.token_usage_authoritative,
            decode_online_body_bytes=decode_bytes, decode_output_tokens=decode_tokens,
            inventory_required=capture.inventory_required, inventory_generated=capture.inventory_generated,
            inventory_reused=capture.inventory_reused,
            inventory_consumed=max(0, consumed - baseline[0]),
            inventory_burned=max(0, burned - baseline[1]), privacy_delta=privacy_delta,
            process_metrics=metrics, failure_type=("private_input_error" if private
                else type(error).__name__) if error is not None else None,
            failure_diagnostics=failure_diagnostics, output_delivery=self._state.get("output_delivery", "incremental"))
        history = self.history
        if history is not None:
            history.add(run)
    stage(persist_report)  # One dispatch, including all constructor/getter work.

    def body_accounting():
        if fss is True:
            from .benchmark_delegated import fss_body_accounting
            self._set(body_accounting=fss_body_accounting({"privacy": privacy_delta, "processes": metrics}),
                      preparation_roles=["dealer"], ttft_scope="sdk_call_to_final_disclosure_including_preprocessing")
    stage(body_accounting)

    def cold_cpu():
        if capture.cold:
            sampled = self._sample_lifetime_cpu()
            with self._lock:
                self._cold_first_response_cpu = sampled
    stage(cold_cpu)

    def publish_state():
        with self._lock:
            if self._active_run is capture:
                self._state.update(phase="ready" if self._services_healthy() else "error",
                                   inventory=inventory, error=display_error)
    stage(publish_state)


def completed_usage(event):
    response = event.get("response") if isinstance(event, dict) else getattr(event, "response", None)
    return _response_usage(response)


def _response_usage(response, *, exact=False):
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return None
    try:
        counts = (usage["input_tokens"], usage["output_tokens"]) if isinstance(usage, dict) else (
            usage.input_tokens, usage.output_tokens)
        if exact:
            if any(type(count) is not int for count in counts):
                return None
            expected_total = sum(counts)
            total = (usage.get("total_tokens", expected_total) if isinstance(usage, dict)
                     else getattr(usage, "total_tokens", expected_total))
            if type(total) is not int or total != expected_total:
                return None
        else:
            counts = tuple(map(int, counts))
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        return None
    return counts if min(counts) >= 0 else None


@contextmanager
def _benchmark_chat_span_errors(span, completion):
    """Record candidate errors while the span is live, before exporter handoff."""
    try:
        yield
    except Exception as error:
        from opentelemetry.trace import Status, StatusCode
        from .quality_outcomes import numeric_rejection

        completion.redact_numeric = completion.numeric_candidate or numeric_rejection(error)
        if completion.redact_numeric:
            # Do not pass the original (or a chained traceback) to OTel.
            # This is telemetry redaction, not benchmark refusal authority.
            with suppress(Exception):
                if span.is_recording():
                    span.add_event("exception", {"exception.type": "benchmark_response_error",
                                                 "exception.message": _BENCHMARK_REQUEST_FAILED})
                    span.set_status(Status(StatusCode.ERROR, _BENCHMARK_REQUEST_FAILED))
        elif span.is_recording():
            # Match OTel automatic recording for other candidate errors.
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, f"{type(error).__name__}: {error}"))
        raise


def run_chat(runtime, prompt, max_output_tokens):
    self = runtime
    capture = getattr(self, "_active_run", None)
    completion = _response_completion_capture.get()
    if completion is not None and completion.root is not capture:
        completion = None
    delta_count = 0
    usage = completed_at = completed_monotonic = response_id = stream = None
    primary = None
    terminal_status = None
    terminal_kinds = {"response.completed", "response.incomplete", "response.cancelled", "response.failed"}
    temperature = _validate_request_temperature(
        capture.temperature if capture is not None else getattr(self.config, "temperature", None))
    if getattr(self, "_delegated", False):
        temperature = 0.0 if temperature is None else temperature
    capture_digest = _validate_output_digest_capture(getattr(self.config, "capture_output_digest", False))
    self._set(sampling=_sampling_choice(temperature), capture_output_digest=capture_digest)

    def response_call(call, *args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception as error:
            if completion is not None and completion.numeric_request is not None:
                from .quality_outcomes import numeric_rejection
                completion.numeric_candidate = numeric_rejection(error)
            raise

    try:
        from opentelemetry import trace
        from .telemetry import _private_input, private_span_errors
        private = _private_input.get()
        candidate = not private and completion is not None and completion.numeric_request is not None
        automatic = not private and not candidate
        with (
            trace.get_tracer("pllm.dashboard").start_as_current_span("pllm.chat",
                record_exception=automatic, set_status_on_exception=automatic) as span,
            private_span_errors(span, private),
            _benchmark_chat_span_errors(span, completion) if candidate else nullcontext(),
        ):
            span.set_attribute("gen_ai.request.model", self.config.model_id)
            span.set_attribute("gen_ai.request.max_tokens", max_output_tokens)
            options = {"temperature": temperature} if temperature is not None else {}
            stream = response_call(self._client.responses.create, model=self.config.model_id, input=prompt,
                max_output_tokens=max_output_tokens, stream=True, **options)
            events = iter(stream)
            while True:
                try:
                    event = response_call(next, events)
                except StopIteration:
                    break
                kind = event.get("type") if isinstance(event, dict) else event.type
                if kind == "error":
                    # Reject the report without masking a later iterator error.
                    if completion is not None:
                        completion.benchmark_terminal_accepted = False
                    continue
                now = time.time_ns()
                if kind == "response.created" or kind in terminal_kinds:
                    response = event.get("response") if isinstance(event, dict) else getattr(event, "response", None)
                    event_response_id = (response.get("id") if isinstance(response, dict) else
                                         getattr(response, "id", None))
                    matches_response = response_id is None or (
                        type(event_response_id) is str and event_response_id == response_id)
                    if response_id is None and type(event_response_id) is str and event_response_id:
                        response_id = event_response_id
                if kind in terminal_kinds:
                    usage = (_response_usage(response, exact=True) if kind == "response.incomplete"
                             else self._completed_usage(event))
                    completed_at, completed_monotonic = now, time.monotonic_ns()
                    event_status = kind.removeprefix("response.")
                    reported_status = (response.get("status") if isinstance(response, dict)
                                       else getattr(response, "status", None))
                    status = (event_status if isinstance(response, dict) and "status" not in response
                              else reported_status)
                    if type(status) is not str or status not in {"completed", "incomplete", "cancelled", "failed"}:
                        raise _IncompleteResponseError("response has an invalid terminal status")
                    terminal_status = status
                    if completion is not None:
                        completion.terminal_status = status
                    generation = {"response_status": status}
                    response_error = (response.get("error") if isinstance(response, dict)
                                      else getattr(response, "error", None))
                    clean_terminal = type(kind) is str and matches_response and response_error is None
                    accepted = clean_terminal and kind == "response.completed" and status == "completed"
                    if kind == "response.incomplete" and status == "incomplete":
                        details = response.get("incomplete_details") if isinstance(response, dict) else getattr(
                            response, "incomplete_details", None)
                        reason = details.get("reason") if isinstance(details, dict) else None
                        if type(reason) is str and reason in {"max_output_tokens", "content_filter"}:
                            generation["incomplete_details"] = {"reason": reason}
                            accepted = (clean_terminal and reason == "max_output_tokens"
                                and reported_status == "incomplete"
                                and type(event_response_id) is str and bool(event_response_id)
                                and usage is not None
                                and type(max_output_tokens) is int and usage[1] == max_output_tokens)
                    if completion is not None:
                        # A later terminal cannot repair or replace the first report witness.
                        completion.benchmark_terminal_accepted = (
                            completion.benchmark_terminal_accepted is None and accepted)
                    if capture_digest:
                        text = ("".join(str(content.get("text", ""))
                            for item in response.get("output", []) if item.get("type") == "message"
                            for content in item.get("content", []) if content.get("type") == "output_text")
                            if isinstance(response, dict) else getattr(response, "output_text", None))
                        # Exact historical output commitment bytes.
                        generation["output_text_digest"] = (hashlib.sha256(
                            json.dumps(text, sort_keys=True).encode()).hexdigest() if isinstance(text, str) else None)
                    self._set(generation=generation)
                    continue
                if kind != "response.output_text.delta":
                    continue
                delta_count += 1
                if capture is not None:
                    capture.first_token_at_ns = capture.first_token_at_ns or now
                    capture.last_token_at_ns = now
                    monotonic = time.monotonic_ns()
                    capture.first_token_monotonic_ns = capture.first_token_monotonic_ns or monotonic
                    capture.last_token_monotonic_ns = monotonic
                delta = event.get("delta") if isinstance(event, dict) else event.delta
                with self._lock:
                    self._state["text"] += delta or ""
                    self._state["tokens"] = delta_count
                    self._state["first_token_at"] = self._state["first_token_at"] or now / 1_000_000_000
                    self._state["last_token_at"] = now / 1_000_000_000
        if terminal_status is None:
            raise _IncompleteResponseError("response stream ended before a terminal response")
    except BaseException as error:
        primary = error
        _capture_before_cleanup(self, capture, primary)
        raise
    finally:
        from .client import _cleanup_calls

        def close_stream():
            if stream is not None:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()

        def evict_response():
            if response_id:
                core = getattr(self._client, "_core", None)
                evict = getattr(core, "evict_response", None)
                if callable(evict):
                    evict(response_id)

        _cleanup_calls((close_stream, evict_response), primary=primary,
                       private=bool(getattr(capture, "private_input", False)))
    finished = completed_at or time.time_ns()
    if capture is None:
        self._finish_legacy_run(finished, None)
        return terminal_status
    capture.finished_at_ns = finished
    capture.finished_monotonic_ns = completed_monotonic or time.monotonic_ns()
    if usage is not None:
        capture.input_tokens, capture.output_tokens = usage
        capture.token_usage_authoritative = True
    else:
        capture.output_tokens = delta_count
    self._set(tokens=capture.output_tokens, finished_at=finished / 1_000_000_000)
    return terminal_status


def execute_run(runtime, run_id, prompt, max_output_tokens, *, initial=None, _retired=None):
    """Outermost worker completion owner, including policy/binding entry and exit."""
    import asyncio
    from .prompt_input import input_binding_scope, is_token_input
    from .telemetry import private_input_telemetry
    from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

    capture = runtime._active_run
    if capture is None or capture.run_id != run_id:
        return _WorkerOutcome(error=RuntimeError("response Root unavailable"))
    if _retired is not None:
        # Completion half is invoked only AFTER shared executor request
        # retirement; no helper competes for this identity-guarded Root release.
        with runtime._lock:
            if runtime._active_run is capture and capture.window_retired:
                runtime._active_run = None
                runtime._worker = None
                # No monitoring call or I/O in Root retirement.
                with suppress(Exception):
                    window = getattr(runtime, "_benchmark_barrier_window", None)
                    if window is not None and window.capture is capture:
                        window.retired_capture = capture
        return _retired
    with runtime._lock:
        numeric_request = getattr(runtime, "_benchmark_numeric_request", None)
    if (type(numeric_request) is not _BenchmarkNumericRequest or numeric_request.run_id != run_id):
        numeric_request = None
    completion = _ResponseCompletionCapture(capture, numeric_request)
    body = _WorkerOutcome()

    def acquire():
        window = getattr(runtime, "_benchmark_barrier_window", None)
        if window is not None:
            with suppress(Exception):
                window.start(capture)
        capture.audit_before = runtime._audit_snapshot()
        capture.protocol_start_cursor = runtime.store.start_protocol_window()
        topology = runtime._topology
        if topology is not None and {item.role for item in topology.statuses} in (
                {"worker_a", "worker_b"}, {"worker_a", "worker_b", "worker_c"},
                {"worker_a", "worker_b", "dealer"}):
            capture.worker_metrics_before = topology.worker_process_metrics()
        roles = ("client", *(item.role for item in topology.statuses)) if topology is not None else ("client",)
        runtime.store.begin_run_window(run_id, roles=roles)
        runtime._set(protocol_start_cursor=capture.protocol_start_cursor)

    def bound():
        nonlocal body
        token = _response_completion_capture.set(completion)

        def invoke_binding():
            nonlocal body
            binding = None
            if is_token_input(prompt):
                binding = next((item for item in getattr(runtime, "_input_bindings", ())
                                if item.ids is prompt["ids"]), None)
            with input_binding_scope(binding):
                body = _capture_worker(_execute_bound_run, runtime, run_id, prompt, max_output_tokens)

        binding_outcome = _capture_worker(invoke_binding)
        reset_outcome = _capture_worker(lambda: _response_completion_capture.reset(token))
        body = _settle_owned(body, secondary=(binding_outcome, reset_outcome))

    def policy():
        nonlocal body
        with private_input_telemetry(is_token_input(prompt)):
            binding = _capture_worker(bound)
            body = _settle_owned(body, secondary=(binding,))

    acquisition = _capture_worker(acquire) if initial is None or initial.error is None else initial
    policy_outcome = _capture_worker(policy) if acquisition.error is None else _WorkerOutcome()
    outcome = _settle_owned(acquisition if acquisition.error is not None else body,
                            secondary=(policy_outcome,))
    designated = outcome._ledger.primary if outcome._ledger is not None else outcome.error
    status = ("cancelled" if isinstance(designated, asyncio.CancelledError)
              or completion.terminal_status == "cancelled" else "failed"
              if outcome.error is not None else outcome.value)
    if status not in {"completed", "incomplete", "cancelled", "failed"}:
        status = "failed"
        outcome = _settle_owned(outcome,
            secondary=(_WorkerOutcome(error=RuntimeError("response run has no terminal status")),))
    # Benchmark history has a binary result. Keep SDK status and the owned
    # outcome unchanged, including cancellation and cleanup precedence.
    accepted = completion.benchmark_terminal_accepted
    report_status = "completed" if (
        (status == "completed" and accepted is not False) or
        (status == "incomplete" and accepted is True and capture.token_usage_authoritative
         and type(capture.max_output_tokens) is int and capture.output_tokens == capture.max_output_tokens)
    ) else "failed"
    try:
        def report_run():
            error = _public_failure(capture, outcome.error)
            if ((completion.numeric_candidate or completion.redact_numeric)
                    and error is outcome.error and error is not None):
                # Reporting can publish before verification finishes. Never
                # format the live refusal (or a collision containing it).
                error = RuntimeError(_BENCHMARK_REQUEST_FAILED)
            return runtime._finish_run(capture, report_status, error)
        report = _capture_worker(report_run)
        outcome = _settle_owned(outcome, secondary=(report,))
    finally:
        # A replacement report getter/call can fail before finish_run enters.
        # Its one dispatch is still an attempt; independently retire the sampler.
        capture.report_attempted = True
        if not capture.window_attempted:
            capture.window_attempted = True
            retired = _capture_worker(lambda: runtime.store.finish_run_window(capture.run_id))
            capture.window_retired = retired.error is None
            outcome = _settle_owned(outcome, secondary=(retired,))
        def publish_finalization():
            with runtime._lock:
                if report.error is not None or not capture.window_retired:
                    runtime._state.update(phase="error", error="response finalization failed")

        publication = _capture_worker(publish_finalization)
        outcome = _settle_owned(outcome, secondary=(publication,))
    if (completion.numeric_candidate and status == "failed"
            and completion.terminal_status is None and completion.benchmark_terminal_accepted is None
            and capture.window_retired and not runtime._stopping.is_set()):
        from .quality_outcomes import numeric_rejection
        error = outcome.error
        ledger = outcome._ledger
        # A selected primary alone is not proof: ordinary secondary failures
        # can be carried by its ledger without changing the presented type.
        if (numeric_rejection(error) and ledger is not None and ledger.primary is error
                 and len(ledger.errors) == 1 and ledger.errors[0] is error
                 and error.__cause__ is None and error.__context__ is None
                 # Some provider cleanup/accounting failures are recorded as
                 # exception notes rather than separate owned ledger entries.
                 and not getattr(error, "__notes__", None)):
            verified = _capture_worker(lambda: runtime.history is numeric_request.history
                                       and numeric_request.history._has_failed_run(run_id))
            if verified.error is None and verified.value is True:
                numeric_request.code = _NUMERIC_REFUSAL
                # Expected benchmark result, not an SDK success or an accepted
                # row. Return no original and let later lifecycle faults settle
                # independently through the ordinary dashboard owner.
                return _WorkerOutcome()
            outcome = _settle_owned(outcome, secondary=(verified,))
    return outcome


def _execute_bound_run(runtime, run_id, prompt, max_output_tokens):
    self = runtime
    assert self._client is not None
    capture = self._active_run
    if capture is None or capture.run_id != run_id:
        return
    preflight_complete = False
    try:
        from .prompt_input import admit_input
        experiment = getattr(self.config, "experiment", None)
        admitted = admit_input(prompt, None if experiment is None else experiment.budget,
                               output_tokens=max_output_tokens, experiment=experiment)
        if admitted is not None:
            prompt = admitted
            recheck = getattr(self, "_input_preflight", None)
            if recheck is not None:
                recheck()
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
        from .planned_client import _WorkerOutcome, _capture_worker, _resolve_owned
        body = _WorkerOutcome()

        def scoped():
            nonlocal body
            with self._client.tokenizer_scope():
                body = _capture_worker(self._execute_scoped_run, run_id, prompt, max_output_tokens)
                _capture_before_cleanup(self, capture, body.error)

        scope = _capture_worker(scoped)
        return _resolve_owned(body, secondary=(scope,))
    except Exception as exc:
        if not preflight_complete and capture.preparation_finished_at_ns is None:
            capture.preparation_finished_at_ns = time.time_ns()
        raise


def execute_prepared_run(runtime, run_id, prompt, max_output_tokens):
    self = runtime
    capture = self._active_run
    if capture is None or capture.run_id != run_id:
        return
    try:
        if self._topology is not None and self._topology.requires_preparation and not getattr(self, "_fss", False):
            capture.preparation_started_at_ns = time.time_ns()
            capture.preparation_started_monotonic_ns = time.monotonic_ns()
            self._set(preparation_started_at=capture.preparation_started_at_ns / 1_000_000_000)
            previous = self._client.prepared_inventory_status(self.config.model_id)
            capture.inventory_consumed_before, capture.inventory_burned_before = self._inventory_totals(previous)
            required = self._client.prepared_rows_for_response(prompt, max_output_tokens, model=self.config.model_id)
            capture.inventory_required = int(required)
            capture.input_tokens = max(0, required - max(0, max_output_tokens - 1))
            admission = getattr(self, "memory_preflight", None)
            if admission is not None and capture.input_tokens > admission["estimate"]["max_input_tokens"]:
                raise ValueError("input exceeds the memory-admitted workload")
            preparation = self._client.prepare_response(prompt, max_output_tokens, model=self.config.model_id) or {}
            capture.inventory_generated = max(0, int(preparation.get("generated", 0)))
            inventory = self._client.prepared_inventory_status(self.config.model_id)
            if inventory.get("id") != previous.get("id"):
                self._inventory_burned_total += int(previous.get("burned", 0))
                self._inventory_consumed_total += int(previous.get("consumed", 0))
            else:
                capture.inventory_reused = min(required, max(0, int(previous.get("available", 0))))
            capture.inventory_consumed_before, capture.inventory_burned_before = self._inventory_totals(inventory)
            capture.preparation_finished_at_ns = time.time_ns()
            capture.preparation_finished_monotonic_ns = time.monotonic_ns()
            self._set(preparation_finished_at=capture.preparation_finished_at_ns / 1_000_000_000)
        else:
            inventory = {"required": False}
        time.sleep(0.6)
        telemetry = self.store.snapshot()
        capture.online_started_at_ns = time.time_ns()
        capture.online_started_monotonic_ns = time.monotonic_ns()
        audit = self._audit_snapshot()
        cpu = telemetry["services"]["pllm-preparation"].get("cpu_seconds")
        with self._lock:
            self._online_traffic_baseline = dict(telemetry["traffic"])
            self._preparation_cpu_baseline = None if cpu is None else float(cpu)
            self._preparation_attempts_baseline = audit.get("preparation_attempts", 0)
            self._online_traffic_final = None
            self._preparation_online_cpu_final = None
            self._preparation_online_operations = 0
            self._state.update(phase="online", started_at=capture.online_started_at_ns / 1_000_000_000,
                               inventory=inventory)
    except Exception as exc:
        if capture.preparation_finished_at_ns is None:
            capture.preparation_finished_at_ns = time.time_ns()
        raise
    return self._run_chat(prompt, max_output_tokens)


def run_local(runtime, *, prompt, max_output_tokens, run_id, temperature, deadline):
    """Dispatch inside the already owned worker; never launch another executor."""
    from .prompt_input import admit_input
    import threading
    if threading.get_ident() == runtime._asgi_thread:
        raise RuntimeError("cannot block a request's event loop")
    if getattr(runtime._request_context, "active", False):
        raise RuntimeError("cannot nest a request wait in its executor")
    experiment = runtime.config.experiment
    admitted = admit_input(prompt, None if experiment is None else experiment.budget,
                           output_tokens=max_output_tokens)
    _, worker = runtime._begin_run(admitted if admitted is not None else prompt, max_output_tokens,
                                  request_id=run_id, temperature=temperature)
    worker.join(max(0, deadline - time.monotonic()))
    if worker.is_alive():
        raise TimeoutError("benchmark run did not complete before timeout")
    from .planned_client import _WorkerOutcome, _resolve_owned
    with runtime._lock:
        outcome = runtime._run_outcomes.pop(run_id, None)
        runtime._run_workers.pop(run_id, None)
        witness = getattr(runtime, "_benchmark_numeric_request", None)
        active = runtime._active_run
    witnessed = (type(witness) is _BenchmarkNumericRequest and witness.run_id == run_id
                 and witness.code is _NUMERIC_REFUSAL)
    if witnessed and type(outcome) is not _WorkerOutcome:
        raise RuntimeError("benchmark request outcome unavailable")
    _resolve_owned(outcome if outcome is not None else _WorkerOutcome())
    if witnessed and (active is not None or runtime._stopping.is_set()):
        raise RuntimeError("benchmark request did not retire cleanly")
    if time.monotonic() >= deadline:
        raise TimeoutError("benchmark run did not complete before timeout")
    snapshot = runtime.snapshot()
    record = runtime.history.get(run_id)
    if record is None:
        raise RuntimeError("benchmark record could not be read")
    return snapshot, record
