from __future__ import annotations

import json
import copy
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterable, Iterator

from .types import Response, ResponseEvent, response_events
from .prompt_input import _PreparedInput


class ResponsesError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request_error",
        param: str | None = None,
        status_code: int = 400,
    ):
        super().__init__(message)
        self.code = code
        self.param = param
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "message": str(self),
                "type": self.code,
                "param": self.param,
                "code": self.code,
            }
        }


@dataclass(frozen=True, slots=True)
class NormalizedMessage:
    role: str
    text: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_call_id: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"role": self.role, "content": self.text}
        if self.tool_calls:
            value["tool_calls"] = list(self.tool_calls)
        if self.tool_call_id is not None:
            value["tool_call_id"] = self.tool_call_id
        return value


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("message content must be a string or content-item list", param="input")
    chunks: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            raise ResponsesError("content items must be objects", param="input")
        kind = item.get("type")
        if kind in {"input_text", "output_text", "text"}:
            chunks.append(str(item.get("text", "")))
        elif kind == "input_image":
            raise ResponsesError("input_image is unsupported by this text model")
        elif kind == "input_file":
            raise ResponsesError("input_file is unsupported by this text model")
        else:
            raise ResponsesError(
                f"unsupported content item type: {kind!r}", code="unsupported_feature"
            )
    return "".join(chunks)


def normalize_input(value: Any, *, instructions: Any = None) -> list[NormalizedMessage]:
    rows: list[NormalizedMessage] = []
    if instructions:
        if not isinstance(instructions, str):
            raise ResponsesError(
                "Private runtime currently requires string instructions", param="instructions"
            )
        rows.append(NormalizedMessage("system", instructions))
    if isinstance(value, str):
        rows.append(NormalizedMessage("user", value))
        return rows
    if not isinstance(value, list) or not value:
        raise ResponsesError("input must be a non-empty string or list", param="input")
    for item in value:
        if not isinstance(item, dict):
            raise ResponsesError("input items must be objects", param="input")
        kind = item.get("type")
        if kind in {None, "message"}:
            role = str(item.get("role", "user"))
            if role not in {"system", "developer", "user", "assistant", "tool"}:
                raise ResponsesError(f"unsupported role: {role}", param="input")
            rows.append(NormalizedMessage(role, _content_text(item.get("content", ""))))
        elif kind == "function_call":
            name = item.get("name")
            call_id = item.get("call_id")
            arguments = item.get("arguments")
            if not isinstance(name, str) or not name:
                raise ResponsesError("function_call name is required", param="input")
            if not isinstance(call_id, str) or not call_id:
                raise ResponsesError("function_call call_id is required", param="input")
            if not isinstance(arguments, str):
                raise ResponsesError("function_call arguments must be a JSON string", param="input")
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ResponsesError(
                    "function_call arguments must contain JSON", param="input"
                ) from exc
            call = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": parsed_arguments},
            }
            if rows and rows[-1].role == "assistant" and rows[-1].tool_calls:
                previous = rows.pop()
                rows.append(
                    NormalizedMessage(
                        "assistant",
                        previous.text,
                        previous.tool_calls + (call,),
                    )
                )
            else:
                rows.append(NormalizedMessage("assistant", "", (call,)))
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                raise ResponsesError("function_call_output call_id is required", param="input")
            output = item.get("output")
            if not isinstance(output, str):
                output = json.dumps(output, separators=(",", ":"), ensure_ascii=False)
            rows.append(NormalizedMessage("tool", output, tool_call_id=call_id))
        elif kind in {"input_text", "text"}:
            rows.append(NormalizedMessage("user", str(item.get("text", ""))))
        elif kind == "compaction":
            continue
        else:
            raise ResponsesError(
                f"unsupported input item type: {kind!r}", code="unsupported_feature"
            )
    return rows


def prompt_text(messages: Iterable[NormalizedMessage]) -> str:
    return "\n".join(f"{row.role}: {row.text}" for row in messages)


def _render_prompt(messages, descriptor, *, template=None,
                   add_generation_prompt=True, tools=None):
    """Weights-free ordinary admission renderer; a broken template refuses."""
    rows = []
    for item in messages:
        row = dict(item.to_prompt_dict()) if hasattr(item, "to_prompt_dict") else (
            dict(item) if isinstance(item, dict) else {"role": "user", "content": str(item)})
        row["role"] = "system" if row.get("role") == "developer" else str(row.get("role"))
        row["content"] = str(row.get("content", ""))
        rows.append(row)
    selected = descriptor.get("chat_template")
    if selected is None:
        selected = template
    if selected is None:
        suffix = "\nassistant:" if add_generation_prompt else ""
        return "\n".join(f"{row['role']}: {row['content']}" for row in rows) + suffix
    if not isinstance(selected, str):
        raise ResponsesError("source chat template failed: expected a string", param="input")
    try:
        from jinja2 import StrictUndefined
        from jinja2.sandbox import SandboxedEnvironment

        environment = SandboxedEnvironment(
            undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)

        def raise_exception(message):
            raise ResponsesError(str(message), param="input")

        environment.globals["raise_exception"] = raise_exception
        return str(environment.from_string(selected).render(
            messages=rows, add_generation_prompt=bool(add_generation_prompt),
            bos_token=descriptor.get("bos_token", ""),
            eos_token=descriptor.get("eos_token", ""), tools=tools))
    except Exception as error:
        raise ResponsesError("source chat template failed", param="input") from error


def _prompt_snapshot(value):
    """Retain immutable values, including original tokenizer bytes, not a digest."""
    if type(value) is dict:
        return ("dict", tuple((key, _prompt_snapshot(item)) for key, item in sorted(value.items())))
    if type(value) in (list, tuple):
        return (type(value).__name__, tuple(_prompt_snapshot(item) for item in value))
    if value is None or type(value) in (str, bytes, bool, int, float):
        return (type(value).__name__, value)
    raise ResponsesError("unsupported prompt association metadata")


def _prompt_request(body):
    from .http_gateway import validate_response_body
    from .prompt_input import is_token_input, _OwnedIds, reject_prepared_input
    reject_prepared_input(body.get("input"))

    # Match existing delegated fixed-greedy defaults, without modifying caller data.
    if is_token_input(body.get("input")):
        from .http_gateway import validate_local_response_body
        value = body["input"]
        if type(value.get("ids")) is not _OwnedIds:
            raise ResponsesError("token input must be admitted before request snapshot")
        body = validate_local_response_body({**body}, admitted_input=value)
        body = json.loads(json.dumps(body, allow_nan=False))
    else:
        body = json.loads(json.dumps(body, allow_nan=False))
        body = validate_response_body(body)
    for name, default in (("temperature", 0), ("top_p", 1)):
        if body.get(name) is None:
            body[name] = default
    return _prompt_snapshot(body)


@contextmanager
def _prepared_admission(prepared):
    """Failed admission burns an existing attempt without retiring its resources."""
    attachment = _prepared_attachment.get()
    try:
        yield
    except BaseException:
        if prepared is not None:
            try:
                _PreparedPromptUse._burn_admission(prepared, attachment=attachment)
            except BaseException:
                pass
        raise


def _prompt_source(model, config, descriptor, template=None, source_lock_digest=None):
    selected = descriptor.get("chat_template")
    if selected is None:
        selected = template
    return _prompt_snapshot((model.to_spec(), config, descriptor,
                             selected, source_lock_digest))


def _owned_prompt_source(source):
    """Only already-owned metadata; never source.source/resolve_model or loaders."""
    return _prompt_source(source.model, json.loads(source.config_source_bytes),
                          source.tokenizer_descriptor, source_lock_digest=source.source_lock_digest)


@dataclass(frozen=True, slots=True)
class _PreparedPrompt:
    request: tuple
    source: tuple
    messages: tuple
    rendered: str
    ids: tuple[int, ...]
    tokenizer: Any
    pending_source: Any = None


class _PreparedCloseGeneration(threading.Event):
    def __repr__(self):
        return "<_PreparedCloseGeneration>"

    def __reduce__(self):
        return dict, ()


class _PreparedCloseStage:
    def __init__(self, name, index, driver):
        self.name, self.index, self.driver = name, index, driver
        self.state = "UNAUTHORIZED"
        self.version = None
        self.root = None
        self.raw_value = self.raw_error = self.actual_outcome = self.outcome_view = None
        self.returned = self.discharged = False
        self.capture_failure = None
        self.capture_failure_recorded = False
        self.frame_results, self.history_completed = [], []

    def __repr__(self):
        return "<_PreparedCloseStage>"

    def __reduce__(self):
        return dict, ()


def _new_prepared_close_generation(ident, entry):
    from .client import _DeliveryCompletion
    from .planned_client import (_WorkerOutcome, _capture_worker, _settle_owned, _resolve_owned,
                                 _owned_outcome_snapshot, _owned_outcome_restore)
    generation = _PreparedCloseGeneration()
    generation._completion = _DeliveryCompletion()
    generation._thread = ident
    generation._ident = threading.get_ident
    generation._notifications = []
    generation._failures = []
    generation._frames_retired = False
    generation._frame_cleared = set()
    generation._history_retained = False
    generation._resources_retired = False
    generation._owner = None
    generation._claimant = None
    generation._disposition = "UNSTARTED"
    generation._displaced = None
    generation._quarantine = None
    generation._custody_record = None
    generation._version = 0
    generation._active_stage = None
    generation._stages = tuple(_PreparedCloseStage(name, index, ident) for index, name in enumerate(
        ("construction", "history", "tokenizer", "payload", "metadata")))
    generation._stale_views = []
    generation._deferred_result = ("DEFERRED", generation)
    generation._owned_result = ("OWNED", generation)
    generation._observe_result = ("OBSERVE", generation)
    generation._closed_result = ("CLOSED", generation)
    generation._capture = _capture_worker
    generation._snapshot = _owned_outcome_snapshot
    generation._restore = _owned_outcome_restore
    generation._published_view = None
    generation._settle = _settle_owned
    generation._resolve = _resolve_owned
    generation._carrier = _WorkerOutcome
    generation._publish = generation._completion.publish
    generation._notify = generation.set
    generation._wait = generation.wait
    generation._success = _WorkerOutcome()
    generation._entry = _owned_outcome_snapshot(
        entry if type(entry) is _WorkerOutcome else
        _settle_owned(_WorkerOutcome(error=entry)) if entry is not None else generation._success)
    generation._cycle_rejection = _owned_outcome_snapshot(_settle_owned(_WorkerOutcome(
        error=ResponsesError("prepared cleanup cannot advance its request"))))
    generation._pending_view = _owned_outcome_snapshot(_settle_owned(_WorkerOutcome(
        error=ResponsesError("prepared close continuation is pending"))))
    return generation


def _prepared_close_quarantine(generation):
    quarantine = getattr(generation, "_quarantine", None)
    owner = getattr(generation, "_owner", None)
    if (quarantine is None or quarantine.disposition != "RELEASE_UNCONFIRMED") and owner is not None:
        quarantine = owner._close_quarantine
    return (quarantine if quarantine is not None
            and quarantine.disposition == "RELEASE_UNCONFIRMED" else None)


def _settle_prepared_local(generation, seed, value, *, secondary=()):
    """Keep local Q's opaque value, not a value chosen by shared settlement."""
    composed = generation._settle(seed, secondary=secondary)
    fresh = generation._restore(generation._snapshot(composed))
    fresh.value = value
    return fresh


def _observe_prepared_close_generation(generation):
    """Observe this exact generation, never a replacement owner close attempt."""
    from .client import _DeliveryCompletion
    from .planned_client import _WorkerOutcome
    quarantine = _prepared_close_quarantine(generation)
    if quarantine is not None:
        return quarantine.restore(quarantine.blocked_view)
    if type(getattr(generation, "_completion", None)) is not _DeliveryCompletion:
        return _WorkerOutcome(error=ResponsesError("foreign prepared close generation"))
    if not generation._completion.done() and generation._thread == threading.get_ident():
        return _WorkerOutcome(error=ResponsesError("prepared prompt cleanup is already running"))
    interrupted = []
    while not generation._completion.done():
        quarantine = _prepared_close_quarantine(generation)
        if quarantine is not None:
            return quarantine.restore(quarantine.blocked_view)
        waited = generation._capture(generation._wait, 0.01)
        if waited.error is not None:
            interrupted.append(waited)
    # A later notification error remains retained on the generation, but cannot
    # retroactively change this observer's snapshot or the immutable completion.
    published = generation._published_view
    notifications = tuple(generation._notifications)
    quarantine = _prepared_close_quarantine(generation)
    if quarantine is not None:
        return quarantine.restore(quarantine.blocked_view)
    return _settle_prepared_local(generation, generation._restore(published), published.value,
        secondary=(*(generation._restore(view) for view in notifications), *interrupted))


class _PreparedPromptUse(_PreparedInput):
    """Private one-attempt seat, separate from immutable prepared data."""

    def __init__(self, payload, *, _metadata_owner=None):
        self._payload = payload
        self._tokenizer = None if payload is None else payload.tokenizer
        self._closed = False
        self._used = False
        self._binding_started = False
        self._metadata_owner = _metadata_owner
        self._failure = None  # Inactive construction/count frames, retired before refund.
        self._claimed = False
        self._claimant = None
        self._attachment = None
        self._lock = threading.Lock()
        self._close_thread = None
        self._close_event = None
        self._close_failed = False
        self._close_failure_serial = 0
        self._close_error = None
        self._close_history = []
        self._close_quarantine = None

    @classmethod
    def _empty(cls):
        return cls(None)

    def _reserve_metadata(self, amount):
        from pllm.deployment.resources import reserve_incremental_memory

        with self._lock:
            if self._closed or self._metadata_owner is not None:
                raise ResponsesError("prepared prompt already owns metadata or is retired")
        reservation = reserve_incremental_memory(amount)
        with self._lock:
            if self._closed or self._close_thread is not None or self._metadata_owner is not None:
                raise ResponsesError("prepared prompt already owns metadata or is retired")
            # The attempt/lease roots self BEFORE entering the actual manager.
            self._metadata_owner = reservation
        reservation.__enter__()

    def _adopt_tokenizer(self, tokenizer):
        with self._lock:
            if self._closed or self._tokenizer is not None or self._payload is not None:
                raise ResponsesError("prepared prompt already owns a tokenizer or is retired")
            self._tokenizer = tokenizer

    def _complete_payload(self, payload):
        with self._lock:
            if self._closed or self._payload is not None or payload.tokenizer is not self._tokenizer:
                raise ResponsesError("prepared prompt cannot complete its payload")
            self._payload = payload
        return self

    def claim(self, *, claimant=None):
        quarantine = self._close_quarantine
        if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
            raise quarantine.blocked_view.error
        with self._lock:
            if (self._claimed or self._used or self._closed or self._close_thread is not None
                    or self._close_failed or self._failure is not None
                    or self._claimant is not None or self._payload is None):
                raise ResponsesError("prepared prompt already attached or retired")
            self._claimed = True
            self._claimant = self if claimant is None else claimant
        return self

    def _burn_admission(self, *, attachment):
        """Burn only currently authenticated admission custody, never a snapshot."""
        if type(self) is not _PreparedPromptUse:
            raise ResponsesError("foreign prepared prompt admission owner")
        if attachment is None:
            with self._lock:
                if (not self._claimed and self._claimant is None and not self._used
                        and not self._closed and self._close_thread is None
                        and not self._close_failed and self._failure is None
                        and self._payload is not None):
                    self._used = True
            return
        if type(attachment) is not _PreparedAttachment or attachment.owner is not self:
            raise ResponsesError("foreign prepared prompt admission attachment")
        with attachment._lock:
            with self._lock:
                if (attachment._begun and attachment._committed
                        and not attachment._forwarded and not attachment._aborted
                        and self._attachment is attachment and self._claimed
                        and self._claimant is attachment and not self._used
                        and not self._closed and self._close_thread is None
                        and not self._close_failed and self._failure is None
                        and self._payload is not None):
                    self._used = True

    def close_unclaimed(self):
        with self._lock:
            if self._claimed:
                return
            # Burn admission before dropping the mutex. A racing claim cannot
            # acquire resources whose unclaimed retirement has already begun.
            self._claimant = self
        self.close()

    def _abort_attachment(self, claimant):
        with self._lock:
            if not self._claimed or self._claimant is not claimant:
                raise ResponsesError("prepared prompt attachment claimant changed")
        self.close()  # Never rearm a failed/aborted claim.

    def _bind_owned_source(self, body, source):
        """Bind provisional metadata ONCE, only after caller's real source admission.

        This does not admit a source. _produce's original _ensure_source remains
        the source/resource authority and runs after prompt length validation.
        """
        from dataclasses import replace
        with self._lock:
            if self._payload is None or self._used:
                raise ResponsesError("prepared prompt already consumed or retired")
            pending = self._payload.pending_source
            if pending is None:
                return  # Fully bound retained-owner path, checked by consume.
            if self._binding_started:
                raise ResponsesError("prepared prompt binding already attempted")
            self._binding_started = True
            original = self._payload
        replacement = None
        try:
            if original.request != _prompt_request(body):
                raise ResponsesError("prepared request association changed")
            pending.check_source(source)
            replacement = replace(original,
                source=_owned_prompt_source(source), pending_source=None)
            with self._lock:
                if (self._closed or self._close_thread is not None or self._used
                        or self._payload is not original):
                    raise ResponsesError("prepared prompt binding lost original custody")
                self._payload = replacement
        except BaseException:
            with self._lock:
                self._used = True  # Failure/unwind cannot retry a different source.
            raise
        finally:
            original = replacement = pending = None  # Final decrefs outside lock.
    def consume(self, body, source):
        with self._lock:
            if self._payload is None or self._used:
                raise ResponsesError("prepared prompt already consumed or retired")
            self._used = True  # Mismatch burns this attempt too.
            payload = self._payload
        try:
            if payload.pending_source is not None:
                raise ResponsesError("prepared prompt still needs original source admission")
            if payload.request != _prompt_request(body) or payload.source != source:
                raise ResponsesError("prepared prompt request/source association changed")
            return payload.tokenizer, payload.ids
        finally:
            payload = None  # A mismatch traceback must not outlive metadata refund.

    @staticmethod
    def _prepare_close_candidate(entry):
        # Owner binding occurs only at the atomic nonjoining claim. This also
        # permits preallocation before a producer acquires its prepared owner.
        ident = threading.get_ident()
        candidate = _new_prepared_close_generation(ident, entry)
        from .delegated_protocol import clear_failure_frames
        from .request_lifecycle import _request_stack
        previous_generation = previous_error = None
        generation = candidate
        outcome = candidate._success

        def custody(owner):
            frame = getattr(_request_stack, "frame", None)
            attempt = None if frame is None or not frame.active else frame.attempt
            if attempt is None:
                with owner._lock:
                    guard = owner._close_quarantine
                    current = None if guard is None else guard.record
                    if (current is not None and current.thread == generation._ident() and current.acquired
                            and guard.token is current.token and guard.prepared_owner is owner):
                        attempt = current.attempt
            if attempt is None:
                return None
            with attempt._state_lock:
                current = attempt._invocation_record
                if (current is not None and current.owns and current.acquired
                        and attempt._invocation_owner is current.token
                        and attempt._invocation_thread == generation._ident()):
                    return current
            return None

        def authority_locked():
            owner = generation._owner
            guard = owner._close_quarantine
            if guard is not None:
                if guard.disposition == "RELEASE_UNCONFIRMED":
                    return guard
                if guard.disposition == "READY":
                    return "WAIT"
            if (owner._close_event is not generation or owner._close_thread is not generation._claimant
                    or generation._claimant != generation._ident()
                    or generation._completion.done() or generation._disposition not in {"RUNNING", "ABORTING"}):
                raise ResponsesError("prepared close authority changed")
            return None

        def pause_or_block(status):
            if status != "WAIT":
                return status.restore(status.blocked_view)
            # Only foreign/non-execution-custody drivers may keep a synchronous
            # continuation alive here. Attempt-owned bodies start after release.
            if custody(generation._owner) is not None:
                return generation._restore(generation._pending_view)
            waited = generation._capture(generation._wait, 0.01)
            if waited.error is not None:
                record(waited)
            return None

        def run_stage(stage, function, *, returns_outcome=False):
            owner = generation._owner
            while stage.state == "UNAUTHORIZED":
                with owner._lock:
                    status = authority_locked()
                    if status is None:
                        if (stage.driver != generation._thread
                                or generation._stages[stage.index] is not stage):
                            raise ResponsesError("prepared stage driver changed")
                        if stage.index >= 2:
                            prerequisites = generation._stages[:2] if stage.index == 2 else (generation._stages[stage.index - 1],)
                            if any(old.state != "COMMITTED" or old.outcome_view.error is not None
                                   or not old.discharged for old in prerequisites):
                                return generation._restore(generation._pending_view)
                        if stage.name == "construction":
                            stage.root = owner._failure
                        elif stage.name == "history":
                            stage.root = tuple(owner._close_history)
                        else:
                            stage.root = getattr(owner, {"tokenizer": "_tokenizer", "payload": "_payload",
                                                        "metadata": "_metadata_owner"}[stage.name])
                        generation._version += 1
                        stage.version = generation._version
                        stage.state = "INFLIGHT"  # Authorization/action-begin linearization.
                if status is not None:
                    blocked = pause_or_block(status)
                    if blocked is not None:
                        return blocked
            generation._active_stage = stage
            if not stage.returned:
                def action():
                    try:
                        stage.raw_value = function()
                        return stage.raw_value
                    except BaseException as error:
                        stage.raw_error = error
                        raise
                    finally:
                        stage.returned = True
                        stage.state = "RESULT_RETAINED"
                try:
                    stage.actual_outcome = generation._capture(action)
                except BaseException as error:
                    stage.capture_failure = error
            # Capturing saved truth is retryable; physical action is not.
            while stage.outcome_view is None:
                try:
                    actual = stage.actual_outcome
                    if actual is None:
                        actual = (generation._carrier(error=stage.raw_error) if stage.raw_error is not None
                                  else generation._carrier(value=stage.raw_value))
                    if returns_outcome and actual.error is None:
                        if type(actual.value) is not generation._carrier:
                            raise TypeError("prepared stage requires private full carrier")
                        actual = actual.value
                    stage.outcome_view = generation._snapshot(actual)
                except BaseException as error:
                    stage.capture_failure = error
                    guard = _prepared_close_quarantine(generation)
                    if guard is not None:
                        return guard.restore(guard.blocked_view)
                    waited = generation._capture(generation._wait, 0.01)
                    if waited.error is not None:
                        record(waited)
            if stage.capture_failure is not None and not stage.capture_failure_recorded:
                record(generation._carrier(error=stage.capture_failure))
                stage.capture_failure_recorded = True
            while stage.state != "COMMITTED":
                with owner._lock:
                    status = authority_locked()
                    if status is None:
                        if (stage.state != "RESULT_RETAINED" or stage.version != generation._version
                                or stage.driver != generation._thread or generation._stages[stage.index] is not stage):
                            raise ResponsesError("prepared stage commit changed")
                        success = stage.outcome_view.error is None
                        if success and stage.name == "construction":
                            if owner._failure is not stage.root:
                                raise ResponsesError("prepared frame target changed")
                            owner._failure = None
                        elif stage.name == "history":
                            for old, error, cleaned in stage.frame_results:
                                if cleaned:
                                    old._frame_cleared.add(id(error))
                            for old, notifications in stage.history_completed:
                                if len(old._notifications) == notifications:
                                    old._frames_retired = True
                        elif success and stage.name in {"tokenizer", "payload", "metadata"}:
                            attribute = {"tokenizer": "_tokenizer", "payload": "_payload", "metadata": "_metadata_owner"}[stage.name]
                            if getattr(owner, attribute) is not stage.root:
                                raise ResponsesError("prepared stage resource changed")
                            setattr(owner, attribute, None)  # stage.root retains displaced reference.
                        stage.state = "COMMITTED"
                        generation._version += 1
                if status is not None:
                    blocked = pause_or_block(status)
                    if blocked is not None:
                        return blocked
            stage.root = None  # Deliberate discharge outside owner mutex, before dependencies.
            stage.discharged = True
            return generation._restore(stage.outcome_view)

        def record(result):
            if result.error is not None:
                generation._failures.append(generation._snapshot(result))
            return result

        def clear_construction_frames():
            self = generation._owner
            failure = generation._active_stage.root
            if failure is not None:
                clear_failure_frames(failure)
            failure = None

        def clear_historical_frames():
            self = generation._owner
            previous_generation = generation._displaced
            history = generation._active_stage.root
            if (previous_generation is not None and not previous_generation._frames_retired
                    and not any(old is previous_generation for old in history)):
                history = (*history, previous_generation)
            failures = []
            for old in history:
                if old._frames_retired:
                    continue
                notifications = tuple(old._notifications)
                if not old._completion.done():
                    raise ResponsesError("prepared history outcome is pending")
                targets = (old._restore(old._published_view),
                           *(old._restore(view) for view in old._failures),
                           *(old._restore(view) for view in notifications))
                seen = set()
                failed = False
                for target in targets:
                    error = target.error
                    if error is None or id(error) in seen or id(error) in old._frame_cleared:
                        continue
                    seen.add(id(error))
                    cleaned = generation._capture(clear_failure_frames, error)
                    if cleaned.error is not None:
                        record(cleaned)
                        failures.append(cleaned)
                        failed = True
                    else:
                        generation._active_stage.frame_results.append((old, error, True))
                if not failed:
                    generation._active_stage.history_completed.append((old, len(notifications)))
            return generation._settle(generation._success, secondary=failures)

        def retire_tokenizer():
            self = generation._owner
            tokenizer = generation._active_stage.root
            if tokenizer is not None:
                close = getattr(tokenizer, "close", None)
                if close is not None:
                    close()
                close = tokenizer = None

        def release_payload():
            self = generation._owner
            pass  # Root detaches/discharges only at authenticated stage commit.

        def refund_metadata():
            self = generation._owner
            reservation = generation._active_stage.root
            if reservation is not None:
                reservation.close()
            reservation = None

        def retain_history():
            self = generation._owner
            if not generation._history_retained:
                self._close_history.append(generation)
                generation._history_retained = True

        def cleanup():
            # Both independent frame stages run, even if the first fails.
            construction = record(run_stage(generation._stages[0], clear_construction_frames))
            historical = record(run_stage(generation._stages[1], clear_historical_frames, returns_outcome=True))
            if construction.error is not None or historical.error is not None:
                return
            tokenizer = record(run_stage(generation._stages[2], retire_tokenizer))
            if tokenizer.error is not None:
                return
            payload = record(run_stage(generation._stages[3], release_payload))
            if payload.error is not None:
                return
            metadata = record(run_stage(generation._stages[4], refund_metadata))

        def finalize():
            self = generation._owner
            previous_error = None
            while True:
                with self._lock:
                    status = authority_locked()
                    version = generation._version
                    failures = tuple(generation._failures)
                    retired = (all(stage.state == "COMMITTED" and stage.discharged
                                   and stage.outcome_view.error is None for stage in generation._stages[2:])
                               and self._tokenizer is None and self._payload is None and self._metadata_owner is None)
                if status is not None:
                    blocked = pause_or_block(status)
                    if blocked is not None:
                        return blocked
                    continue
                outcome = generation._success
                if failures:
                    seed = generation._restore(generation._entry) if generation._entry.error is not None else generation._success
                    outcome = generation._settle(seed, secondary=tuple(map(generation._restore, failures)))
                if not retired and outcome.error is None:
                    record(generation._carrier(error=ResponsesError("prepared prompt cleanup is pending")))
                    continue
                # Snapshot/settlement/validation are outside the authority mutex.
                view = generation._snapshot(outcome)
                detached = generation._restore(view)
                with self._lock:
                    status = authority_locked()
                    current = version == generation._version and len(failures) == len(generation._failures)
                    if status is None and current:
                        if outcome.error is not None:
                            retain_history()
                        previous_error = self._close_error
                        generation._published_view = view
                        generation._publish(detached)
                        generation._resources_retired = retired
                        self._closed = retired
                        self._close_failed = outcome.error is not None
                        self._close_failure_serial += outcome.error is not None
                        self._close_error = outcome.error
                        self._close_thread = None
                        generation._claimant = None
                        generation._disposition = "FINISHED"
                        break
                generation._stale_views.append(view)
                if status is not None:
                    blocked = pause_or_block(status)
                    if blocked is not None:
                        return blocked
            generation._displaced = previous_error = None
            notified = generation._capture(generation._notify)
            if notified.error is not None:
                generation._notifications.append(generation._snapshot(notified))
                def retain_notification_history():
                    with self._lock:
                        generation._frames_retired = False
                        generation._frame_cleared.discard(id(notified.error))
                        retain_history()
                retained = generation._capture(retain_notification_history)
                if retained.error is not None:
                    generation._notifications.append(generation._snapshot(retained))
            return _observe_prepared_close_generation(generation)

        candidate._body = cleanup
        candidate._record = record
        candidate._finalize = finalize
        candidate._run = _PreparedPromptUse._run_claimed_close
        candidate._abort = _PreparedPromptUse._abort_claimed_close
        candidate._claim = _PreparedPromptUse._claim_close_nonjoining
        candidate._enter = _PreparedPromptUse._enter_claimed_close
        candidate._custody_probe = custody
        candidate._authority_locked = authority_locked
        candidate._pause_or_block = pause_or_block
        return candidate

    def _claim_close_nonjoining(self, candidate):
        if type(candidate) is not _PreparedCloseGeneration:
            raise ResponsesError("foreign prepared close candidate")
        custody = candidate._custody_probe(self)
        with self._lock:
            quarantine = self._close_quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                return quarantine.blocked_result
            if self._closed:
                return self._close_event._closed_result
            if (custody is not None and (candidate._custody_record is not custody
                                        or custody.attempt._prepared_prompt is not self)):
                return candidate._deferred_result
            if self._close_thread is not None:
                return self._close_event._observe_result
            if quarantine is not None and quarantine.disposition == "READY":
                return candidate._deferred_result
            if (candidate._owner is not None or candidate._disposition != "UNSTARTED"
                    or candidate._completion.done() or candidate._thread != candidate._ident()):
                raise ResponsesError("foreign or reused prepared close candidate")
            candidate._owner = self
            candidate._quarantine = self._close_quarantine  # Reciprocal READY guard, if any.
            candidate._claimant = candidate._thread
            candidate._displaced = self._close_event
            self._close_event = candidate
            self._close_thread = candidate._claimant
            return candidate._owned_result

    def _enter_claimed_close(self, generation, disposition):
        if type(generation) is not _PreparedCloseGeneration:
            raise ResponsesError("foreign prepared close generation")
        custody = generation._custody_probe(self)
        while True:
            with self._lock:
                if generation._owner is not self or self._close_event is not generation:
                    raise ResponsesError("foreign prepared close generation")
                quarantine = _prepared_close_quarantine(generation)
                if quarantine is not None:
                    generation._quarantine = quarantine
                    return False
                if (self._close_thread is not generation._claimant
                        or generation._claimant != generation._ident()
                        or generation._completion.done() or generation._disposition != "UNSTARTED"):
                    raise ResponsesError("prepared close claimant changed")
                guard = self._close_quarantine
                waiting = guard is not None and guard.disposition == "READY"
                if custody is not None:
                    return False  # Explicit attempt continuation stays UNSTARTED.
                if not waiting:
                    generation._disposition = disposition
                    generation._version += 1
                    return True
            waited = generation._capture(generation._wait, 0.01)
            if waited.error is not None:
                generation._record(waited)

    def _run_claimed_close(self, generation):
        if type(generation) is not _PreparedCloseGeneration:
            raise ResponsesError("foreign prepared close generation")
        if not generation._enter(self, generation, "RUNNING"):
            guard = _prepared_close_quarantine(generation)
            return (guard.restore(guard.blocked_view) if guard is not None
                    else generation._restore(generation._pending_view))
        try:
            generation._record(generation._capture(generation._body))
        finally:
            outcome = generation._finalize()
        return outcome

    def _abort_claimed_close(self, generation, outcome):
        if type(generation) is not _PreparedCloseGeneration:
            raise ResponsesError("foreign prepared close generation")
        if type(outcome) is not generation._carrier or outcome.error is None:
            raise TypeError("prepared close abort requires private failure carrier")
        if not generation._enter(self, generation, "ABORTING"):
            guard = _prepared_close_quarantine(generation)
            return (guard.restore(guard.blocked_view) if guard is not None
                    else generation._restore(generation._pending_view))
        try:
            generation._record(outcome)
        finally:
            outcome = generation._finalize()
        return outcome

    def close(self):
        import sys
        quarantine = self._close_quarantine
        if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
            return quarantine.resolve(quarantine.restore(quarantine.blocked_view))
        entry = sys.exception()
        # Generator.close() consumes GeneratorExit. Selecting the inherited
        # unwind signal as primary would hide any failure retiring this seat.
        candidate = self._prepare_close_candidate(None if type(entry) is GeneratorExit else entry)
        while True:
            claimed = candidate._capture(candidate._claim, self, candidate)
            if claimed.error is not None or claimed.value[0] != "DEFERRED":
                break
            if candidate._custody_probe(self) is not None:
                return candidate._resolve(candidate._restore(candidate._pending_view))
            waited = candidate._capture(candidate._wait, 0.01)
            if waited.error is not None:
                candidate._record(waited)
        if claimed.error is not None:
            if candidate._owner is self and candidate._disposition == "UNSTARTED":
                outcome = candidate._abort(self, candidate, claimed)
            else:
                outcome = claimed
        else:
            mode, generation = claimed.value
            if mode == "BLOCKED":
                return generation.resolve(generation.restore(generation.blocked_view))
            if mode == "CLOSED":
                return None
            outcome = (candidate._run(self, generation) if mode == "OWNED" else
                       _observe_prepared_close_generation(generation))
        if outcome.error is not None and candidate._entry.error is not None:
            outcome = _settle_prepared_local(candidate, candidate._restore(candidate._entry),
                                            outcome.value, secondary=(outcome,))
        candidate._resolve(outcome)
        return None


_prepared_prompt_request = ContextVar("_prepared_prompt_request", default=None)


class _PreparedAttachment:
    """One authenticated claim, transferable once to the execution owner."""
    def __init__(self, owner):
        self.owner = owner
        self._forwarded = False
        self._committed = False
        self._begun = self._aborted = False
        self._lock = threading.Lock()

    def begin(self):
        with self._lock:
            if self._begun:
                raise ResponsesError("prepared prompt attachment already begun")
            self._begun = True
        self.owner.claim(claimant=self)
        self.owner._attachment = self  # Publication failure retains own claim.

    def commit(self):
        with self._lock:
            if (not self._begun or self._committed or self._aborted
                    or self.owner._claimant is not self):
                raise ResponsesError("prepared prompt attachment already committed")
            self._committed = True

    def abort(self):
        with self._lock:
            if self._forwarded:
                raise ResponsesError("prepared prompt attachment already forwarded")
            self._aborted = True
        self.owner._abort_attachment(self)

    def forward(self, owner, *, claimant=None):
        if type(owner) is not _PreparedPromptUse or owner is not self.owner:
            # Do not even read a supplied foreign owner's lock/property.
            raise ResponsesError("prepared prompt execution already attached")
        with self._lock:
            with self.owner._lock:
                if (not self._begun or not self._committed or self._forwarded or self._aborted
                        or self.owner._attachment is not self or not self.owner._claimed
                        or self.owner._claimant is not self
                        or self.owner._closed or self.owner._close_thread is not None
                        or self.owner._close_failed or self.owner._failure is not None
                        or self.owner._payload is None):
                    raise ResponsesError("prepared prompt execution already attached")
                self._forwarded = True
                owner._claimant = owner if claimant is None else claimant
        return owner


_prepared_attachment = ContextVar("_prepared_attachment", default=None)


def _attach_prepared_prompt(owner, *, carrier=None):
    if type(owner) is not _PreparedPromptUse:
        raise ResponsesError("foreign prepared prompt attachment owner")
    attachment = _PreparedAttachment(owner)
    if carrier is not None:
        from .client import _LocalInputEvents
        if type(carrier) is not _LocalInputEvents or carrier._prepared_attachment is not None:
            raise ResponsesError("foreign prepared prompt attachment carrier")
        carrier._prepared_attachment = attachment  # Root inert custody BEFORE begin can claim.
    try:
        attachment.begin()
        _prepared_attachment.set(attachment)
        attachment.commit()
    except BaseException as primary:
        from .planned_client import _capture_worker, _WorkerOutcome, _resolve_owned
        with owner._lock:
            acquired = owner._claimed and owner._claimant is attachment
        cleanup = _capture_worker(attachment.abort) if acquired else _WorkerOutcome()
        _resolve_owned(_WorkerOutcome(error=primary), secondary=(cleanup,))
    return attachment.owner


def _claim_prepared_for_execution(owner, *, claimant=None):
    if type(owner) is not _PreparedPromptUse:
        raise ResponsesError("foreign prepared prompt execution owner")
    attachment = _prepared_attachment.get()
    if attachment is not None and type(attachment) is not _PreparedAttachment:
        raise ResponsesError("foreign prepared prompt execution attachment")
    return (owner.claim(claimant=claimant) if attachment is None
            else attachment.forward(owner, claimant=claimant))


def _prepare_prompt(body, *, descriptor, tokenizer, source, messages=None,
                     template=None, tools=None, _pending_source=None, _metadata_owner=None,
                     _preparation_owner=None, admitted_input=None):
    from .prompt_input import is_token_input, check_vocabulary, _OwnedIds, reject_prepared_input
    reject_prepared_input(body.get("input"))
    if is_token_input(body.get("input")):
        if (admitted_input is not body["input"]
                or type(admitted_input.get("ids")) is not _OwnedIds):
            raise ResponsesError("token input requires owner admission before preparation")
        check_vocabulary(admitted_input, descriptor.get("vocab_size"))
        payload = _PreparedPrompt(_prompt_request(body), source, (), "",
                                  admitted_input["ids"], tokenizer, _pending_source)
        if _preparation_owner is not None:
            return _preparation_owner._complete_payload(payload)
        return _PreparedPromptUse(payload, _metadata_owner=_metadata_owner)
    body = copy.deepcopy(body)
    descriptor = copy.deepcopy(descriptor)
    messages = copy.deepcopy(messages)
    tools = copy.deepcopy(tools)
    request = _prompt_request(body)
    messages = normalize_input(body["input"], instructions=body.get("instructions")) if messages is None else messages
    rows = [item.to_prompt_dict() if hasattr(item, "to_prompt_dict") else dict(item) for item in messages]
    normalized = _prompt_snapshot(rows)
    rendered = _render_prompt(messages, descriptor, template=template, tools=tools)
    ids = tuple(tokenizer.encode(rendered, add_bos=bool(descriptor.get("add_bos_token", True))))
    if not ids or any(type(item) is not int or item < 0 for item in ids):
        raise ResponsesError("tokenized input contains invalid prompt IDs", param="input")
    payload = _PreparedPrompt(request, source, normalized, rendered, ids, tokenizer, _pending_source)
    if _preparation_owner is not None:
        return _preparation_owner._complete_payload(payload)
    return _PreparedPromptUse(payload, _metadata_owner=_metadata_owner)


def sse_event(event: ResponseEvent) -> bytes:
    payload = json.dumps(event.to_dict(), separators=(",", ":"), ensure_ascii=False)
    return f"event: {event.type}\ndata: {payload}\n\n".encode()


def sse_done() -> bytes:
    return b"data: [DONE]\n\n"


def iter_sse(response: Response, deltas: Iterable[str]) -> Iterator[bytes]:
    for event in response_events(response, deltas):
        yield sse_event(event)
    yield sse_done()


async def aiter_sse(response: Response, deltas: AsyncIterator[str]) -> AsyncIterator[bytes]:
    collected: list[str] = []
    # lifecycle prefix is generated against the final response shape but with empty output
    prefix = list(response_events(response, []))[:4]
    for event in prefix:
        yield sse_event(event)
    seq = 4
    item = response.output[0]
    for delta in [chunk async for chunk in deltas]:
        collected.append(delta)
        yield sse_event(
            ResponseEvent(
                "response.output_text.delta",
                seq,
                {
                    "item_id": item["id"],
                    "output_index": 0,
                    "content_index": 0,
                    "delta": delta,
                    "logprobs": [],
                },
            )
        )
        seq += 1
    # Generate suffix with correct complete text, adjusting sequence numbers.
    suffix = list(response_events(response, collected))[4 + len(collected) :]
    for event in suffix:
        event.sequence_number = seq
        seq += 1
        yield sse_event(event)
    yield sse_done()
