"""Bounded Responses adapter for the request-verified GKM runtime.

The transport owns native execution and retirement. It returns a GkmDecoderResult
only after native finish succeeds; no token, Response, or event callback crosses
that boundary. Streaming is a buffered serialization of the accepted result.
Source admission is metadata-only and lazy. Neither accepted KV nor prompt/token
history is retained by this client.

Internal integration seam: ``cancelled`` passed to execute_request is callable
and has ``record_audit(counters)``. The transport may report one final, flat,
per-request snapshot in its finally block, including failed/retired work. Missing
transport counters remain unavailable, not zero. The optional private
``_result_hook`` observes one bounded accepted result; production leaves it None.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import threading
import time
import sys
from weakref import WeakSet
from types import MappingProxyType
from typing import Any

from pllm.configuration import Experiment

from .client import (
    PrivacyAudit, ProtocolError, ResponseStream, _ScopedTokenizer,
    _normalized_inference_endpoint, _response_contract_fields,
    _DeliveryOwner, _DeliveryTransaction, _authenticate_delivery, _signal_delivery,
    _continue_delivery_transaction, _retire_delivery_transaction, _adopt_delivery,
    _delivery_context,
)
from .delegated_decoder import GkmDecoderResult, result_payload_limit
from .delegated_protocol import BATCH_EXECUTION, clear_failure_frames
from .http_gateway import GatewayError, validate_response_body
from .prepared_queue import PreparedCancellation, prepared_cancellation
from .responses import (normalize_input, _owned_prompt_source, _prepare_prompt,
                        _prepared_prompt_request, ResponsesError)
from .types import Response, response_events
from .planned_client import (
    _WorkerOutcome as _entry_carrier, _capture_worker as _entry_capture,
    _settle_owned as _entry_settle, _resolve_owned as _entry_resolve,
    _owned_outcome_restore as _entry_restore,
    _owned_outcome_snapshot as _entry_snapshot, _emit_prepared_owned as _entry_emit,
    _OwnedProvenance as _entry_provenance, _owned_tag as _entry_tag,
)


_delegated_stack = threading.local()


class _DelegatedExtent:
    """Actual physical call stack, NOT retirement/completion authority."""

    def __init__(self, core, attempt=None):
        self.core, self.attempt = core, attempt
        self.parent = None
        self.active = self.failed = False
        self.normal_stop = False
        self.tickets = []
        self.generation = (attempt._generation if attempt is not None
                           else getattr(core, "_attempt_generation", 0))

    def __enter__(self):
        return self

    def activate(self):
        self.parent = getattr(_delegated_stack, "frame", None)
        _delegated_stack.frame = self
        self.active = True

    def __exit__(self, kind, primary, traceback):
        if not self.active:
            return False
        assert _delegated_stack.frame is self
        _delegated_stack.frame = self.parent
        self.active = False
        if self.failed or (primary is not None and not self.normal_stop):
            parent = self.parent
            while parent is not None:
                parent.failed = True
                parent = parent.parent
            for lease, ticket in self.tickets:
                lease._fail_deferred_close(ticket)
            return False
        # No attempt execution lock or live same-core boundary remains here.
        for lease, ticket in self.tickets:
            try:
                lease._resume_deferred_close(ticket, self.core, self.generation)
            except BaseException as cleanup:
                # Service runs AFTER pop: poison every still-live ancestor,
                # including other cores and ancestors without a ticket yet.
                parent = self.parent
                while parent is not None:
                    parent.failed = True
                    parent = parent.parent
                if primary is None:
                    raise
                primary.add_note(f"deferred lease cleanup failed: {type(cleanup).__name__}")
        return False


def _defer_delegated_close(core, lease):
    """Recognize only a live inherited next/retire/core-close on THIS thread."""
    frame = getattr(_delegated_stack, "frame", None)
    outer = attempt = None
    while frame is not None:
        if frame.active and frame.core is core:
            outer = frame
            if attempt is None and type(frame.attempt) is _Attempt and frame.attempt.owner is core:
                attempt = frame.attempt
        frame = frame.parent
    if outer is None:
        return False
    ticket = lease._defer_from_delegated(core, attempt, outer.generation)
    if not any(owner is lease and saved is ticket for owner, saved in outer.tickets):
        outer.tickets.append((lease, ticket))
    if attempt is not None:
        attempt.cancel()  # Original only; never reread/cancel a later active seat.
    return True


def _has_delegated_extent(core):
    frame = getattr(_delegated_stack, "frame", None)
    while frame is not None:
        if frame.active and frame.core is core:
            return True
        frame = frame.parent
    return False


_BODY_BYTES = 64 << 10
_OUTPUT_BYTES = 1 << 20
_RECORD_BYTES = 4 << 20
_RECORD_COUNT = 64
_TRANSPORT_FIELDS = frozenset({
    "inference_upload_bytes", "inference_download_bytes",
    "inference_control_upload_bytes", "inference_control_download_bytes",
    "inference_server_ns", "inference_stage_calls", "online_steps",
    "generation_prefill_online_body_bytes", "generation_decode_online_body_bytes",
})
_BATCH_TRANSPORT_FIELDS = frozenset({"batch_exchanges", "native_scalar_claims"})
_ROLE_FIELDS = frozenset(
    f"role_link.{role}.{phase}_{direction}_bytes"
    for role in ("worker_a", "worker_b")
    for phase in ("setup", "online", "teardown")
    for direction in ("upload", "download")
)
_COUNTER_FIELDS = _TRANSPORT_FIELDS | _ROLE_FIELDS


def _counter_fields(roles):
    return _TRANSPORT_FIELDS | frozenset(
        f"role_link.{role}.{phase}_{direction}_bytes" for role in roles
        for phase in ("setup", "online", "teardown") for direction in ("upload", "download")
    )


def _admit_source(experiment):
    from .delegated_source import admit_source

    return admit_source(experiment)


def _execute_request(experiment, source, token_ids, output_tokens, connections, timeout, cancelled):
    from .delegated_transport import execute_request

    return execute_request(experiment, source, token_ids, output_tokens,
                           connections, timeout, cancelled)


def _unsupported(param, message):
    return GatewayError(message, param=param, code="unsupported_feature")


def _body_snapshot(body):
    """Bound work before shared validators serialize or walk caller-owned input."""
    remaining, nodes = _BODY_BYTES, 1024

    def charge(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise GatewayError("GKM request exceeds its 64 KiB body limit", status_code=413)

    def visit(value, depth=0):
        nonlocal nodes
        nodes -= 1
        if nodes < 0 or depth > 16:
            raise GatewayError("GKM request exceeds its structure limit", status_code=413)
        if type(value) is str:
            if len(value) > remaining:
                charge(len(value))
            charge(len(json.dumps(value, ensure_ascii=True)))
            return value
        if value is None or type(value) in (bool, int, float):
            if type(value) is int and value.bit_length() > 64:
                raise GatewayError("GKM request integer exceeds its limit")
            if type(value) is float and not math.isfinite(value):
                raise GatewayError("GKM request numbers must be finite")
            charge(len(json.dumps(value)))
            return value
        if type(value) in (list, dict):
            if len(value) > nodes:
                raise GatewayError("GKM request exceeds its structure limit", status_code=413)
            charge(2 + 2 * len(value))
            if type(value) is list:
                return [visit(item, depth + 1) for item in value]
            if any(type(key) is not str for key in value):
                raise GatewayError("GKM request object keys must be strings")
            return {visit(key, depth + 1): visit(item, depth + 1)
                    for key, item in value.items()}
        raise GatewayError("GKM request must contain only JSON values")

    if type(body) is not dict:
        raise GatewayError("Request body must be a JSON object")
    try:
        return visit(body)
    except RuntimeError as error:
        raise GatewayError("GKM request changed during admission") from error


def _text_input(value):
    """Reject input features that normalize_input would ignore or stringify."""
    if isinstance(value, str):
        return
    for item in value:
        kind = item.get("type", "message")
        if kind in ("input_text", "text"):
            if set(item) - {"type", "text"} or not isinstance(item.get("text"), str):
                raise GatewayError("GKM text items require only type and string text", param="input")
            continue
        if kind != "message" or set(item) - {"type", "role", "content"}:
            raise _unsupported("input", "GKM requires fresh text messages; input references and tools are unsupported")
        if item.get("role", "user") not in ("system", "developer", "user", "assistant"):
            raise _unsupported("input", "GKM input role is unsupported")
        content = item.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not content:
            raise GatewayError("GKM message content must be text", param="input")
        for part in content:
            if (not isinstance(part, dict) or set(part) - {"type", "text"}
                    or part.get("type") not in ("input_text", "output_text", "text")
                    or not isinstance(part.get("text"), str)):
                raise _unsupported("input", "GKM supports only string text content")


class _DelegatedAudit(PrivacyAudit):
    """Ordinary audit attributes, omitting transport measurements when unknown."""

    def __init__(self, lock, fields=_COUNTER_FIELDS):
        super().__init__()
        self._lock = lock
        self._totals = dict.fromkeys(fields, 0)

    def begin_transport(self):
        for name in _TRANSPORT_FIELDS | (_BATCH_TRANSPORT_FIELDS & self._totals.keys()):
            setattr(self, name, None)
        self.role_link_bodies.clear()

    def finish_transport(self, snapshot):
        snapshot = snapshot or {}
        for name, prior in self._totals.items():
            value = snapshot.get(name)
            total = None if value is None or prior is None else prior + value
            self._totals[name] = total
            if name in _TRANSPORT_FIELDS | _BATCH_TRANSPORT_FIELDS:
                setattr(self, name, total)
            elif total is not None and name.startswith("role_link."):
                _, role, metric = name.split(".", 2)
                self.role_link_bodies.setdefault(role, {})[metric] = total

    def to_dict(self):
        with self._lock:
            values = {name: value for name in self.__dataclass_fields__
                      if not name.startswith("_") and name != "role_link_bodies"
                      and (value := getattr(self, name)) is not None}
            for role, counters in self.role_link_bodies.items():
                values.update({f"role_link.{role}.{name}": value for name, value in counters.items()})
            values.update({name: value for name, value in self._totals.items()
                            if (name.startswith("peer_link.") or name in _BATCH_TRANSPORT_FIELDS)
                            and value is not None})
            return values


class _NoProviderHTTP:
    def __getattr__(self, name):
        raise ProtocolError("GKM runtime has no ordinary provider control endpoint", 400)


class _ObservationAuthority:
    """Payload-free fail-stop overlay shared by an attempt's observation cells."""
    def __init__(self):
        self.quarantined = self.accountingBlocked = False
        self.blocked_view = self.accounting_view = None

    def __repr__(self):
        return "<_ObservationAuthority>"

    def __reduce__(self):
        return dict, ()


class _AttemptObservationCell:
    """Observation ownership only: no invocation/provider/attempt backlink."""
    def __init__(self, thread, pending, authority, capture, settle, snapshot, restore, state_lock, drain_condition):
        from .client import _DeliveryCompletion
        self.thread, self.pending_view, self.authority = thread, pending, authority
        self.capture, self.settle, self.snapshot, self.restore = capture, settle, snapshot, restore
        self.event = threading.Event()
        self.completion = _DeliveryCompletion()
        self.notifications = []
        self.published_view = self.drain_view = None
        self.finished = self.accountingBlocked = self.ready = False
        self.accounting_blocked_view = None
        self.state_lock = state_lock
        self.drain_condition = drain_condition

    def __repr__(self):
        return "<_AttemptObservationCell>"

    def __reduce__(self):
        return dict, ()


class _InvocationQuarantine:
    """Fail-stop evidence, not an unlock or retirement authority."""
    def __init__(self, record):
        self.record = record
        self.attempt = record.attempt
        self.token = record.token
        self.prepared_owner = None
        self.prepared_generation = None
        self.retirement_generation = None
        self.release_exception = None
        self.available_carrier = None
        self.disposition = "READY"
        self.publication = None
        self.retained = None
        self.blocked = record.settle(record.carrier(error=ProtocolError(
            "request retirement blocked by unconfirmed mutex release", 409)))
        self.blocked_view = record.snapshot(self.blocked)
        self.observation_authority = record.attempt._observation_authority
        if self.observation_authority.blocked_view is None:
            self.observation_authority.blocked_view = self.blocked_view
        self.blocked_result = ("BLOCKED", self)
        self.restore = record.restore
        self.displaced_owner_guard = self.displaced_generation_guard = None
        self.owner_guard_installed = False
        self.execution_confirmed = False
        self.resolve = record.resolve

    def __repr__(self):
        return "<_InvocationQuarantine>"

    def __reduce__(self):
        return dict, ()


class _AttemptInvocation:
    """Existing invocation identity and its deferred, one-shot retirement."""
    def __init__(self, attempt, closing, entry, *, _entry_ticket=None):
        from .client import _DeliveryCompletion
        from .planned_client import (_WorkerOutcome, _capture_worker, _settle_owned, _resolve_owned,
                                     _owned_outcome_snapshot, _owned_outcome_restore)
        from .responses import _PreparedPromptUse, _observe_prepared_close_generation
        self.attempt, self.closing = attempt, closing
        self.token, self.thread = object(), threading.get_ident()
        self.carrier, self.capture = _WorkerOutcome, _capture_worker
        self.shared_settle, self.resolve = _settle_owned, _resolve_owned
        self.settle = self._settle_invocation
        self.snapshot, self.restore = _owned_outcome_snapshot, _owned_outcome_restore
        self.success = _WorkerOutcome()
        self.entry = self.snapshot(_settle_owned(_WorkerOutcome(error=entry)) if entry is not None else self.success)
        if _entry_ticket is not None:
            _entry_ticket.entry_view = self.entry  # Exact established view, before subsequent initialization.
        self.rejection = _settle_owned(_WorkerOutcome(error=ProtocolError(
            "recursive request advancement is not allowed", 409)))
        self.pending = _settle_owned(_WorkerOutcome(error=ProtocolError("request retirement is pending", 409)))
        self.pending_view = self.snapshot(self.pending)
        self.cell = _AttemptObservationCell(self.thread, self.pending_view, attempt._observation_authority,
            self.capture, _settle_owned, self.snapshot, self.restore, attempt._state_lock, attempt._drain_condition)
        self.event = self.cell.event
        self.event._completion = self.cell.completion
        self.event._notifications = self.cell.notifications
        self.publish = self.cell.completion.publish
        self.notify, self.wait = self.event.set, self.event.wait
        self.prepared_candidate = _PreparedPromptUse._prepare_close_candidate(self.restore(self.entry))
        self.prepared_candidate._custody_record = self
        self.observe_prepared = _observe_prepared_close_generation
        self.release, self.acquire = attempt.lock.release, attempt.lock.acquire
        self.finish = attempt._finish_invocation
        self.aggregate_notify = attempt._completion.set
        self.aggregate_notified = False
        self.register = attempt._register_invocation
        self.release_execution = attempt._release_execution
        self.claim_retirement = attempt._claim_retirement_locked
        self.full_stage = attempt._full_stage
        self.invocation_outcome = attempt._invocation_outcome
        self.retain_history = attempt._retain_invocation_history
        self.finish_extent = attempt._finish_invocation_extent
        self.coordinate = attempt._coordinate_retirement
        self.advance = attempt._advance_locked
        self.drain = attempt.owner._drain_request_providers
        self.unregister = attempt.cancellation.unregister
        self.evict = attempt.owner.evict_response
        self.final_cancel = attempt.check_cancelled
        self.failure_observer = attempt._deferred_failure_diagnostic
        self.failure_callback = getattr(attempt.owner, "_fss_failure_observer", None)
        self.extent = _DelegatedExtent(attempt.owner, attempt)
        self.activate, self.exit_extent = self.extent.activate, self.extent.__exit__
        self.quarantine = _InvocationQuarantine(self)
        self.prepared = self.prepared_generation = None
        self.prepared_mode = None
        self.source = self.cleanup = self.success
        self.first_trigger = self.token if closing else None
        self.deferred = closing
        self.rejected = self.delivered = False
        self.registered = self.acquired = self.finished = False
        self.retirement_started = self.retirement_done = False
        self.claim_attempted = False
        self.prepared_transferred = False
        self.roots = self.displaced = None
        self.history_retained = False
        self.published = None
        self.ticket_batches = []
        self.published_view = self.drain_view = None
        self.accountingBlocked = False
        self.accounting_failure = self.post_accounting_failure = None
        self.accounting_call_settled = False
        self.classified = False
        self.accounting_outcome_view = None
        self.classification_refs = None
        self.accounting_blocked_view = self.snapshot(_settle_owned(_WorkerOutcome(
            error=ProtocolError("request accounting is blocked", 409))))
        self.cell.accounting_blocked_view = self.accounting_blocked_view
        if attempt._observation_authority.accounting_view is None:
            attempt._observation_authority.accounting_view = self.accounting_blocked_view
        self.terminal_candidate = False
        self.event_candidate = False
        self.event_rejected = False
        self.delivery_rejection_view = None
        self.source_trigger = self.rejection_trigger = None
        self.trigger_serial = 0
        self.diagnostic_pending = False
        self.diagnostic_inputs = None
        self.diagnostic = self.success
        self.prepared_guard = None
        self.joined_view = None
        self.joined_original_view = None
        self.prepared_joined_view = None
        self.value_affinity_view = None
        self.value_affinity_selected = False
        self.source_invoked = False
        self.owns = False
        self.response_identity = None
        self.eviction_done = False
        self.accounting_evidence_previous = None
        self.presentation = None
        self.cancel_recognized = False
        self.cancel_view = None
        self.late_cancel_retirement_attempted = False
        self.drive = attempt._drive_invocation
        self.finalize = attempt._finalize_invocation
        self.compose_joined = attempt._compose_joined_view
        self.finalize_nonowner = attempt._finalize_nonowner
        self.discharge_accounting = attempt._discharge_successful_accounting
        self.complete_accounting = attempt._complete_invocation_accounting
        self.service_late_cancel = attempt._service_late_cancel
        self.payload_discharged = False

    def _settle_invocation(self, outcome, **kwargs):
        """Local value transport; shared settlement semantics stay unchanged."""
        composed = self.shared_settle(outcome, **kwargs)
        affinity = getattr(self, "value_affinity_view", None)
        if affinity is not None:
            composed = self.restore(self.snapshot(composed))
            composed.value = affinity.value
        return composed

    def _select_value_affinity(self):
        if self.value_affinity_selected:
            return
        joined = (self.joined_original_view if self.joined_original_view is not None
                  else self.prepared_joined_view)
        if joined is None:
            return  # A prepared OBSERVE may still supply Q later in this pass.
        if self.joined_original_view is not None:
            selected = self.joined_original_view
        elif self.source_invoked and self.source.error is not None and not isinstance(self.source.error, StopIteration):
            selected = self.snapshot(self.source)
        elif self.source_invoked and self.source.error is None and joined.error is None:
            selected = self.snapshot(self.source)
        else:
            selected = joined
        self.value_affinity_view = selected
        self.value_affinity_selected = True

    def _discharge_payload(self):
        """Selected drained success only; observation ownership stays in cell."""
        self.payload_discharged = True
        candidate = self.prepared_candidate
        guard = self.quarantine
        if candidate is not None:
            candidate._custody_record = None
            if candidate._quarantine is guard:
                candidate._quarantine = None
        if guard is not None:
            guard.record = guard.retained = guard.attempt = None
            guard.prepared_owner = guard.prepared_generation = guard.retirement_generation = None
            guard.displaced_owner_guard = guard.displaced_generation_guard = None
            guard.available_carrier = guard.publication = guard.blocked = None
        self.source = self.cleanup = self.diagnostic = self.presentation = None
        self.entry = self.published = self.published_view = self.drain_view = None
        self.joined_view = self.joined_original_view = self.delivery_rejection_view = None
        self.prepared_joined_view = self.value_affinity_view = self.cancel_view = None
        self.prepared = self.prepared_candidate = self.prepared_generation = self.prepared_guard = None
        self.roots = self.displaced = self.response_identity = None
        self.classification_refs = self.accounting_outcome_view = None
        self.extent = self.ticket_batches = self.diagnostic_inputs = None
        self.failure_callback = self.quarantine = None
        self.capture = self.shared_settle = self.settle = self.resolve = None
        self.snapshot = self.restore = self.publish = self.notify = self.wait = None
        self.release = self.acquire = self.finish = self.register = self.release_execution = None
        self.aggregate_notify = None
        self.claim_retirement = self.full_stage = self.invocation_outcome = None
        self.retain_history = self.finish_extent = self.coordinate = self.advance = None
        self.drain = self.unregister = self.evict = self.final_cancel = self.failure_observer = None
        self.activate = self.exit_extent = self.drive = self.finalize = self.compose_joined = None
        self.finalize_nonowner = self.discharge_accounting = self.complete_accounting = None
        self.service_late_cancel = None
        self.success = self.rejection = self.pending = self.first_trigger = None
        self.pending_view = self.accounting_blocked_view = self.accounting_evidence_previous = None
        self.attempt = None
        self.cell = self.event = None
        candidate = guard = None

    def __repr__(self):
        return "<_AttemptInvocation>"

    def __reduce__(self):
        return dict, ()


def _observe_attempt_generation(cell):
    """Published outcome only; never substitute drain/accounting for outcome."""
    interrupted = []
    while True:
        if cell.authority.quarantined:
            return cell.restore(cell.authority.blocked_view)
        if cell.completion.done():
            observed = cell.settle(cell.restore(cell.published_view),
                secondary=(*(cell.restore(view) for view in cell.notifications), *interrupted))
            observed.value = cell.published_view.value
            return observed
        if cell.thread == threading.get_ident():
            return cell.restore(cell.pending_view)
        waited = cell.capture(cell.event.wait, 0.01)
        if waited.error is not None:
            interrupted.append(waited)


def _wait_attempt_classification(cell):
    """Timed blocking independent of the early semantic-outcome event."""
    with cell.drain_condition:
        if (cell.authority.quarantined or cell.accountingBlocked
                or cell.authority.accountingBlocked or cell.ready):
            return
        cell.drain_condition.wait(timeout=0.01)


class _EntryFailureStage:
    def __init__(self):
        self.state = "UNSTARTED"
        self.raw = None
        self.input_full_carriers = ()
        self.full = None

    def __repr__(self):
        return "<_EntryFailureStage private>"

    def __reduce__(self):
        return (dict, ())


class _InvocationEntryTicket:
    """Preconstruction custody only; no request seat or execution authority."""
    def __init__(self, record, entry):
        self.record, self.entry = record, entry
        self.custody_record = record
        self.entry_view = None
        self.entry_view_discarded = False
        self.state = "ARMED"
        self.full_failure = None
        self.presentation_state = "UNSTARTED"
        self.source_delivery_state = "UNCLAIMED"
        self.prepared_presentation = None
        self.presentation_fault_stage = None
        self.stages = {name: _EntryFailureStage() for name in (
            "constructor", "constructor_capture", "registration", "registration_capture",
            "shell_discharge", "discharge_capture", "shell_clearing", "rejected_completion", "failure_composition",
            "presentation_preparation", "emission")}
        self.stages["rejected_completion"].capture_raw = None
        self.raw_constructor_failure = self.raw_registration_failure = None
        self.raw_capture_failure = self.raw_composition_failure = self.raw_discard_failure = None
        self.constructor = _AttemptInvocation.__init__
        self.registration = _Attempt._register_invocation
        self.discharge = _AttemptInvocation._discharge_payload

    def __repr__(self):
        return "<_InvocationEntryTicket private>"

    def __reduce__(self):
        return (dict, ())


def _fail_entry_ticket(attempt, ticket, available=None, *, presentation_fault=None):
    # Even a wrapper failure after a successful register remains rooted. Never
    # infer counter rollback or retry construction/registration from an error.
    displaced = None
    with attempt.owner._lock:
        with attempt._state_lock:
            # Keep every displaced owner alive through both mutex exits.
            displaced = (attempt._entry_tickets.get(id(ticket)), ticket.full_failure,
                         attempt._success_release_record, attempt._success_release_failure,
                         attempt._success_release_ticket)
            attempt._entry_tickets[id(ticket)] = ticket
            ticket.state = "FAILED"
            if available is not None:
                ticket.full_failure = available
            if presentation_fault is not None:
                if ticket.presentation_fault_stage is None:
                    ticket.presentation_fault_stage = presentation_fault
                ticket.presentation_state = "FAULTED"
            if attempt._success_release_state != "FAILED":
                attempt._success_release_record = ticket.custody_record
                attempt._success_release_failure = available
                attempt._success_release_ticket = ticket
                attempt._success_release_thread = threading.get_ident()
                attempt._success_release_state = "FAILED"
    displaced = None


def _fault_entry_presentation(attempt, ticket, name, *, delivery_fault=False):
    with attempt.owner._lock:
        with attempt._state_lock:
            if ticket.presentation_fault_stage is None:
                ticket.presentation_fault_stage = name
            ticket.presentation_state = "FAULTED"
            if delivery_fault:
                emission = ticket.stages["emission"]
                if not emission.input_full_carriers:
                    # A claim interrupted before input binding still retains
                    # its canonical input; this grants no emission authority.
                    emission.input_full_carriers = (ticket.prepared_presentation,)
                ticket.source_delivery_state = "FAULTED"


def _refuse_entry_presentation(reason, *, _carrier=_entry_carrier,
                              _settle=_entry_settle, _emit=_entry_emit):
    # Reason only: no source, ticket, or shared refusal carrier enters this path.
    # Native allocation failure is excluded from the fresh-refusal guarantee;
    # preparation failures escape per-call, never becoming shared evidence.
    try:
        refusal = _settle(_carrier(error=ProtocolError(
            "request entry presentation is already building" if reason == "BUILDING"
            else "request entry presentation is unavailable", 409)))
        return _emit(refusal)
    except BaseException as error:
        # Even a caller currently handling the source must not acquire it as
        # this fresh refusal's implicit context or explicit cause.
        BaseException.__context__.__set__(error, None)
        BaseException.__cause__.__set__(error, None)
        raise


def _emit_entry_presentation(attempt, ticket, *, _emit=_entry_emit):
    """NARROWFAILEDENTRANT: one source claim, then fresh fail-closed refusals."""
    stage = ticket.stages["emission"]
    selected = False
    prepared = None
    try:
        with attempt.owner._lock:
            with attempt._state_lock:
                if (ticket.presentation_state == "READY"
                        and ticket.source_delivery_state == "UNCLAIMED"):
                    selected = True
                    # Consume before fallible bookkeeping; never reset a claim.
                    ticket.source_delivery_state = "CLAIMED"
                    prepared = ticket.prepared_presentation
                    stage.input_full_carriers = (prepared,)
                    stage.state = "BUILDING"
                else:
                    reason = "BUILDING" if ticket.presentation_state == "BUILDING" else "UNAVAILABLE"
        if selected:
            # Exactly one canonical source emission; no cached-source redelivery.
            _emit(prepared)
            # A normal return is not delivery of the canonical failure.
            stage.state = "FAULTED"
            _fault_entry_presentation(attempt, ticket, "emission", delivery_fault=True)
    except BaseException as error:
        if not selected:
            raise
        if prepared is not None and error is prepared.error:
            try:
                with attempt.owner._lock:
                    with attempt._state_lock:
                        stage.full = prepared
                        stage.state = "READY"
                        # Observation of the expected raise, not caller receipt.
                        ticket.source_delivery_state = "EMITTED"
            except BaseException as fault:
                if stage.raw is None:
                    stage.raw = fault
                stage.state = "FAULTED"
                _fault_entry_presentation(attempt, ticket, "emission", delivery_fault=True)
                raise
            raise
        if stage.raw is None:
            stage.raw = error
        stage.state = "FAULTED"
        _fault_entry_presentation(attempt, ticket, "emission", delivery_fault=True)
        raise
    # Refusal construction/emission stays outside the source-delivery guard.
    return _refuse_entry_presentation("UNAVAILABLE" if selected else reason)


def _present_entry_failure(attempt, ticket, *, _restore=_entry_restore,
                           _settle=_entry_settle, _snapshot=_entry_snapshot,
                            _carrier=_entry_carrier,
                           _provenance=_entry_provenance, _tag=_entry_tag):
    # Claim once and copy all inputs. Refusers neither compose from live state
    # nor append errors/history to an admitted ticket.
    with attempt.owner._lock:
        with attempt._state_lock:
            state = ticket.presentation_state
            if state == "UNSTARTED":
                entry_view, raw_entry = ticket.entry_view, ticket.entry
                copied = tuple((name, slot.raw, slot.input_full_carriers, slot.full)
                               for name, slot in ticket.stages.items())
                available = ticket.full_failure
                coordinator = (attempt._success_release_ticket, attempt._success_release_record,
                               attempt._success_release_failure)
                ticket.presentation_state = "BUILDING"
    if state != "UNSTARTED":
        return _emit_entry_presentation(attempt, ticket)
    composition = ticket.stages["failure_composition"]
    composition.input_full_carriers = tuple(full for _, _, _, full in copied if full is not None)
    if available is not None:
        composition.input_full_carriers = (*composition.input_full_carriers, available)
    composition.state = "BUILDING"
    try:
        entry = _restore(entry_view) if entry_view is not None else _carrier(error=raw_entry)
        inputs = tuple(full for _, _, _, full in copied if full is not None)
        failure = next((full for full in inputs if full.error is not None), available)
        if failure is None:
            raw = next((raw for _, raw, _, _ in copied if raw is not None), None)
            if raw is None:
                raise RuntimeError("request entry failure has no captured input")
            failure = _carrier(error=raw)  # New raw boundary only; never N.error reconstruction.
        composition.input_full_carriers = (entry, failure, *inputs)
        full = _settle(entry if entry.error is not None else failure, secondary=(failure, *inputs))
        composition.full = full
        composition.state = "READY"
    except BaseException as error:
        if composition.raw is None:
            composition.raw = error
        ticket.raw_composition_failure = error
        composition.state = "FAULTED"
        _fault_entry_presentation(attempt, ticket, "failure_composition")
        return _emit_entry_presentation(attempt, ticket)
    preparation = ticket.stages["presentation_preparation"]
    preparation.input_full_carriers = (full,)
    preparation.state = "BUILDING"
    try:
        # Preserve the resolver's final native-provenance preparation as well
        # as settlement's tags, without resolving/recapturing an internal raise.
        if full.error is not None:
            _tag(_provenance(full.error, full._ledger))
        # Settlement already stored authentic Core provenance. Restore only a
        # detached carrier; do not redo resolver settlement/tagging on refusal.
        prepared = _restore(_snapshot(full))
        preparation.full = prepared
        preparation.state = "READY"
    except BaseException as error:
        if preparation.raw is None:
            preparation.raw = error
        preparation.state = "FAULTED"
        _fault_entry_presentation(attempt, ticket, "presentation_preparation")
        return _emit_entry_presentation(attempt, ticket)
    with attempt.owner._lock:
        with attempt._state_lock:
            if ticket.presentation_state == "BUILDING":
                ticket.prepared_presentation = prepared
                ticket.full_failure = full
                ticket.presentation_state = "READY"
                if (coordinator[0] is ticket and attempt._success_release_ticket is ticket
                        and attempt._success_release_failure is None):
                    attempt._success_release_failure = full
    # Builder has no delivery priority over an observer after READY publication.
    return _emit_entry_presentation(attempt, ticket)


def _present_release_refusal(attempt, entry):
    with attempt.owner._lock:
        with attempt._state_lock:
            ticket = attempt._success_release_ticket
            if ticket is None:
                failure = attempt._success_release_failure
                running = attempt._success_release_state == "RUNNING"
    if ticket is not None:
        # Original failure remains ticket-rooted even while its first presenter
        # is still capturing/composing. No fresh invocation or constructor.
        return _present_entry_failure(attempt, ticket)
    if failure is None:
        failure = _entry_carrier(error=ProtocolError(
            "request success release is running" if running else "request entry failure retained", 409))
    primary = _entry_settle(_entry_carrier(error=entry))
    return _entry_resolve(_entry_settle(primary if primary.error is not None else failure,
                                      secondary=(failure,)))


def _construct_entry(ticket, attempt, closing):
    stage = ticket.stages["constructor"]
    stage.state = "BUILDING"
    try:
        ticket.constructor(ticket.record, attempt, closing, ticket.entry, _entry_ticket=ticket)
    except BaseException as error:
        if stage.raw is None:
            stage.raw = error
        ticket.raw_constructor_failure = error
        stage.state = "FAULTED"
        raise
    stage.state = "RETURNED"


def _register_entry(ticket, attempt):
    stage = ticket.stages["registration"]
    stage.state = "BUILDING"
    try:
        return ticket.registration(attempt, ticket.record, ticket)
    except BaseException as error:
        if stage.raw is None:
            stage.raw = error
        ticket.raw_registration_failure = error
        stage.state = "FAULTED"
        raise
    finally:
        if stage.state == "BUILDING":
            stage.state = "RETURNED"


def _discard_entry_record(ticket):
    stage = ticket.stages["shell_discharge"]
    stage.state = "BUILDING"
    try:
        ticket.discharge(ticket.record)
    except BaseException as error:
        if stage.raw is None:
            stage.raw = error
        ticket.raw_discard_failure = error
        stage.state = "FAULTED"
        raise
    stage.state = "RETURNED"


def _capture_entry_action(attempt, ticket, name, capture_name, function, *, _capture=_entry_capture):
    stage, boundary = ticket.stages[name], ticket.stages[capture_name]
    if stage.state != "UNSTARTED" or boundary.state != "UNSTARTED":
        raise RuntimeError("request entry action cannot be replayed")
    boundary.input_full_carriers = tuple(
        item.full for item in ticket.stages.values() if item.full is not None)
    stage.input_full_carriers = boundary.input_full_carriers
    boundary.state = "BUILDING"
    captured = None
    try:
        captured = _capture(function)
        boundary.full = stage.full = captured
        boundary.state = "READY"
    except BaseException as error:
        if boundary.raw is None:
            boundary.raw = error
        ticket.raw_capture_failure = error
        boundary.state = "FAULTED"
        if captured is not None:
            boundary.input_full_carriers = (*boundary.input_full_carriers, captured)
        _fail_entry_ticket(attempt, ticket, captured, presentation_fault=capture_name)
        return None  # Retain any output, but never claim this boundary completed.
    return captured


def _discard_unregistered(record, ticket):
    """Dispose an inert rejected shell without using its prunable callbacks."""
    attempt = record.attempt
    if record.registered or record.acquired or record.owns:
        raise RuntimeError("registered invocation is not an inert shell")
    # The caller supplies the one outer capture for discharge AND local clearing.
    _discard_entry_record(ticket)


def _arm_entry_ticket(attempt, ticket, closing, thread):
    with attempt._state_lock:
        state = attempt._success_release_state
        if state in {"RUNNING", "FAILED"}:
            return state, None
        if attempt._terminal_locked():
            return "TERMINAL", None
        parent = attempt._invocation_record
        if parent is not None and parent.accountingBlocked:
            return "ACCOUNTING_BLOCKED", parent
        if (parent is not None and attempt._invocation_owner is parent.token
                and attempt._invocation_thread == thread and not parent.classified):
            parent.deferred = True
            if parent.first_trigger is None:
                parent.first_trigger = parent.token if closing else parent.rejection.error
            if not closing:
                if not parent.rejected:
                    parent.trigger_serial += 1
                    parent.rejection_trigger = parent.trigger_serial
                parent.rejected = True
            return "RECURSIVE", parent
        attempt._entry_tickets[id(ticket)] = ticket
        return "ARMED", None


def _construct_registered_entry(attempt, closing, ticket, thread):
    record, entry = ticket.record, ticket.entry
    status, parent = _arm_entry_ticket(attempt, ticket, closing, thread)
    if status != "ARMED":
        ticket.record = ticket.entry = ticket.constructor = ticket.registration = ticket.discharge = None
        ticket.custody_record = ticket.entry_view = None
        record = ticket = None  # Inert references drop outside the mutex.
        if status in {"RUNNING", "FAILED"}:
            return _present_release_refusal(attempt, entry)
        if status == "ACCOUNTING_BLOCKED":
            return _entry_resolve(_entry_restore(parent.accounting_blocked_view))
        if status == "RECURSIVE":
            if closing:
                attempt.cancel()
                return None
            raise parent.rejection.error
        return None
    parent = None
    constructed = _capture_entry_action(attempt, ticket, "constructor", "constructor_capture",
                                        lambda: _construct_entry(ticket, attempt, closing))
    if constructed is None:
        return _present_entry_failure(attempt, ticket)
    if constructed.error is not None:
        _fail_entry_ticket(attempt, ticket, constructed)
        return _present_entry_failure(attempt, ticket)
    registered = _capture_entry_action(attempt, ticket, "registration", "registration_capture",
                                       lambda: _register_entry(ticket, attempt))
    if registered is None:
        return _present_entry_failure(attempt, ticket)
    if registered.error is not None:
        _fail_entry_ticket(attempt, ticket, registered)
        return _present_entry_failure(attempt, ticket)
    if record.registered:
        # Membership has handed off atomically to the existing accounting roots.
        ticket.record = ticket.entry = ticket.constructor = ticket.registration = ticket.discharge = None
        ticket.custody_record = ticket.entry_view = None
        ticket = constructed = registered = entry = None
        return record
    # One guard covers discharge, callback/local drops, and the state-lock exit.
    # These slots are prebound: an interrupted final drop must not need the shell
    # (or reconstruct the already released entry snapshot) to record its fault.
    clearing = ticket.stages["shell_clearing"]
    completion = ticket.stages["rejected_completion"]
    cleared = clear_rejected = prior = None
    completed = False
    try:
        completion.state = "BUILDING"
        def clear_rejected():
            nonlocal record, constructed, registered, entry
            try:
                _discard_unregistered(record, ticket)
                clearing.state = "BUILDING"
                # _capture_entry_action retained the established input carriers
                # before any destructive clearing; keep that fixed snapshot.
                ticket.record = ticket.entry = ticket.constructor = ticket.registration = ticket.discharge = None
                record = constructed = registered = entry = None
                for prior in ticket.stages.values():
                    if prior not in (clearing, ticket.stages["discharge_capture"], completion):
                        prior.full = None
                        prior.input_full_carriers = ()
                prior = None
                clearing.state = "RETURNED"
            except BaseException as error:
                if clearing.raw is None and ticket.stages["shell_discharge"].raw is None:
                    clearing.raw = error
                clearing.state = "FAULTED"
                raise
        cleared = _capture_entry_action(attempt, ticket, "shell_clearing", "discharge_capture", clear_rejected)
        clear_rejected = None
        if cleared is not None and cleared.error is not None:
            if ticket.stages["shell_discharge"].raw is not None:
                ticket.stages["shell_discharge"].full = cleared
            _fail_entry_ticket(attempt, ticket, cleared)
        elif cleared is not None:
            # All callback-owning drops happen outside locks, still ARMED.
            completion.input_full_carriers = (*clearing.input_full_carriers, cleared)
            constructed = registered = entry = record = cleared = None
            for prior in ticket.stages.values():
                if prior is not completion:
                    prior.full = None
                    prior.input_full_carriers = ()
            prior = None
            completion.input_full_carriers = ()
            ticket.custody_record = None
            ticket.entry_view = None
            ticket.entry_view_discarded = True
            with attempt._state_lock:
                if attempt._entry_tickets.get(id(ticket)) is not ticket or ticket.state != "ARMED":
                    raise RuntimeError("request rejected entry custody changed")
                ticket.state = "INERT"
                del attempt._entry_tickets[id(ticket)]
            # The local ticket survives removal AND mutex exit. A catchable
            # interruption up to completion can re-root its exact released state.
            completion.state = "RETURNED"
            completed = True
    except BaseException as error:
        if completion.raw is None:
            completion.raw = error
        completed = False
        completion.state = "FAULTED"
        completion.input_full_carriers = (*completion.input_full_carriers,
            *(item for item in (constructed, registered, cleared) if item is not None),
            *(slot.full for slot in ticket.stages.values() if slot.full is not None),
            *(full for slot in ticket.stages.values() if slot is not completion
              for full in slot.input_full_carriers))
        # Read actual custody, not a flag that an interruption could precede.
        ticket.entry_view_discarded = ticket.entry_view is None
        fault = "rejected_completion" if ticket.entry_view_discarded else None
        _fail_entry_ticket(attempt, ticket, presentation_fault=fault)
        try:
            def capture_completion_failure():
                raise error
            completion.full = _entry_capture(capture_completion_failure)
        except BaseException as capture_error:
            completion.capture_raw = capture_error
            _fail_entry_ticket(attempt, ticket, presentation_fault="rejected_completion")
        else:
            _fail_entry_ticket(attempt, ticket, completion.full, presentation_fault=fault)
    if completed:
        ticket = None
        return None
    # Expected failure delivery is not rejected-shell cleanup and cannot be
    # caught/reclassified by the completion guard.
    return _present_entry_failure(attempt, ticket)


def _await_attempt_drain(cell):
    """Successor gate; no cleanup, replacement, or accounting retry."""
    while True:
        with cell.state_lock:
            quarantined = cell.authority.quarantined
            blocked = cell.accountingBlocked or cell.authority.accountingBlocked
            ready = cell.ready
            view = (cell.authority.blocked_view if quarantined else cell.authority.accounting_view
                    if blocked else cell.drain_view if ready else None)
        if view is not None:
            return cell.restore(view)
        if cell.thread == threading.get_ident():
            return cell.restore(cell.pending_view)
        waited = cell.capture(_wait_attempt_classification, cell)
        if waited.error is not None:
            return waited


class _Attempt:
    """One serialized iterator, cancellation handle, and exclusive request seat."""

    def __init__(self, owner, body):
        self.owner = owner
        owner._attempt_generation = getattr(owner, "_attempt_generation", 0) + 1
        self._generation = owner._attempt_generation
        self.body = body
        self.streaming = body.get("stream", False)
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.cancellation = prepared_cancellation.get() or PreparedCancellation()
        self.buffer = None
        self.response_id = None
        self.closed = False
        self._state_lock = threading.Lock()
        self._drain_condition = threading.Condition(self._state_lock)
        self._completion = threading.Event()
        self._retired = False
        self._outstanding_calls = 0
        self._unsettled_accounting = 0
        self._invocation_owner = self._invocation_thread = None
        self._invocation_record = None
        self._retirement_generation = None
        self._retirement_history = []
        self._quarantine = None
        self._accounting_record = None
        self._failed_accounting_record = None
        self._observation_authority = _ObservationAuthority()
        self._accounting_blocked_record = None
        self._success_release_state = "IDLE"
        self._success_release_thread = None
        self._success_release_record = None
        self._success_release_failure = None
        self._success_release_ticket = None
        self._entry_tickets = {}
        self.running_thread = None
        self.transport_audit = None
        self._fss_control_boundary = self._fss_control_origin = None
        self._fss_control_failed = False
        from .prompt_input import _input_binding
        self._input_binding = _input_binding.get()
        from .telemetry import _private_input
        from .prompt_input import is_token_input
        self._private_input = _private_input.get() or is_token_input(body.get("input"))
        self._prepared_prompt = None
        self._construction_failure = None
        self._admission_committed = False

    def _claim_prepared(self):
        from .responses import _claim_prepared_for_execution
        prepared = _prepared_prompt_request.get()
        if prepared is not None:
            # Caller has already published this inert attempt in the exclusive
            # seat. A foreign claim failure never grants cleanup of that owner.
            self._prepared_prompt = _claim_prepared_for_execution(prepared, claimant=self)

    def record_control_boundary(self, role, action, status):
        """Best-effort one-slot diagnostic, relative to first control boundary."""
        try:
            if (self.owner.runtime_id != "compiled_fss_v1" or self.closed
                    or self.owner._active is not self or self._fss_control_failed):
                return
            from .benchmark_failure import sanitize_fss_control_boundary
            if sanitize_fss_control_boundary((role, action, status, 0.0)) is None:
                self._fss_control_boundary = None
                return
            now = time.monotonic()
            if type(now) not in (int, float) or not math.isfinite(now):
                self._fss_control_boundary = None
                return
            origin = now if self._fss_control_origin is None else self._fss_control_origin
            marker = (role, action, status, now - origin)
            if sanitize_fss_control_boundary(marker) is not None:
                self._fss_control_origin = origin
                self._fss_control_boundary = marker
            else:
                self._fss_control_boundary = None
        except BaseException:
            self._fss_control_boundary = None
            pass  # Neither diagnostic clocks nor callbacks are execution authority.

    def fail_control_boundary(self):
        """Freeze/pass immutable data BEFORE native/HTTP cleanup, never owners."""
        try:
            if (self.owner.runtime_id != "compiled_fss_v1" or self.closed
                    or self.owner._active is not self or self._fss_control_failed):
                return
            marker = self._fss_control_boundary
            if marker is not None:
                # Time remains that of the last boundary, not cleanup/failure age.
                role, action, status, elapsed = marker
                # A failure BETWEEN calls cannot relabel a validated call as a
                # failure inside that operation (e.g. the final deadline check).
                if status == "entered":
                    marker = (role, action, "failed", elapsed)
                self._fss_control_boundary = marker
            self._fss_control_failed = True
            observer = getattr(self.owner, "_fss_failure_observer", None)
            if observer is not None:
                observer(marker)
        except BaseException:
            pass  # Preserve original source/transport exception, even on unwind.

    def __call__(self):
        return self.cancelled.is_set() or self.cancellation.event.is_set()

    def cancel(self):
        self.cancelled.set()

    def check_cancelled(self):
        if self():
            raise ProtocolError("GKM request cancelled", 499)

    def record_audit(self, counters):
        """One final transport snapshot, not cumulative counters from prior requests."""
        if (self.closed or self.transport_audit is not None or type(counters) is not dict
                or len(counters) > len(self.owner.counter_fields)
                or any(name not in self.owner.counter_fields or type(value) is not int
                       or not 0 <= value < 1 << 63 for name, value in counters.items())):
            raise ValueError("GKM transport audit must be one bounded nonnegative counter snapshot")
        if (_BATCH_TRANSPORT_FIELDS <= self.owner.counter_fields
                and "online_steps" in counters and "native_scalar_claims" in counters
                and counters["online_steps"] != counters["native_scalar_claims"]):
            raise ValueError("GKM transport audit scalar-step counters differ")
        self.transport_audit = dict(counters)

    def __iter__(self):
        return self

    def _register_invocation(self, record, ticket):
        # Include waiters and post-unlock finalizers, not only published owners.
        with self._state_lock:
            if (self._entry_tickets.get(id(ticket)) is not ticket or ticket.state != "ARMED"
                    or ticket.record is not record or record.registered):
                raise RuntimeError("request entry registration identity changed")
            if self._success_release_state in {"RUNNING", "FAILED"}:
                raise ProtocolError("request entry registration is sealed", 409)
            if isinstance(self.owner, DelegatedClient) and self._terminal_locked():
                return False
            self._outstanding_calls += 1
            self._unsettled_accounting += 1
            record.registered = True
            del self._entry_tickets[id(ticket)]  # ticket remains caller-rooted through unlock.
            return True

    def _terminal_locked(self):
        return (self._retired and self._outstanding_calls == 0 and self._unsettled_accounting == 0
                and not self._observation_authority.accountingBlocked
                and not self._observation_authority.quarantined)

    def _classified_terminal(self):
        with self._state_lock:
            return self._terminal_locked()

    def _success_discharge_eligible_locked(self, record):
        return (record is not None and not record.payload_discharged and record.attempt is self
                and record.classified and record.cell.ready and not record.accountingBlocked
                and record.accounting_failure is None and record.post_accounting_failure is None
                and not record.history_retained and record.cell.published_view is not None
                and record.cell.drain_view is not None and record.cell.published_view.error is None
                and record.cell.drain_view.error is None and record.quarantine.release_exception is None
                and record.quarantine.disposition != "RELEASE_UNCONFIRMED")

    def _has_retained_request_history_locked(self):
        return bool(self._retirement_history or self._failed_accounting_record is not None
                    or (self._retirement_generation is not None
                        and not self._retirement_generation.payload_discharged
                        and self._retirement_generation is not self._accounting_record))

    def _closing_history_release_locked(self):
        return (self._has_retained_request_history_locked()
                and (self._accounting_record is None
                     or self._success_discharge_eligible_locked(self._accounting_record)))

    def _readmission_released_locked(self):
        return (self._terminal_locked() and not self._entry_tickets
                and self._success_release_state == "DONE" and self._success_release_failure is None
                and self._success_release_record is None and not self._has_retained_request_history_locked()
                and self._accounting_record is None)

    def _closing_released_locked(self):
        return (self._terminal_locked() and not self._entry_tickets and self._success_release_failure is None
                and (self._success_release_state == "DONE"
                     or (self._success_release_state == "IDLE" and self._closing_history_release_locked())))

    def _release_terminal_success(self, *, closing=False):
        """One bounded teardown, rooted until completion; no destructive retry."""
        owner = self.owner
        with owner._lock:
            with self._state_lock:
                failed_ticket = (self._success_release_ticket
                                 if self._success_release_state == "FAILED" else None)
        if failed_ticket is not None:
            return _present_entry_failure(self, failed_ticket)
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned, _resolve_owned
        capture, settle, resolve = _capture_worker, _settle_owned, _resolve_owned
        discharge = _AttemptInvocation._discharge_payload
        entry = settle(_WorkerOutcome(error=sys.exception()))
        thread = threading.get_ident()
        selected = failure = failed_ticket = None
        def claim():
            nonlocal selected, failure, failed_ticket
            with owner._lock:
                with self._state_lock:
                    state = self._success_release_state
                    if state == "FAILED":
                        failure = self._success_release_failure
                        failed_ticket = self._success_release_ticket
                    elif state == "RUNNING":
                        raise ProtocolError("request success release is running", 409)
                    elif state == "DONE" and getattr(owner, "_drain_attempt", None) is not self:
                        return False
                    elif getattr(owner, "_drain_attempt", None) is not self or owner._active is not None:
                        raise ProtocolError("request success release identity changed", 409)
                    elif not self._terminal_locked():
                        raise ProtocolError("GKM request execution has not drained", 409)
                    elif self._entry_tickets:
                        raise ProtocolError("request entry construction or settlement is armed", 409)
                    elif closing and self._closing_history_release_locked():
                        return False  # IDLE history custody remains exactly where it was.
                    elif not closing and self._has_retained_request_history_locked():
                        raise ProtocolError("retained request history prevents readmission", 409)
                    elif state == "DONE":
                        return False
                    else:
                        selected = self._accounting_record
                        if selected is not None and not self._success_discharge_eligible_locked(selected):
                            raise ProtocolError("request success payload is not releasable", 409)
                        other = self._retirement_generation
                        if (other is not None and other is not selected and not other.payload_discharged
                                and not closing):
                            raise ProtocolError("retained request history prevents readmission", 409)
                        self._success_release_record = selected
                        self._success_release_thread = thread
                        self._success_release_state = "RUNNING"
                        if self._accounting_record is selected:
                            self._accounting_record = None
                        if selected is not None and self._retirement_generation is selected:
                            self._retirement_generation = None
            return True
        claimed = capture(claim)
        claim = None
        if claimed.error is not None:
            seed = entry if entry.error is not None else claimed
            return resolve(settle(seed, secondary=(claimed,)))
        if not claimed.value:
            return
        if failed_ticket is not None:
            return _present_entry_failure(self, failed_ticket)
        if failure is not None:
            seed = entry if entry.error is not None else failure
            return resolve(settle(seed, secondary=(failure,)))
        released = capture(discharge, selected) if selected is not None else _WorkerOutcome()
        if released.error is not None:
            with owner._lock:
                with self._state_lock:
                    self._success_release_failure = released
                    self._success_release_state = "FAILED"
            seed = entry if entry.error is not None else released
            return resolve(settle(seed, secondary=(released,)))
        def confirm():
            with owner._lock:
                with self._state_lock:
                    if (getattr(owner, "_drain_attempt", None) is not self or owner._active is not None
                            or self._success_release_state != "RUNNING" or self._success_release_thread != thread
                            or self._success_release_record is not selected or not self._terminal_locked()
                            or self._entry_tickets or self._success_release_failure is not None):
                        raise ProtocolError("request success release confirmation changed", 409)
                    self._success_release_record = None  # selected retains the displaced record.
                    self._success_release_thread = None
                    self._success_release_state = "DONE"
                    return not closing and owner._closing
        confirmed = capture(confirm)
        if confirmed.error is not None:
            with owner._lock:
                with self._state_lock:
                    if self._success_release_failure is None:
                        self._success_release_failure = confirmed
                    self._success_release_state = "FAILED"
            seed = entry if entry.error is not None else confirmed
            return resolve(settle(seed, secondary=(confirmed,)))
        reject_readmission = confirmed.value
        selected = released = confirmed = confirm = None  # Outside locks, before any next constructor.
        if reject_readmission:
            rejected = _WorkerOutcome(error=ProtocolError("client closed during request success release", 409))
            seed = entry if entry.error is not None else rejected
            return resolve(settle(seed, secondary=(rejected,)))

    def _finish_invocation(self, token, parent_token, parent_thread, parent_running, *, record=None):
        with self._state_lock:
            if record is None or record.finished or not record.registered:
                raise RuntimeError("attempt invocation accounting changed")
            remaining = self._outstanding_calls - 1
            if remaining < 0:
                raise RuntimeError("attempt invocation accounting changed")
            self._outstanding_calls = remaining
            record.finished = True  # Decrement committed, NOT classified/drained.
            record.cell.finished = True

    def __next__(self):
        return self._invoke(closing=False)

    def _advance_locked(self, extent, record):
        if self.closed:
            extent.normal_stop = True
            raise StopIteration
        try:
            self.check_cancelled()
            if self.buffer is None:
                self.buffer = iter(self.owner._produce(self))
            self.check_cancelled()
            event = next(self.buffer)
            if event.type in {"response.completed", "response.incomplete"}:
                record.terminal_candidate = True
                record.deferred = True  # Terminal delivery: outer driver retires.
            return event
        except BaseException as error:
            record.deferred = True
            if not isinstance(error, StopIteration) and record.source_trigger is None:
                record.trigger_serial += 1
                record.source_trigger = record.trigger_serial
            if record.first_trigger is None:
                record.first_trigger = error
            record.diagnostic_inputs = (self._fss_control_boundary, self._fss_control_failed,
                                        self.closed, self.owner._active is self)
            record.diagnostic_pending = True
            raise

    def _deferred_failure_diagnostic(self, record):
        marker, failed, closed, active = record.diagnostic_inputs
        if self.owner.runtime_id != "compiled_fss_v1" or failed or closed or not active:
            return
        if marker is not None and marker[2] == "entered":
            marker = (marker[0], marker[1], "failed", marker[3])
        self._fss_control_boundary = marker
        self._fss_control_failed = True
        if record.failure_callback is not None:
            record.failure_callback(marker)
    def _release_execution(self, record):
        """Acknowledge one acquisition, never infer recursive lock depth."""
        with self._state_lock:
            if (not record.owns or not record.acquired or self._invocation_record is not record
                    or self._invocation_owner is not record.token or self._invocation_thread != record.thread
                    or record.thread != threading.get_ident()):
                raise ProtocolError("execution release custody changed", 409)
        guard = record.quarantine
        guard.retained = record
        guard.retirement_generation = self._retirement_generation
        if guard.prepared_owner is None:
            guard.prepared_owner = self._prepared_prompt
            if guard.prepared_owner is None and guard.retirement_generation is not None:
                guard.prepared_owner = guard.retirement_generation.prepared
        guard.available_carrier = record.cleanup if record.cleanup.error is not None else record.source
        guard.publication = record.published_view
        guard.disposition = "READY"
        guard.execution_confirmed = False
        prepared = guard.prepared_owner
        if prepared is not None:
            with prepared._lock:
                if (guard.record is not record or guard.attempt is not self or guard.token is not record.token
                        or self._invocation_record is not record or self._invocation_owner is not record.token
                        or self._invocation_thread != record.thread or record.thread != threading.get_ident()
                        or not record.acquired):
                    raise ProtocolError("prepared release issuer changed", 409)
                if self._prepared_prompt is not None and self._prepared_prompt is not prepared:
                    raise ProtocolError("release prepared owner changed", 409)
                previous = prepared._close_quarantine
                if (previous is not None and previous is not guard
                        and previous.disposition in {"READY", "RELEASE_UNCONFIRMED"}):
                    raise ProtocolError("foreign unresolved prepared release guard", 409)
                guard.displaced_owner_guard = previous
                guard.prepared_generation = prepared._close_event
                if guard.prepared_generation is not None:
                    guard.displaced_generation_guard = guard.prepared_generation._quarantine
                    guard.prepared_generation._quarantine = guard
                prepared._close_quarantine = guard
                guard.owner_guard_installed = True
        if record.extent.active:
            _delegated_stack.frame = record.extent.parent
            record.extent.active = False
        try:
            record.release()
        except BaseException as error:
            # Fail-stop stores only: preserve the exception and its existing
            # provenance. No capture, settlement, callback, or accounting here.
            guard.release_exception = error
            self._quarantine = guard
            guard.disposition = "RELEASE_UNCONFIRMED"
            guard.observation_authority.quarantined = True
            raise
        record.acquired = False
        guard.execution_confirmed = True
        if prepared is not None:
            with prepared._lock:
                if (prepared._close_quarantine is not guard or guard.disposition != "READY"
                        or guard.record is not record or guard.token is not record.token
                        or not guard.execution_confirmed):
                    raise ProtocolError("prepared release confirmation changed", 409)
                prepared._close_quarantine = None
                guard.disposition = "DETACHED"
                guard.owner_guard_installed = False
        if guard.disposition == "READY":
            guard.disposition = "DETACHED"
        guard.displaced_owner_guard = guard.displaced_generation_guard = None

    def _claim_retirement_locked(self, record):
        record.claim_attempted = True
        with self._state_lock:
            if (self._invocation_owner is not record.token or self._invocation_record is not record
                    or self._invocation_thread != record.thread):
                raise ProtocolError("request retirement invocation changed", 409)
        record.prepared = self._prepared_prompt
        record.quarantine.prepared_owner = record.prepared
        record.roots = (self.body, self.buffer, self.transport_audit, self._construction_failure,
                        self._prepared_prompt, self._fss_control_boundary, self._fss_control_origin)
        record.displaced = self._retirement_generation
        self._retirement_generation = record
        record.retirement_started = True
        if record.prepared is not None:
            candidate = record.prepared_candidate
            mode, generation = candidate._claim(record.prepared, candidate)
            if mode == "BLOCKED":
                record.prepared_mode, record.prepared_guard = mode, generation
                return
            record.prepared_mode, record.prepared_generation = mode, generation
            record.quarantine.prepared_generation = generation

    @staticmethod
    def _full_stage(record, function, *args):
        captured = record.capture(function, *args)
        if captured.error is not None:
            return captured
        if type(captured.value) is not record.carrier:
            raise TypeError("request retirement stage requires private full carrier")
        return captured.value

    def _coordinate_retirement(self, record):
        """All retirement causes reach this body outside execution ownership."""
        candidate = record.prepared_candidate
        outcome = record.cleanup
        try:
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                return quarantine.restore(quarantine.blocked_view)
            if record.prepared_mode == "BLOCKED":
                return record.prepared_guard.restore(record.prepared_guard.blocked_view)
            if not record.retirement_started:
                if record.claim_attempted:
                    return outcome
                record.acquired = record.acquire()
                if not record.acquired:
                    raise RuntimeError("attempt mutex acquisition did not succeed")
                setup = record.capture(record.claim_retirement, record)
                record.cleanup = setup
                record.release_execution(record)
                record.activate()
                outcome = setup
            if (record.prepared_mode is None and candidate._owner is record.prepared
                    and record.prepared is not None and candidate._disposition == "UNSTARTED"):
                record.prepared_mode, record.prepared_generation = "OWNED", candidate
            if record.prepared_mode == "BLOCKED":
                return record.prepared_guard.restore(record.prepared_guard.blocked_view)
            while record.prepared_mode == "DEFERRED":
                mode, value = candidate._claim(record.prepared, candidate)
                if mode == "BLOCKED":
                    record.prepared_guard = value
                    return value.restore(value.blocked_view)
                record.prepared_mode = mode
                if mode == "DEFERRED":
                    waited = record.capture(candidate._wait, 0.01)
                    if waited.error is not None:
                        return waited
                else:
                    record.prepared_generation = value
            if outcome.error is None and record.prepared_mode == "OBSERVE":
                outcome = record.full_stage(record, record.observe_prepared, record.prepared_generation)
                record.prepared_joined_view = record.snapshot(outcome)
                record._select_value_affinity()
                if outcome.error is not None:
                    return outcome  # No fresh retirement after a joined failure.
            if outcome.error is None:
                outcome = record.full_stage(record, record.drain)
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                return quarantine.restore(quarantine.blocked_view)
            if outcome.error is None:
                frames, seen = [], set()
                for error in (self._construction_failure,):
                    if error is not None and id(error) not in seen:
                        seen.add(id(error))
                        frames.append(record.capture(clear_failure_frames, error))
                outcome = record.settle(outcome, secondary=frames)
            if record.prepared_mode == "OWNED":
                generation = record.prepared_generation
                if outcome.error is not None:
                    aborted = record.full_stage(record, generation._abort,
                                               record.prepared, generation, outcome)
                    record.prepared_transferred = generation._disposition != "UNSTARTED"
                    outcome = record.settle(outcome, secondary=(aborted,))
                else:
                    outcome = record.full_stage(record, generation._run, record.prepared, generation)
                    record.prepared_transferred = generation._disposition != "UNSTARTED"
                    if outcome.error is not None and not record.prepared_transferred:
                        aborted = record.full_stage(record, generation._abort,
                                                   record.prepared, generation, outcome)
                        record.prepared_transferred = generation._disposition != "UNSTARTED"
                        outcome = record.settle(outcome, secondary=(aborted,))
            if outcome.error is not None:
                return outcome
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                return quarantine.restore(quarantine.blocked_view)
            if record.prepared is not None:
                with record.prepared._lock:
                    retired = record.prepared._closed is True and record.prepared._close_thread is None
                if not retired:
                    return record.restore(record.pending_view)
            unregister = record.capture(record.unregister, self)
            outcome = record.settle(outcome, secondary=(unregister,))
            if outcome.error is not None:
                return outcome
            record.acquired = record.acquire()
            if not record.acquired:
                raise RuntimeError("attempt mutex acquisition did not succeed")
            with self._state_lock:
                if self._invocation_owner is not record.token or self._invocation_record is not record:
                    raise ProtocolError("request retirement invocation changed", 409)
            if self._prepared_prompt is not record.prepared:
                raise ProtocolError("request retirement prepared owner changed", 409)
            self._prepared_prompt = None
            self._construction_failure = None
            self._fss_control_boundary = self._fss_control_origin = None
            self.body = self.buffer = self.transport_audit = None
            record.release_execution(record)
            record.activate()
            record.roots = None  # Deliberate last decrefs occur outside the mutex.
            record.acquired = record.acquire()
            if not record.acquired:
                raise RuntimeError("attempt mutex acquisition did not succeed")
            with self._state_lock:
                if self._invocation_owner is not record.token or self._invocation_record is not record:
                    raise ProtocolError("request retirement invocation changed", 409)
            with self.owner._lock:
                if self.owner._active is self:
                    self.owner._active = None
            with self._state_lock:
                self.closed = self._retired = True
            record.release_execution(record)
            record.activate()
            return outcome
        except BaseException as error:
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                raise
            failure = record.carrier(error=error)
            if record.acquired:
                record.cleanup = failure
                record.release_execution(record)
                record.activate()
            outcome = record.settle(outcome, secondary=(failure,))
            if (record.prepared_mode == "OWNED" and not record.prepared_transferred
                    and record.prepared_generation._disposition == "UNSTARTED"):
                record.prepared_transferred = True
                aborted = record.full_stage(record, record.prepared_generation._abort,
                    record.prepared, record.prepared_generation, outcome)
                outcome = record.settle(outcome, secondary=(aborted,))
            return outcome
        finally:
            if self._quarantine is None:
                record.retirement_done = True

    @staticmethod
    def _invocation_outcome(record):
        record._select_value_affinity()
        if record.joined_view is not None:
            return record.restore(record.joined_view)
        source = record.source
        rejection = record.rejection if record.rejected else record.success
        actual_failure = source.error is not None and not isinstance(source.error, StopIteration)
        failed = (actual_failure or rejection.error is not None or record.cleanup.error is not None
                  or record.diagnostic.error is not None)
        if failed and record.entry.error is not None:
            seed = record.restore(record.entry)
        elif (actual_failure and (record.rejection_trigger is None or record.source_trigger is None
                                or record.source_trigger <= record.rejection_trigger)):
            seed = source
        elif rejection.error is not None:
            seed = rejection
        elif record.cleanup.error is not None:
            seed = record.cleanup
        elif record.diagnostic.error is not None:
            seed = record.diagnostic
        else:
            seed = source
        prepared_join = (record.restore(record.prepared_joined_view)
                         if record.prepared_joined_view is not None else record.success)
        return record.settle(seed, secondary=(source, rejection, record.diagnostic, record.cleanup, prepared_join))

    def _drive_invocation(self, record):
        while True:
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                record.joined_view = record.compose_joined(record, quarantine.restore(quarantine.blocked_view))
                return record.restore(record.joined_view)
            blocked = self._accounting_blocked_record
            if blocked is not None:
                record.joined_view = record.compose_joined(record, blocked.restore(blocked.accounting_blocked_view))
                return record.restore(record.joined_view)
            with self._state_lock:
                parent = self._invocation_record
                accounting_pending = (self._unsettled_accounting > self._outstanding_calls)
                if parent is None and not accounting_pending:
                    self._invocation_owner = record.token
                    self._invocation_thread = record.thread
                    self._invocation_record = record
                    record.owns = True
                    break
                parent_cell = None if parent is None else parent.cell
            parent = None
            if parent_cell is None:
                joined = record.capture(record.wait, 0.01)
            else:
                joined = _await_attempt_drain(parent_cell)
            parent_cell = None
            if joined.error is not None:
                record.joined_view = record.compose_joined(record, joined)
                return record.restore(record.joined_view)
            joined = None
        with self._state_lock:
            old = self._retirement_generation
            if old is None:
                old = next((item for item in reversed(self._retirement_history)
                            if item.deferred and item.finished), None)
            old_cell = None if old is None else old.cell
        old = parent = None
        if not record.closing and not self.closed and old_cell is not None:
            joined = _await_attempt_drain(old_cell)
            old_cell = None
            if joined.error is not None:
                record.joined_view = record.compose_joined(record, joined)
                return record.restore(record.joined_view)
            joined = None
        old_cell = None
        record.acquired = record.acquire()
        if not record.acquired:
            raise RuntimeError("attempt mutex acquisition did not succeed")
        record.activate()
        with self._state_lock:
            self.running_thread = record.thread
        if not record.closing:
            record.source_invoked = True
            record.source = record.capture(record.advance, record.extent, record)
            record.event_candidate = record.source.error is None
            if record.source.error is not None:
                record.deferred = True
        record.response_identity = self.response_id
        record.prepared = self._prepared_prompt
        record.quarantine.prepared_owner = record.prepared
        if record.deferred:
            record.cleanup = record.capture(record.claim_retirement, record)
        record.release_execution(record)
        record.activate()
        if record.diagnostic_pending:
            record.diagnostic_pending = False
            record.diagnostic = record.capture(record.failure_observer, record)
        if record.deferred:
            record.cleanup = record.coordinate(record)
        return record.invocation_outcome(record)

    def _retain_invocation_history(self, record):
        if not record.history_retained:
            self._retirement_history.append(record)
            record.history_retained = True

    @staticmethod
    def _compose_joined_view(record, joined):
        """One entry-policy boundary; never raise/recapture a joined result."""
        if record.joined_view is not None:
            return record.joined_view
        record.joined_original_view = record.snapshot(joined)
        record._select_value_affinity()
        actual_failure = joined.error is not None and not isinstance(joined.error, StopIteration)
        if actual_failure and record.entry.error is not None:
            composed = record.settle(record.restore(record.entry), secondary=(joined,))
            composed.value = joined.value
        else:
            composed = joined
        return record.snapshot(composed)

    @staticmethod
    def _compose_invocation(record, *extra):
        base = record.invocation_outcome(record)
        retained = tuple(record.restore(view) for view in record.event._notifications)
        cancelled = record.restore(record.cancel_view) if record.cancel_view is not None else record.success
        outcome = record.settle(base, secondary=(*extra, *retained, cancelled))
        real_failure = (outcome.error is not None and not isinstance(outcome.error, StopIteration))
        if real_failure and record.entry.error is not None and record.joined_view is None:
            outcome = record.settle(record.restore(record.entry), secondary=(outcome,))
        return outcome

    def _discharge_successful_accounting(self, record):
        """Drop superseded success roots outside execution/state mutexes."""
        selected = []
        with self._state_lock:
            candidates = (self._accounting_record, record.displaced, self._retirement_generation)
            for previous in candidates:
                if (previous is None or previous is record or previous.payload_discharged
                        or previous.attempt is not self or not previous.classified or not previous.cell.ready
                        or previous.accountingBlocked or previous.accounting_failure is not None
                        or previous.post_accounting_failure is not None or previous.history_retained
                        or previous.cell.published_view is None or previous.cell.drain_view is None
                        or previous.cell.published_view.error is not None or previous.cell.drain_view.error is not None
                        or previous.quarantine.release_exception is not None
                        or previous.quarantine.disposition == "RELEASE_UNCONFIRMED"):
                    continue
                if not any(item is previous for item in selected):
                    selected.append(previous)
                if self._accounting_record is previous:
                    self._accounting_record = None
                if self._retirement_generation is previous:
                    self._retirement_generation = None
        previous = candidates = None
        for superseded in selected:
            _AttemptInvocation._discharge_payload(superseded)
        superseded = selected = None  # Discharge is before all-event acceptance.

    def _complete_invocation_accounting(self, record, outcome):
        # The decrement is not the final barrier. Retain the exact driver until
        # its call, every contributing notification, and presentation classify.
        finished = record.capture(record.finish, record.token, None, None, None, record=record)
        failed = finished.error is not None
        if failed:
            if record.finished:
                record.post_accounting_failure = finished.error
            else:
                record.accounting_failure = finished.error
            outcome = record.settle(outcome, secondary=(finished,))
        elif record.owns:
            outcome = record.service_late_cancel(record, outcome)
            record.delivered = record.event_candidate and not record.event_rejected and outcome.error is None
        displaced = None
        while True:
            # Everything which may settle, snapshot, notify, or retain history
            # happens outside the state mutex, before the final ready publish.
            if outcome.error is not None and not record.history_retained:
                retained = record.capture(record.retain_history, record)
                outcome = record.settle(outcome, secondary=(retained,))
                if retained.error is not None:
                    failed = True
                    record.post_accounting_failure = retained.error
                elif record.owns and not failed:
                    outcome = record.service_late_cancel(record, outcome)
                    record.delivered = record.event_candidate and not record.event_rejected and outcome.error is None
            view = record.snapshot(outcome)
            presentation = record.restore(record.accounting_blocked_view if not record.finished else view)
            blocked_presentation = record.restore(record.accounting_blocked_view)
            with self._state_lock:
                notify = (not failed and not record.aggregate_notified and self._retired
                          and self._outstanding_calls == 0 and self._unsettled_accounting == 1
                          and not self._observation_authority.accountingBlocked
                          and not self._observation_authority.quarantined)
                if notify:
                    record.aggregate_notified = True
                else:
                    if record.classified or self._unsettled_accounting <= 0:
                        raise RuntimeError("attempt accounting classification changed")
                    slot_conflict = (record.owns and self._accounting_record is not None
                                     and self._accounting_record is not record)
                    identity_conflict = (record.owns and (self._invocation_record is not record
                                                         or self._invocation_owner is not record.token))
                    blocked = failed or not record.finished or slot_conflict or identity_conflict
                    displaced = (self._invocation_record, self._invocation_owner, self._accounting_record,
                                 self._failed_accounting_record)
                    record.classification_refs = displaced
                    record.accounting_outcome_view = view
                    record.drain_view = view
                    record.cell.drain_view = view
                    record.accountingBlocked = record.cell.accountingBlocked = blocked
                    if blocked:
                        if slot_conflict or identity_conflict:
                            presentation = blocked_presentation
                        record.delivered = False
                        record.cell.authority.accountingBlocked = True
                        self._accounting_blocked_record = record
                        record.accounting_evidence_previous = self._failed_accounting_record
                        self._failed_accounting_record = record
                    else:
                        if record.owns and outcome.error is None:
                            self._accounting_record = record  # One classified-success slot.
                        if (record.owns and self._invocation_record is record
                                and self._invocation_owner is record.token):
                            self._invocation_record = self._invocation_owner = self._invocation_thread = None
                            self.running_thread = None
                    self._unsettled_accounting -= 1
                    record.classified = record.accounting_call_settled = True
                    record.cell.ready = True
                    break
            # An early raw event wake is not an accounting witness. Successors
            # and lease snapshots recheck the classified predicate under mutex.
            notified = record.capture(record.aggregate_notify)
            if notified.error is not None:
                record.event._notifications.append(record.snapshot(notified))
                record.post_accounting_failure = notified.error
                failed = True
                outcome = record.settle(outcome, secondary=(notified,))
            elif record.owns:
                outcome = record.service_late_cancel(record, outcome)
                record.delivered = record.event_candidate and not record.event_rejected and outcome.error is None
        displaced = None
        return presentation

    def _finalize_nonowner(self, record, outcome):
        """An interrupted join must not reacquire the other driver's mutex."""
        outcome = record.finish_extent(record, self._compose_invocation(record, outcome))
        if outcome.error is not None:
            retained = record.capture(record.retain_history, record)
            outcome = record.settle(outcome, secondary=(retained,))
        view = record.snapshot(outcome)
        detached = record.restore(view)
        record.published_view = view
        record.cell.published_view = view
        record.publish(detached)
        record.published = view
        notified = record.capture(record.notify)
        if notified.error is not None:
            record.event._notifications.append(record.snapshot(notified))
        outcome = self._compose_invocation(record, outcome)
        if outcome.error is not None and not record.history_retained:
            retained = record.capture(record.retain_history, record)
            outcome = record.settle(outcome, secondary=(retained,))
        return record.complete_accounting(record, outcome)

    def _service_late_cancel(self, record, outcome):
        """One pass per callback phase; cancellation never recursively retires."""
        if record.event_candidate and not record.cancel_recognized:
            cancelled = record.capture(record.final_cancel)
            if cancelled.error is not None:
                record.cancel_view = record.snapshot(cancelled)
                record.cancel_recognized = record.event_rejected = True
                record.deferred = True
                if record.first_trigger is None:
                    record.first_trigger = cancelled.error
        if (record.owns and record.deferred and not record.retirement_done
                and not record.late_cancel_retirement_attempted and record.joined_view is None):
            record.late_cancel_retirement_attempted = True
            record.cleanup = record.coordinate(record)
            outcome = record.finish_extent(record, self._compose_invocation(record, outcome))
        outcome = self._compose_invocation(record, outcome)
        if record.event_candidate and outcome.error is not None:
            record.event_rejected = True
            if record.delivery_rejection_view is None:
                record.delivery_rejection_view = record.snapshot(outcome)
        undelivered = not record.event_candidate or record.event_rejected
        if (record.owns and record.retirement_done and self._retired and record.cleanup.error is None
                and undelivered and not record.eviction_done and record.response_identity is not None):
            record.eviction_done = True
            evicted = record.capture(record.evict, record.response_identity)
            if evicted.error is not None:
                record.event._notifications.append(record.snapshot(evicted))
            # Eviction is itself callback-capable. The candidate remains rejected.
            if record.event_candidate and not record.cancel_recognized:
                cancelled = record.capture(record.final_cancel)
                if cancelled.error is not None:
                    record.cancel_recognized = True
                    record.cancel_view = record.snapshot(cancelled)
            outcome = self._compose_invocation(record, outcome)
        return outcome

    def _finalize_invocation(self, record, outcome):
        """All callback-capable work precedes the final accounting barrier."""
        if not record.owns:
            return record.finalize_nonowner(record, outcome)
        if record.acquired:
            record.release_execution(record)
            record.activate()
        if record.owns and record.deferred and not record.retirement_done and record.joined_view is None:
            record.cleanup = record.coordinate(record)
        outcome = record.finish_extent(record, record.settle(
            record.invocation_outcome(record), secondary=(outcome,)))
        if record.owns and record.deferred and not record.retirement_done and record.joined_view is None:
            record.cleanup = record.coordinate(record)
            outcome = record.finish_extent(record, self._compose_invocation(record, outcome))
        outcome = self._compose_invocation(record, outcome)
        if outcome.error is not None:
            retained = record.capture(record.retain_history, record)
            outcome = record.settle(outcome, secondary=(retained,))
        # Freeze local references and detach BEFORE taking the execution mutex.
        view = record.snapshot(outcome)
        detached = record.restore(view)
        record.acquired = record.acquire()
        if not record.acquired:
            raise RuntimeError("attempt mutex acquisition did not succeed")
        record.published_view = view
        record.cell.published_view = view
        record.publish(detached)
        record.published = view
        record.release_execution(record)
        notified = record.capture(record.notify)
        if notified.error is not None:
            record.event._notifications.append(record.snapshot(notified))
        outcome = record.service_late_cancel(record, outcome)
        if outcome.error is not None and not record.history_retained:
            retained = record.capture(record.retain_history, record)
            if retained.error is not None:
                record.event._notifications.append(record.snapshot(retained))
        # Superseded/current settlement roots can run final decrefs. Discharge
        # them before acceptance, then service any parent flag they produce.
        discharged = record.capture(record.discharge_accounting, record)
        if discharged.error is not None:
            record.event._notifications.append(record.snapshot(discharged))
        record.roots = record.displaced = None
        outcome = record.service_late_cancel(record, outcome)
        if outcome.error is not None and not record.history_retained:
            retained = record.capture(record.retain_history, record)
            if retained.error is not None:
                record.event._notifications.append(record.snapshot(retained))
        outcome = record.service_late_cancel(record, outcome)
        if record.event_rejected and outcome.error is None:
            outcome = record.settle(record.restore(record.delivery_rejection_view), secondary=(outcome,))
        record.delivered = record.event_candidate and not record.event_rejected and outcome.error is None
        return record.complete_accounting(record, outcome)

    @staticmethod
    def _finish_invocation_extent(record, outcome):
        if not record.extent.active:
            return outcome
        if isinstance(outcome.error, StopIteration) and record.cleanup.error is None:
            record.extent.normal_stop = True
        exited = record.capture(record.exit_extent,
            None if outcome.error is None else type(outcome.error), outcome.error,
            None if outcome.error is None else outcome.error.__traceback__)
        # Preserve roots, but never replay a serviced/failed ticket batch when
        # outside-lock retirement activates this physical extent again.
        record.ticket_batches.append(record.extent.tickets)
        record.extent.tickets = []
        return record.settle(outcome, secondary=(exited,))

    def _invoke(self, *, closing):
        entry = sys.exception()
        with self._state_lock:
            release_state = self._success_release_state
            terminal = self._terminal_locked()
        if release_state in {"RUNNING", "FAILED"}:
            return _present_release_refusal(self, entry)
        if terminal:
            if closing:
                return None
            raise StopIteration
        quarantine = self._quarantine
        if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
            return quarantine.resolve(quarantine.restore(quarantine.blocked_view))
        blocked = self._accounting_blocked_record
        if blocked is not None:
            return blocked.resolve(blocked.restore(blocked.accounting_blocked_view))
        ident = threading.get_ident()
        with self._state_lock:
            parent = self._invocation_record
            accounting_blocked = parent is not None and parent.accountingBlocked
            recursive = (not accounting_blocked and parent is not None and self._invocation_owner is parent.token
                         and self._invocation_thread == ident and not parent.classified)
            if recursive:
                parent.deferred = True
                if parent.first_trigger is None:
                    parent.first_trigger = parent.token if closing else parent.rejection.error
                if not closing:
                    if not parent.rejected:
                        parent.trigger_serial += 1
                        parent.rejection_trigger = parent.trigger_serial
                    parent.rejected = True
        if accounting_blocked:
            return parent.resolve(parent.restore(parent.accounting_blocked_view))
        if recursive:
            if closing:
                self.cancel()
                return None
            raise parent.rejection.error
        prepared = self._prepared_prompt
        if prepared is not None:
            with prepared._lock:
                generation = prepared._close_event
                same_stack = (prepared._close_thread == ident and generation is not None
                              and generation._owner is prepared and not generation._completion.done())
            if same_stack:
                if closing:
                    self.cancel()
                    return None
                # Cross-owner prepared cleanup owns this thread. Never join the
                # attempt that is itself awaiting this exact prepared generation.
                if parent is not None:
                    with self._state_lock:
                        if self._invocation_record is parent and not parent.classified:
                            parent.deferred = True
                            if not parent.rejected:
                                parent.trigger_serial += 1
                                parent.rejection_trigger = parent.trigger_serial
                            parent.rejected = True
                            if parent.first_trigger is None:
                                parent.first_trigger = parent.rejection.error
                    raise parent.rejection.error
                raise generation._cycle_rejection.error
        if closing:
            self.cancel()
        parent = prepared = generation = None
        # Only an inert exact record and raw entry exist before ticket admission.
        record = _AttemptInvocation.__new__(_AttemptInvocation)
        ticket = _InvocationEntryTicket(record, entry)
        record = entry = None
        record = _construct_registered_entry(self, closing, ticket, ident)
        ticket = None
        if record is None:
            with self._state_lock:
                failed = self._success_release_state == "FAILED"
            if failed:
                return _present_release_refusal(self, sys.exception())
            entry = None
            if closing:
                return None
            raise StopIteration
        entry = None
        public_resolve = record.resolve
        outcome = record.success
        try:
            outcome = record.drive(record)
        except BaseException as error:
            quarantine = self._quarantine
            if quarantine is not None and quarantine.disposition == "RELEASE_UNCONFIRMED":
                raise
            failure = record.carrier(error=error)
            if record.acquired:
                record.cleanup = failure
                record.release_execution(record)
                record.activate()
            outcome = record.settle(outcome, secondary=(failure,))
        finally:
            quarantine = self._quarantine
            if quarantine is None or quarantine.disposition != "RELEASE_UNCONFIRMED":
                outcome = record.finalize(record, outcome)
        return public_resolve(outcome)

    def close(self):
        return self._invoke(closing=True)


class _CountPreparation:
    """One count-only owner; no request seat or source admission authority."""

    __slots__ = ("state", "owner", "reservation")

    def __init__(self, owner):
        self.state = "preparing"
        self.owner = owner
        self.reservation = None


class DelegatedClient(_DeliveryOwner):
    """RuntimeClient-compatible, one active fixed-length greedy request at a time."""

    request_body_limit_bytes = _BODY_BYTES
    runtime_id = "compiled_gkm_v1"
    role_names = ("worker_a", "worker_b")
    from .tokenizer_admission import _DescriptorPolicy
    _prompt_descriptor_policy = _DescriptorPolicy.DELEGATED
    counter_fields = _COUNTER_FIELDS

    def __init__(self, experiment: Experiment, role_connections, timeout=60.0, source=None):
        if not isinstance(experiment, Experiment):
            raise TypeError("GKM runtime requires an Experiment")
        profile = experiment.resolve()  # Native capability admission is mandatory.
        if profile.client_runtime != self.runtime_id:
            raise ValueError("GKM runtime requires the compiled_gkm_v1 profile")
        budget = experiment.budget
        if self.runtime_id == "compiled_fss_v1":
            from pllm.profiles import _fss_policy

            policy = _fss_policy(experiment.pipeline)
            if policy is None:
                raise ValueError("FuseFSS runtime requires its complete component policy")
            self._capacity = policy.capacity
        else:
            self._capacity = experiment.pipeline.components["linear"].params.get("capacity", "capsule")
        if (self.runtime_id == "compiled_gkm_v1" and
                experiment.pipeline.components["linear"].params.get("execution") == BATCH_EXECUTION):
            self.counter_fields = self.counter_fields | _BATCH_TRANSPORT_FIELDS
        expanded = self._capacity == "decoder"
        if not (1 <= budget.max_input_tokens <= (512 if expanded else 32)
                and 1 <= budget.max_new_tokens <= (65 if expanded else 9)
                and 1 <= budget.requests <= 64):
            raise ValueError("GKM Experiment exceeds its bounded workload")
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("GKM timeout must be positive and finite")
        if role_connections is None or set(role_connections) != set(self.role_names):
            raise ValueError("GKM runtime requires both worker connections")
        connections = {}
        for role, value in role_connections.items():
            if (type(value) is not tuple or len(value) != 2
                    or any(type(item) is not str or not item or len(item) > 4096 for item in value)):
                raise ValueError("GKM worker connections require URL and API key strings")
            connections[role] = (_normalized_inference_endpoint(value[0]).rstrip("/"), value[1])
        if len({value[0] for value in connections.values()}) != len(self.role_names):
            raise ValueError("GKM workers require distinct endpoints")
        self.experiment = profile
        self._declaration = experiment
        self._experiment_budget = budget
        self.default_model = profile.model
        self.role_connections = MappingProxyType(connections)
        self.timeout = float(timeout)
        self._source = source
        self._source_checked = False
        self._lock = threading.RLock()
        self._closing = False
        self._active = None
        self._initialize_deliveries()
        self._drain_attempt = None
        self._compact_cleanup = None
        self._failed_request_cleanup = None
        self._count_preparation = None
        self._fss_failure_observer = None
        self._tokenizer_owner = ContextVar("pllm_gkm_tokenizer_owner", default=None)
        self._tokenizer_scopes = set()
        self._result_hook = None
        self.records = OrderedDict()
        self.audit = _DelegatedAudit(self._lock, self.counter_fields)
        self.prepared_inventory_rows = 0
        self.prefill_cache_mode = "off"
        self.prefill_cache_bytes = 0
        self.decode_cache = None
        self.http, self.headers = _NoProviderHTTP(), {}
        # The dashboard's ordinary bundle sampler must see no retained body/KV.
        self._transformer_state_lock = self._lock
        self._transformer_states = MappingProxyType({})

    def _check_open(self):
        if self._closing:
            raise ProtocolError("GKM client is closed", 409)
        if getattr(self, "_count_preparation", None) is not None:
            raise ProtocolError("client has pending token count preparation/cleanup", 409)
        failed = getattr(self, "_failed_request_cleanup", None)
        if failed is not None and failed.pending_retirement:
            raise ProtocolError("client has pending request cleanup", 409)

    def _fss_control_snapshot(self):
        if not self._lock.acquire(blocking=False):
            return None
        try:
            attempt = self._active
            return (attempt._fss_control_boundary
                    if type(attempt) is _Attempt and not attempt.closed else None)
        finally:
            self._lock.release()

    def _model(self, model):
        self._check_open()
        if model != self.default_model:
            raise GatewayError("request model conflicts with Experiment model", param="model")

    def _admit(self, body):
        from .prompt_input import admit_body
        from .http_gateway import validate_local_response_body
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if admitted_input is None:
            body = _body_snapshot(body)
        else:
            # Snapshot metadata separately; never recursively copy the raw tag.
            metadata_body = {key: value for key, value in body.items() if key != "input"}
            body = {**_body_snapshot(metadata_body), "input": admitted_input}
        body.setdefault("model", self.default_model)
        try:
            body = (validate_response_body(body) if admitted_input is None else
                    validate_local_response_body(body, admitted_input=admitted_input))
        except GatewayError:
            raise
        except (TypeError, ValueError) as error:
            raise GatewayError("Malformed GKM response body") from error
        self._model(body["model"])
        if body.get("previous_response_id") is not None:
            raise _unsupported("previous_response_id", "GKM does not retain continuation state")
        for name in ("tools", "include", "reasoning"):
            if body.get(name):
                raise _unsupported(name, f"GKM does not support {name}")
        for name in ("max_tool_calls", "prompt_cache_key"):
            if body.get(name) is not None:
                raise _unsupported(name, f"GKM does not support {name}")
        if body.get("tool_choice", "auto") not in ("auto", "none"):
            raise _unsupported("tool_choice", "GKM does not support tool selection")
        if body.get("truncation", "disabled") != "disabled":
            raise _unsupported("truncation", "GKM requires the complete untruncated input")
        for name, expected in (("temperature", 0), ("top_p", 1)):
            if body.get(name) is not None and body[name] != expected:
                raise _unsupported(name, "GKM requires fixed-length greedy generation")
            body[name] = expected
        count = body.setdefault("max_output_tokens", self._experiment_budget.max_new_tokens)
        if count > self._experiment_budget.max_new_tokens:
            raise GatewayError("max_output_tokens exceeds Experiment budget", param="max_output_tokens")
        metadata = body.get("metadata")
        if metadata is not None and (len(metadata) > 16 or any(
                type(value) is not str or len(key) > 64 or len(value) > 512
                for key, value in metadata.items())):
            raise GatewayError("metadata requires at most 16 bounded string pairs", param="metadata")
        if admitted_input is None:
            _text_input(body["input"])
            normalize_input(body["input"], instructions=body.get("instructions"))
        return body

    @classmethod
    def _resolve_prompt_source(cls, declaration):
        return _admit_source(declaration)

    def _ensure_source(self):
        with self._lock:
            self._check_open()
            if not self._source_checked:
                source = self._source if self._source is not None else self._resolve_prompt_source(self._declaration)
                contract = source.contract
                expanded = self._capacity == "decoder"
                if (source.model != self._declaration.pipeline.model
                        or getattr(source, "capacity", "capsule") != self._capacity
                        or contract["input_rows"] != self._experiment_budget.max_input_tokens
                        or contract["decode_steps"] != self._experiment_budget.max_new_tokens - 1
                        or not 1 <= contract["vocabulary"] <= (262144 if expanded else 256)
                        or not 0 < source.source_float32_bytes <= (4 << 30 if expanded else 8 << 20)):
                    raise ValueError("GKM source differs from the admitted Experiment")
                result_payload_limit(contract, capacity=self._capacity)
                self._source, self._source_checked = source, True
            return self._source

    def _prompt_metadata_owner(self):
        """Borrow ONLY an already checked owner. Never lazily resolve here."""
        with self._lock:
            self._check_open()
            return self._source if self._source_checked else None

    def _prepare_count_prompt(self, body, slot):
        from . import tokenizer_admission
        from .responses import ResponsesError, _prepare_prompt, _owned_prompt_source

        owner = slot.owner
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if owner._closed or owner._failure is not None or owner._payload is not None:
            raise ResponsesError("prompt preparation owner is unavailable")
        # The count slot already owns its actual reservation. Borrow only an
        # already checked source; this path never resolves or admits a source.
        with self._lock:
            source = self._source if self._source_checked else None
        snapshot = None
        if source is not None:
            descriptor = source.tokenizer_descriptor
            if admitted_input is not None:
                check_vocabulary(admitted_input, descriptor.get("vocab_size"))
            tokenizer = source.tokenizer()
            owner._adopt_tokenizer(tokenizer)
            association = _owned_prompt_source(source)
        else:
            from pllm.deployment.execution import _TokenizerView

            snapshot = tokenizer_admission._capture_prompt_metadata(
                self._declaration.pipeline.model, policy=self._prompt_descriptor_policy,
                capacity=self._capacity, input_rows=self._experiment_budget.max_input_tokens,
                outputs=self._experiment_budget.max_new_tokens,
                manifest_template=None, expected_source_lock=None)
            view = _TokenizerView._from_prompt_snapshot(snapshot)
            descriptor = view.tokenizer_descriptor
            if admitted_input is not None:
                check_vocabulary(admitted_input, descriptor.get("vocab_size"))
            tokenizer = view.tokenizer()
            owner._adopt_tokenizer(tokenizer)
            association = snapshot.association()
        prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
            source=association, _pending_source=snapshot, _preparation_owner=owner,
            admitted_input=admitted_input)
        ids = prepared._payload.ids
        if (not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                or any(i >= descriptor["vocab_size"] for i in ids)):
            raise GatewayError("request input exceeds selected budget", param="input")
        return prepared

    def _prepare_request_prompt(self, body, *, attempt=None, messages=None, tools=None,
                                metadata_view=None, source=None, _count_slot=None,
                                _preparation_owner=None, admitted_input=None):
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if _count_slot is not None:
            return self._prepare_count_prompt(body, _count_slot)
        from . import tokenizer_admission
        from .responses import ResponsesError, _PreparedPromptUse, _prepare_prompt, _owned_prompt_source

        if attempt is not None and attempt._prepared_prompt is not None:
            owner = attempt._prepared_prompt
            if (owner._payload is None or owner._failure is not None or owner._closed
                    or owner._used or (_preparation_owner is not None and _preparation_owner is not owner)):
                raise ResponsesError("attempt already owns incomplete or retired prompt preparation")
            return owner
        if attempt is not None:
            owner = _PreparedPromptUse._empty() if _preparation_owner is None else _preparation_owner
            attempt._prepared_prompt = owner  # Real attempt roots BEFORE acquisition/construction.
        else:
            if _preparation_owner is None:
                raise ResponsesError("prompt preparation requires a caller-rooted owner")
            owner = _preparation_owner
        if owner._closed or owner._failure is not None or owner._payload is not None:
            raise ResponsesError("prompt preparation owner is unavailable")
        tokenizer = snapshot = view = prepared = None
        try:
            source = self._prompt_metadata_owner() if source is None else source
            if source is not None:
                if metadata_view is not None:
                    metadata_view._check_owned_prompt_metadata(source, self._declaration.pipeline.model)
                descriptor = source.tokenizer_descriptor
                if admitted_input is not None:
                    check_vocabulary(admitted_input, descriptor.get("vocab_size"))
                tokenizer = source.tokenizer()
                owner._adopt_tokenizer(tokenizer)
                association = _owned_prompt_source(source)
            else:
                # Existing metadata allowances, held until the prepared owner
                # retires. No source inventory/contract/payload admission yet.
                from pllm.deployment.execution import _TokenizerView

                owner._reserve_metadata(
                    tokenizer_admission.DECODER_METADATA_MEMORY_BYTES
                    if self._capacity == "decoder" else 1 << 20)
                snapshot = tokenizer_admission._capture_prompt_metadata(
                    self._declaration.pipeline.model, policy=self._prompt_descriptor_policy,
                    capacity=self._capacity, input_rows=self._experiment_budget.max_input_tokens,
                    outputs=self._experiment_budget.max_new_tokens,
                    manifest_template=None if metadata_view is None else metadata_view.manifest.get("chat_template"),
                    expected_source_lock=None if metadata_view is None else metadata_view.source_lock_digest)
                if metadata_view is not None:
                    metadata_view._check_prompt_snapshot(snapshot, self._declaration.pipeline.model)
                view = _TokenizerView._from_prompt_snapshot(snapshot)
                descriptor = view.tokenizer_descriptor
                if admitted_input is not None:
                    check_vocabulary(admitted_input, descriptor.get("vocab_size"))
                tokenizer = view.tokenizer()
                owner._adopt_tokenizer(tokenizer)
                association = snapshot.association()
            prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
                source=association, messages=messages, tools=tools,
                _pending_source=snapshot, _preparation_owner=owner,
                admitted_input=admitted_input)
            ids = prepared._payload.ids
            if (not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                    or any(i >= descriptor["vocab_size"] for i in ids)):
                raise GatewayError("request input exceeds selected budget", param="input")
            if attempt is not None:
                prepared.claim()
            return prepared
        except BaseException as error:
            # Preserve failure on the already rooted owner. Actual attempt/count/
            # lease retirement runs AFTER these constructor/render frames unwind.
            owner._failure = error
            raise
    @contextmanager
    def tokenizer_scope(self):
        existing = self._tokenizer_owner.get()
        if existing is not None:
            self._check_open()
            yield
            return
        owner = _ScopedTokenizer()
        with self._lock:
            self._check_open()
            if self._tokenizer_scopes:
                raise ProtocolError("GKM client already owns a tokenizer scope", 409)
            self._tokenizer_scopes.add(owner)
        token = self._tokenizer_owner.set(owner)
        try:
            yield
        finally:
            try:
                owner.close()
            finally:
                self._tokenizer_owner.reset(token)
                with self._lock:
                    self._tokenizer_scopes.discard(owner)

    def _encode(self, body, source, *, attempt=None):
        from .responses import _prepared_admission
        prepared = None if attempt is None else attempt._prepared_prompt
        with _prepared_admission(prepared):
            return self._encode_admitted(body, source, attempt=attempt)

    def _encode_admitted(self, body, source, *, attempt=None):
        from .prompt_input import admit_body, check_vocabulary
        body, admitted_input = admit_body(body, self._experiment_budget, experiment=self._declaration)
        if admitted_input is not None:
            check_vocabulary(admitted_input, source.contract["vocabulary"])
        prepared = None if attempt is None else attempt._prepared_prompt
        if prepared is not None:
            try:
                prepared._bind_owned_source(body, source)
                tokenizer, ids = prepared.consume(body, _owned_prompt_source(source))
            except ResponsesError as error:
                raise GatewayError(str(error), param="input") from error
            if not 1 <= len(ids) <= self._experiment_budget.max_input_tokens or any(
                    token >= source.contract["vocabulary"] for token in ids):
                raise GatewayError("prepared input exceeds source/input budget", param="input")
            return tokenizer, ids
        tokenizer = self._tokenizer_owner.get().get(source)
        descriptor = source.tokenizer_descriptor
        try:
            prepared = _prepare_prompt(body, descriptor=descriptor, tokenizer=tokenizer,
                                       source=_owned_prompt_source(source), admitted_input=admitted_input)
        except ResponsesError as error:
            raise GatewayError(str(error), param="input") from error
        # Direct callers already have an owned tokenizer scope. The immutable
        # payload is used here too, without transferring/closing its borrowed tokenizer.
        if attempt is not None:
            prepared.claim()
        _, ids = prepared.consume(body, _owned_prompt_source(source))
        from .prompt_input import _OwnedIds
        if (type(ids) not in (list, tuple, _OwnedIds) or not 1 <= len(ids) <= self._experiment_budget.max_input_tokens
                or any(type(token) is not int or not 0 <= token < source.contract["vocabulary"]
                       for token in ids)):
            raise GatewayError("GKM tokenized input exceeds its complete-table/input budget", param="input")
        if attempt is not None:
            # The generator's lexical tokenizer scope ends before event delivery.
            # Transfer actual custody to the attempt until acceptance/cancellation retires it.
            self._tokenizer_owner.get()._detach(source)
            attempt._prepared_prompt = prepared
        return tokenizer, ids if admitted_input is not None else tuple(ids)

    def _response_input_tokens(self, model, input):
        from contextlib import ExitStack
        from pllm.deployment.resources import reserve_incremental_memory
        from . import tokenizer_admission
        from .responses import _PreparedPromptUse

        with self._lock:
            body = self._admit({"model": model, "input": input})
            cleanup = getattr(self, "_compact_cleanup", None)
            if (self._active is not None or self._tokenizer_scopes
                    or (cleanup is not None and not cleanup.closed)):
                error = ProtocolError("client already owns request/tokenizer cleanup", 409)
                error.annotate_request_failure({"stage": "input_count", "role": "client",
                                              "code": "count_owner_busy", "http_status": None})
                raise error
            slot = _CountPreparation(_PreparedPromptUse._empty())
            self._count_preparation = slot
        try:
            slot.owner._metadata_owner = ExitStack()
            slot.reservation = reserve_incremental_memory(
                tokenizer_admission.DECODER_METADATA_MEMORY_BYTES
                if self._capacity == "decoder" else 1 << 20)
            slot.owner._metadata_owner.enter_context(slot.reservation)
            prepared = self._prepare_request_prompt(body, _count_slot=slot)
            count = len(prepared._payload.ids)
        except BaseException as error:
            # Constructor failures may own native/metadata temporaries only in
            # inactive traceback frames. Retire those under the SAME allowance.
            slot.owner._failure = error
            self._retire_count_preparation(slot, primary=error)
            if isinstance(error, ResponsesError):
                raise GatewayError(str(error), param="input") from error
            raise
        self._retire_count_preparation(slot)
        return count

    def _retire_count_preparation(self, slot, *, primary=None):
        with self._lock:
            slot.state = "draining"
        try:
            slot.owner.close()
        except BaseException as cleanup:
            slot.reservation.retain_failed((slot.owner,))
            with self._lock:
                slot.state = "pending"
            if primary is None:
                raise
            primary.add_note(f"token count cleanup retained owner: {type(cleanup).__name__}")
        else:
            with self._lock:
                self._count_preparation = None

    def _validate_result(self, result, source, ids, count):
        """Check bounded transport shape; native finish is the verification authority."""
        if not isinstance(result, GkmDecoderResult):
            raise ProtocolError("GKM transport did not return an accepted decoder result")
        position = len(ids) + count - 1
        cfg = source.config
        cfg = cfg.get("text_config", cfg)
        heads = cfg.get("num_key_value_heads", cfg["num_attention_heads"])
        width = (cfg["head_dim"] if cfg["model_type"] == "qwen3"
                 else cfg["hidden_size"] // cfg["num_attention_heads"])
        shape = (position, heads, width)
        if (type(result.acceptance) is not bytes or not 0 < len(result.acceptance) <= 16 << 10
                or type(result.selected) is not tuple or len(result.selected) != count
                or any(type(t) is not int or not 0 <= t < source.contract["vocabulary"] for t in result.selected)
                or type(result.executed) is not tuple or result.executed != ids + result.selected[:-1]
                or type(result.position) is not int or result.position != position
                or type(result.logits) is not tuple or len(result.logits) != count
                or any(type(row) is not bytes or len(row) != 4 * source.contract["vocabulary"]
                       for row in result.logits)
                or type(result.kv) is not tuple or len(result.kv) != cfg["num_hidden_layers"]):
            raise ProtocolError("GKM accepted result differs from the fixed-length full-state contract")
        size = sum(map(len, result.logits)) + len(result.acceptance)
        for row in result.kv:
            if (type(row) is not tuple or len(row) != 3 or row[0] != shape
                    or any(type(data) is not bytes or len(data) != math.prod(shape) * 4 for data in row[1:])):
                raise ProtocolError("GKM accepted full-KV shape differs from the request")
            size += len(row[1]) + len(row[2])
        if size > result_payload_limit(source.contract, capacity=self._capacity):
            raise ProtocolError("GKM accepted result exceeds its bounded owner")

    def _execute(self, source, ids, count, attempt):
        return _execute_request(self._declaration, source, ids, count,
                                self.role_connections, self.timeout, attempt)

    def _produce(self, attempt):
        from .responses import _prepared_admission
        from .prompt_input import input_binding_scope
        from .telemetry import private_input_telemetry
        with private_input_telemetry(getattr(attempt, "_private_input", False)), _prepared_admission(attempt._prepared_prompt), input_binding_scope(getattr(attempt, "_input_binding", None)):
            binding = getattr(attempt, "_input_binding", None)
            if binding is not None and binding.source_preview is not None:
                binding.source_preview[2]()
            return self._produce_admitted(attempt)

    def _produce_admitted(self, attempt):
        result = tokenizer = source = None
        ids = ()
        body = attempt.body
        failure_stage = None
        failure_error = None
        try:
            attempt.check_cancelled()
            with self.tokenizer_scope():
                try:
                    failure_stage = "prepare_prompt"
                    self._prepare_request_prompt(body, attempt=attempt)
                    failure_stage = None
                    attempt.check_cancelled()
                    failure_stage = "validate_source"
                    binding = getattr(attempt, "_input_binding", None)
                    preview = None if binding is None else binding.source_preview
                    if preview is not None:
                        preview[2]()
                    source = self._ensure_source()
                    failure_stage = "bind_encode"
                    tokenizer, ids = self._encode(body, source, attempt=attempt)
                    failure_stage = None
                    count = body["max_output_tokens"]
                    attempt.check_cancelled()
                    with self._lock:
                        self.audit.generation_requested_output_tokens += count
                        self.audit.generation_requested_prefill_tokens += len(ids)
                        self.audit.generation_requested_decode_steps += count - 1
                        self.audit.begin_transport()
                    try:
                        failure_stage = "transport"
                        result = self._execute(source, ids, count, attempt)
                    finally:
                        # Never label an audit-cleanup failure as transport.
                        transport_stage = failure_stage
                        failure_stage = None
                        with self._lock:
                            self.audit.finish_transport(attempt.transport_audit)
                        failure_stage = transport_stage
                    failure_stage = None
                    attempt.check_cancelled()
                    failure_stage = "accept_result"
                    self._validate_result(result, source, ids, count)
                    failure_stage = None
                except ProtocolError as error:
                    # Scope retirement can replace this error. Only label the
                    # same exception that actually escaped an instrumented call.
                    failure_error = error
                    raise
                if self._result_hook is not None:
                    self._result_hook(result)
                attempt.check_cancelled()
                text = tokenizer.decode(list(result.selected))
                if type(text) is not str or len(text) > _OUTPUT_BYTES or len(text.encode()) > _OUTPUT_BYTES:
                    raise ProtocolError("GKM decoded output exceeds its text limit")
                response = Response.text_response(model=self.default_model, text=text,
                                                   input_tokens=len(ids), output_tokens=count)
                for name, value in _response_contract_fields(body, max_output_tokens=count).items():
                    setattr(response, name, value)
                # EOS is a selected token, never an early stop in this contract.
                response.status = "incomplete"
                response.incomplete_details = {"reason": "max_output_tokens"}
                events = tuple(response_events(response, [text] if text else []))
                with self._lock:
                    self._check_open()
                    attempt.check_cancelled()
                    if response.store:
                        payload = response.model_dump_json().encode()
                        self.records[response.id] = payload
                        while len(self.records) > _RECORD_COUNT or sum(map(len, self.records.values())) > _RECORD_BYTES:
                            self.records.popitem(last=False)
                    attempt.response_id = response.id
                    self.audit.generation_completed_responses += 1
                    self.audit.generation_output_tokens += count
                    self.audit.generation_decode_output_tokens += count - 1
                    self.audit.generation_executed_decode_steps += count - 1
                    self.audit.generation_remote_prefill_tokens += len(ids)
                    self.audit.generation_remote_decode_steps += count - 1
                    snapshot = attempt.transport_audit or {}
                    phase_fields = ("generation_prefill_online_body_bytes", "generation_decode_online_body_bytes")
                    online_fields = tuple(name for name in _ROLE_FIELDS if ".online_" in name)
                    if (all(name in snapshot for name in (*phase_fields, *online_fields))
                            and sum(snapshot[name] for name in phase_fields)
                            == sum(snapshot[name] for name in online_fields)):
                        self.audit.generation_attribution_supported_responses += 1
                return events
        except BaseException as error:
            if (self.runtime_id == "compiled_gkm_v1"
                    and isinstance(error, ProtocolError) and error is failure_error
                    and failure_stage is not None):
                error.annotate_request_failure({"stage": failure_stage, "role": "client",
                                                "code": "gkm_stage_failed", "http_status": None})
            clear_failure_frames(error)
            raise
        finally:
            # No accepted logits/KV in the iterator, client cache, or error frame.
            result = tokenizer = source = body = None
            failure_error = None
            ids = ()
            attempt.body = None

    def events(self, body):
        from .responses import _prepared_admission, _prepared_prompt_request
        tx = _delivery_context.get()
        if type(tx) is _DeliveryTransaction and tx.owner is self:
            _authenticate_delivery(self, tx)
            attempt = tx.attempt
        else:
            attempt = self._reserve_attempt(body)
        try:
            return self._events_for_attempt(body, attempt)
        except BaseException as error:
            attempt._construction_failure = error
            try:
                attempt.close()
            except BaseException as cleanup:
                error.add_note(f"attempt construction cleanup retained owner: {type(cleanup).__name__}")
            raise

    def _events_for_attempt(self, body, attempt):
        from .responses import _prepared_admission, _prepared_prompt_request
        with _prepared_admission(_prepared_prompt_request.get()):
            from .prompt_input import (admit_body, bind_input, input_binding_scope, _input_binding,
                                       retain_source_preview)
            with self._lock:
                owned, admitted = admit_body(body, self._experiment_budget,
                    requests=getattr(self, "_token_input_requests", 0) + 1, experiment=self._declaration)
            if admitted is None:
                return self._admitted_events(owned, attempt=attempt)
            binding = _input_binding.get()
            if binding is None:
                binding = bind_input(self._declaration, self._declaration, admitted)
            with input_binding_scope(binding):
                from .response_execution import preflight_token_source
                preview = binding.source_preview
                if preview is None:
                    preview = preflight_token_source(self._declaration, (admitted,))
                if preview is not None:
                    preview[2]()
            with input_binding_scope(retain_source_preview(binding, preview)):
                return self._admitted_events(owned, attempt=attempt)

    def _reserve_attempt(self, body, *, busy_refusal=None):
        with self._lock:
            self._check_open()
            cleanup = getattr(self, "_compact_cleanup", None)
            if cleanup is not None and not cleanup.closed:
                raise ProtocolError("client has pending compact cleanup", 409)
            if self._active is not None:
                error = ProtocolError("GKM client already owns an exclusive request", 409)
                if busy_refusal is not None:
                    busy_refusal.append(error)
                raise error
            previous = getattr(self, "_drain_attempt", None)
        if previous is not None:
            previous._release_terminal_success()
        with self._lock:
            self._check_open()
            if self._active is not None or getattr(self, "_drain_attempt", None) is not previous:
                raise ProtocolError("GKM request success release identity changed", 409)
            cleanup = getattr(self, "_compact_cleanup", None)
            if cleanup is not None and not cleanup.closed:
                raise ProtocolError("client has pending compact cleanup", 409)
            if previous is not None:
                with previous._state_lock:
                    if not previous._readmission_released_locked():
                        raise ProtocolError("GKM request release is not committed for readmission", 409)
            attempt = _Attempt(self, body)
            # No constructor/callback under the original attempt state mutex.
            if previous is not None:
                with previous._state_lock:
                    self._check_open()
                    if (self._active is not None or self._drain_attempt is not previous
                            or not previous._readmission_released_locked()):
                        raise ProtocolError("GKM request release commit changed", 409)
                    self._active = attempt
                    self._drain_attempt = attempt  # previous retains the displaced root through unlock.
            else:
                self._check_open()
                if self._active is not None or self._drain_attempt is not None:
                    raise ProtocolError("GKM request release commit changed", 409)
                self._active = self._drain_attempt = attempt
        return attempt

    def _admitted_events(self, body, *, attempt=None):
        if attempt is None:
            attempt = self._reserve_attempt(body)
        with self._lock:
            if (type(attempt) is not _Attempt or attempt.owner is not self
                    or self._active is not attempt or attempt._admission_committed
                    or attempt.closed or attempt._retired):
                raise ProtocolError("request requires its original exclusive seat", 409)
            from .prompt_input import admit_body
            used = getattr(self, "_token_input_requests", 0)
            body, admitted_input = admit_body(body, self._experiment_budget, requests=used + 1,
                                              experiment=self._declaration)
            attempt.body = self._admit(body)
            attempt.streaming = attempt.body.get("stream", False)
            from .prompt_input import _input_binding
            attempt._input_binding = _input_binding.get()
            attempt._claim_prepared()
            if admitted_input is not None:
                self._token_input_requests = used + 1
            attempt._admission_committed = True
            attempt.cancellation.register(attempt)
        return attempt

    def _reserve_delivery(self, body, *, cancelled=None, handoff=None):
        tx = _DeliveryTransaction(self, body)
        busy_refusal = []
        with self._lock:
            self._check_open()
        self._register_delivery(tx, handoff)
        try:
            tx.initialize()
            tx.attempt = tx.context.run(self._reserve_attempt, body, busy_refusal=busy_refusal)
            from .prompt_input import admit_body
            tx.body, _ = tx.context.run(admit_body, body, self._experiment_budget,
                requests=getattr(self, "_token_input_requests", 0) + 1, experiment=self._declaration)
        except BaseException as error:
            from .planned_client import _WorkerOutcome, _resolve_owned
            tx.acquisition = _WorkerOutcome(error=error)
            # The first occupied-seat check can refuse creation without
            # acquiring an attempt. Present it without poisoning retirement.
            if not busy_refusal or error is not busy_refusal[0]:
                tx.history.append(tx.acquisition)
            if tx.attempt is not None:
                tx.attempt._construction_failure = error
            return _resolve_owned(tx.acquisition)
        return tx

    def _continue_delivery(self, tx):
        return _continue_delivery_transaction(self, tx, lambda: self.create(tx.body),
                                              accept=self._accept_decode_response)

    def _cancel_delivery(self, tx):
        _signal_delivery(self, tx)

    def _delivery_retired(self, tx):
        return _authenticate_delivery(self, tx).retired

    def _retire_delivery(self, tx):
        def cleanup():
            value = tx.value
            if isinstance(value, ResponseStream) and not tx.value_closed:
                value.close()
                if not value._closed:
                    raise ProtocolError("delivery stream retirement is pending", 409)
                tx.value_closed = True
            attempt = tx.attempt
            if attempt is not None:
                attempt.close()
                _, producer, completion, retired = self._lease_drain_snapshot(attempt)
                if producer is not None or not retired or not completion.is_set():
                    raise ProtocolError("delivery provider retirement is pending", 409)
            if isinstance(value, Response) and (not tx.accepted or tx.cancellation.event.is_set()) and not tx.aborted:
                self._abort_decode_response(value.id)
                tx.aborted = True
            # The authenticated attempt retired its own providers before its
            # completion proof. Do not drain fields a later request may own.
        _retire_delivery_transaction(self, tx, cleanup)

    def create(self, body):
        events = self.events(body)
        if events.streaming:
            # The deferred local-input adapter requires _LocalInputEvents. This
            # iterator is already an independently owned delegated attempt.
            return _adopt_delivery(self, ResponseStream(events))
        try:
            for event in events:
                if event.type in {"response.completed", "response.incomplete"}:
                    return _adopt_delivery(self, Response.from_dict(event.response))
        finally:
            events.close()
        raise ProtocolError("GKM response ended without a terminal event")

    def retrieve(self, response_id):
        with self._lock:
            self._check_open()
            return Response.from_dict(json.loads(self.records[response_id]))

    def cancel(self, response_id):
        # Identifiers only become observable after verification and retirement.
        # An accepted terminal response must never be relabeled as cancelled.
        return self.retrieve(response_id)

    def continuation_response(self, response_id):
        raise _unsupported("previous_response_id", "GKM does not retain continuation state")

    def evict_response(self, response_id):
        with self._lock:
            self.records.pop(response_id, None)

    def _accept_decode_response(self, response_id):
        pass  # Existing async resource delivery hook; no reusable decode state.

    def _abort_decode_response(self, response_id, *, primary=None):
        self.evict_response(response_id)

    def list_models(self):
        from pllm.protocols import OpenWeightVerifiableOutsourcing

        source = self._ensure_source()
        runtime = {
            "client_runtime": "compiled_gkm_v1", "privacy_mode": "gkm_public",
            "protocol": "gkm_i16_q11_ring64", "generation_policy": "fixed_length_greedy",
            "verification_window": "request_end", "streaming": "buffered_until_verified",
            "sharing": self._declaration.pipeline.components["linear"].params["sharing"],
            "kv_reuse": False, "kv": "full", "output_head": "full",
            "lookup_dtype": "original_float32", "eos_policy": "fixed_count",
            "numeric_profile": OpenWeightVerifiableOutsourcing.NUMERIC_PROFILE,
            "local_numeric_profile": OpenWeightVerifiableOutsourcing.LOCAL_NUMERIC_PROFILE,
            "checkpoint_digest": source.checkpoint_digest,
            "source_lock_digest": source.source_lock_digest,
            "tokenizer_digest": source.tokenizer_digest,
        }
        return {"object": "list", "data": [{"id": self.default_model, "object": "model",
                "owned_by": "client", "runtime": runtime,
                "context_length": source.source.manifest.context_length}]}

    def prepared_inventory_status(self, model):
        self._model(model)
        return {"status": "not-applicable", "capacity": 0, "available": 0,
                "reserved": 0, "burned": 0}

    def preprocess(self, model, count=0, *, stages=None):
        self._model(model)
        raise _unsupported("preprocess", "GKM has no preparation inventory")

    def prepare_response(self, model, input, max_output_tokens, *, instructions=None, store=True):
        self._model(model)
        raise _unsupported("prepare_response", "GKM admits material within each exclusive request; no preparation inventory")

    def prepared_rows_for_response(self, model, input, max_output_tokens, *, instructions=None, store=True):
        self._model(model)
        raise _unsupported("prepared_rows_for_response", "GKM has no preparation inventory")

    def _new_compact_cleanup_scope(self, attempt):
        from pllm.deployment.resources import reserve_cleanup_slot

        with self._lock:
            self._check_open()
            if type(attempt) is not _Attempt or self._active is not attempt or attempt.owner is not self or attempt.closed:
                raise ProtocolError("compact cleanup requires the active request seat", 409)
            previous = getattr(self, "_compact_cleanup", None)
            if previous is not None and not previous.closed:
                raise ProtocolError("client has pending compact cleanup", 409)
            scope = reserve_cleanup_slot()
            self._compact_cleanup = scope
            return scope

    def _retain_failed_request_reservation(self, attempt, reservation):
        from pllm.deployment.resources import _MemoryReservation

        with self._lock:
            # Handoff is allowed WHILE closing: close() waits for this active
            # producer first, then reads/drains the retained cleanup handle.
            if (type(attempt) is not _Attempt or attempt.owner is not self
                    or self._active is not attempt or attempt.closed):
                raise ProtocolError("failed cleanup requires the active request seat", 409)
            if type(reservation) is not _MemoryReservation or not reservation.pending_retirement:
                raise ProtocolError("failed cleanup requires actual retained admission", 409)
            previous = getattr(self, "_failed_request_cleanup", None)
            if previous is not None and previous is not reservation and previous.pending_retirement:
                raise ProtocolError("client already owns pending request cleanup", 409)
            # ONE handle for this exclusive seat; real root remains its admitted
            # module ledger token, not this client/callback/exception reference.
            self._failed_request_cleanup = reservation

    def _lease_drain_snapshot(self, attempt=None, *, seal=False):
        """Exact original attempt status, independent of its execution lock.

        Sealing precedes lease close so no new request can appear between capture
        and cancellation. The last attempt survives removal from _active.
        """
        if not isinstance(self, DelegatedClient):
            raise ProtocolError("lease drain requires the exact delegated client", 409)
        with self._lock:
            if seal:
                self._closing = True
            if attempt is None:
                attempt = self._active or getattr(self, "_drain_attempt", None)
            if attempt is not None and (type(attempt) is not _Attempt or attempt.owner is not self):
                raise ProtocolError("lease drain requires the original request attempt", 409)
        if attempt is None:
            return None, None, None, False
        with attempt._state_lock:
            captured, producer = attempt, attempt.running_thread
            terminal, completion = attempt._terminal_locked(), attempt._completion
        return (captured, producer, completion, True) if terminal else (captured, producer, None, False)

    def close(self):
        with _DelegatedExtent(self) as extent:
            extent.activate()
            self._close_owners()

    def _close_owners(self):
        from .planned_client import _WorkerOutcome, _capture_worker, _resolve_owned, _settle_owned
        primary = sys.exception()
        with self._lock:
            self._closing = True
        self._drain_deliveries_for_close()
        with self._lock:
            count = getattr(self, "_count_preparation", None)
            if count is not None:
                if count.state != "pending":
                    raise ProtocolError("token count preparation/cleanup is busy; retry close", 409)
                count.state = "draining"
            self._closing = True
            self._fss_failure_observer = None
            active = self._active
            if active is None and isinstance(self, DelegatedClient):
                previous = getattr(self, "_drain_attempt", None)
                if previous is not None and not previous._classified_terminal():
                    active = previous
        if active is not None:
            active.cancel()
        outcome = _WorkerOutcome()
        if count is not None:
            counted = _capture_worker(count.reservation.drain_failed)
            if counted.error is not None:
                with self._lock:
                    count.state = "pending"
            else:
                with self._lock:
                    self._count_preparation = None
            outcome = _settle_owned(outcome, secondary=(counted,))
        if active is not None:
            def close_active():
                active.close()  # Signal before waiting for actual execution drain.
                if active.running_thread == threading.get_ident():
                    return False  # Same-stack cancellation is not retirement.
                captured, producer, completion, retired = self._lease_drain_snapshot(active)
                if captured is not active or producer is not None or not retired or not completion.is_set():
                    raise ProtocolError("request provider retirement is pending", 409)
                return True
            closed = _capture_worker(close_active)
            outcome = _settle_owned(outcome, secondary=(closed,))
            if closed.error is not None or closed.value is False:
                # A failed active close is NOT permission to release dependents.
                if closed.error is None:
                    outcome = _settle_owned(outcome, secondary=(_WorkerOutcome(error=ProtocolError(
                        "request provider retirement is pending", 409)),))
                return _resolve_owned(outcome, primary=primary)
        with self._lock:
            previous = getattr(self, "_drain_attempt", None)
        if previous is not None:
            released = _capture_worker(previous._release_terminal_success, closing=True)
            outcome = _settle_owned(outcome, secondary=(released,))
            if outcome.error is not None:
                return _resolve_owned(outcome, primary=primary)
            with self._lock:
                with previous._state_lock:
                    if (self._drain_attempt is not previous or self._active is not None
                            or not previous._closing_released_locked()):
                        raise ProtocolError("request release is not committed for client close", 409)
        previous = None
        # Producer/attempt drained first. Never invoke native cleanup while
        # holding the client, attempt, admission or slot lock.
        providers = self._drain_request_providers()
        outcome = _settle_owned(outcome, secondary=(providers,))
        if outcome.error is not None:
            return _resolve_owned(outcome, primary=primary)
        dependent = _capture_worker(self._clear_owned_state)
        outcome = _settle_owned(outcome, secondary=(dependent,))
        if outcome.error is not None:
            return _resolve_owned(outcome, primary=primary)

    def _drain_request_providers(self):
        """Attempt independent native owners; return their complete carriers."""
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned
        with self._lock:
            failed, compact = self._failed_request_cleanup, self._compact_cleanup

        def retire_failed():
            if failed is not None and failed.pending_retirement:
                failed.drain_failed()
                if failed.pending_retirement:
                    raise ProtocolError("request native retirement is pending", 409)

        def retire_compact():
            if compact is not None and not compact.closed:
                compact.drain()
                if not compact.closed:
                    raise ProtocolError("request compact retirement is pending", 409)

        outcome = _WorkerOutcome()
        for call in (retire_failed, retire_compact):
            stage = _capture_worker(call)
            outcome = _settle_owned(outcome, secondary=(stage,))
        return outcome

    def _clear_owned_state(self):
        from .planned_client import _WorkerOutcome, _capture_worker, _resolve_owned, _settle_owned
        with self._lock:
            if getattr(self, "_count_preparation", None) is not None:
                return
            cleanup = getattr(self, "_compact_cleanup", None)
            if cleanup is not None and not cleanup.closed:
                return  # _Attempt retirement cannot erase failed cleanup custody.
            failed = getattr(self, "_failed_request_cleanup", None)
            if failed is not None and failed.pending_retirement:
                return
            self._compact_cleanup = None
            self._failed_request_cleanup = None
            scopes = tuple(self._tokenizer_scopes)
        outcome = _WorkerOutcome()
        for owner in scopes:
            stage = _capture_worker(owner.close)
            if stage.error is None:
                with self._lock:
                    self._tokenizer_scopes.discard(owner)
            outcome = _settle_owned(outcome, secondary=(stage,))
        if outcome.error is not None:
            return _resolve_owned(outcome, primary=sys.exception())
        with self._lock:
            self.records.clear()
            self._source = self._result_hook = None
            self._source_checked = False


__all__ = ["DelegatedClient"]
