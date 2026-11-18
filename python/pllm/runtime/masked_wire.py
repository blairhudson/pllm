"""Compiler-bound masked-wire regions with client conversion and opaque relay.

The trusted client issues fresh material; each authenticated worker imports only
its own party. This protocol does not move float conversion or attention out of
the client. Application-body counters include material and both relay legs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import hashlib
import json
import struct
import threading
import time
from typing import Any, Callable

import numpy as np

from pllm import _native

EXECUTOR = "remote_gated_block"
MAX_LANES = 256
MAX_FRAME = 1 << 20
_START = struct.Struct("!QHI")
_ARM_SCHEMA = "pllm.masked_wire_session.v1"


class _SlotDestination:
    """A fixed transfer cell, shared by evaluation and every cleanup attempt."""

    def __init__(self, value=None):
        self.value = value

    def adopt(self, outcome):
        if outcome.error is None:
            self.value = outcome.value


class _IssuedChunk:
    """Move this record, never separately alias a native client and its keys."""

    def __init__(self):
        self.client = None
        self.payloads = None
        self.cancelled = False


class _UnpublishedShutdownObservation:
    """One bounded inspection, with retryable custody/commit but no replay."""

    def __init__(self):
        self.started = False
        self.finished = False
        self.outcome = None
        self.interruption = None
        self.snapshots = [None, None]
        self.committed = False

    def observe(self, outcome):
        # Root the exact full carrier BEFORE snapshotting or history insertion.
        # The bounded inspector reports at most one available Future failure.
        if self.outcome is not None and self.outcome is not outcome:
            raise RuntimeError("owned future observation already has custody")
        self.outcome = outcome
        return outcome

    def commit_owned(self, slot):
        from .planned_client import _capture_worker, _settle_owned

        if self.committed:
            return True
        if not self.started:
            self.started = True
            try:
                captured = _capture_worker(_inspect_future_owned, slot, observation=self)
                if captured.error is not None:
                    self.interruption = captured
            finally:
                self.finished = True
        if not self.finished:
            return False
        for index, outcome in enumerate((self.outcome, self.interruption)):
            if outcome is None:
                continue
            snapshot = self.snapshots[index]
            if snapshot is None:
                snapshot = _settle_owned(outcome)
                self.snapshots[index] = snapshot
            # An append may commit and THEN raise. Its exact pre-rooted snapshot
            # is the witness on retry; neither append nor inspection is replayed.
            if not any(existing is snapshot for existing in slot.observations):
                slot.observations.append(snapshot)
            if not any(existing is snapshot for existing in slot.observations):
                return False
        self.committed = True
        return True


class _FutureSlot:
    """Rooted before launch; executor operands contain only its neutral ticket."""

    def __init__(self, destination):
        from .planned_client import _OwnedTicket

        self.ticket = _OwnedTicket()
        self.future = None
        self.submission_state = "not_submitted"
        self.destination = destination
        self.delivered = None
        self.ticket_delivered = None
        self.delivery_observed = False
        self.adoption_committed = False
        self.release_complete = False
        self.observations = []
        self.future_settled = False
        self.future_failure_observed = False
        self.bootstrap_exited = False
        self.unpublished_shutdown_observation = _UnpublishedShutdownObservation()

    def observe(self, outcome):
        from .planned_client import _settle_owned

        if outcome.error is not None:
            self.observations.append(_settle_owned(outcome))
        return outcome

    def settled(self):
        from .planned_client import _WorkerOutcome, _settle_owned

        if self.observations:
            return _settle_owned(self.observations[0], secondary=self.observations[1:])
        return _WorkerOutcome()


def _neutral_future_exception_data(future):
    """Outer role identifies inspection failure; inner role identifies DATA."""
    from .planned_client import _neutral_boundary_call, _neutral_identity, _neutral_method_call

    value = None
    try:
        value = _neutral_method_call(future, "exception", (), {})
        return _neutral_boundary_call(_neutral_identity, (value,), {})
    finally:
        future = value = None


def _neutral_future_completion_data(future):
    """Inspect neutral completion, never promote an exception-valued SUCCESS."""
    from .planned_client import _neutral_method_call

    value = None
    try:
        value = _neutral_method_call(future, "result", (), {})
        return value is None
    finally:
        future = value = None


def _slot_neutral_owned(slot, result, *, observation=None):
    from .planned_client import _WorkerOutcome

    observe = slot.observe if observation is None else observation.observe
    if result.role == "sanitizedOriginal":
        return observe(_WorkerOutcome(error=result.value))
    if result.role != "value":
        return observe(_WorkerOutcome(error=RuntimeError("owned neutral operation sanitation failed")))
    return _WorkerOutcome()


def _abort_slot_owned(slot, *, retirement_pass):
    from .planned_client import _WorkerOutcome, _capture_worker

    def abort():
        with slot.ticket._condition:
            if slot.ticket._aborted or slot.ticket._published or slot.ticket._retired:
                return _WorkerOutcome()
        outcome = slot.observe(_capture_worker(lambda: slot.ticket.abort()))
        if outcome.error is None:
            outcome.value = None
        return outcome
    return retirement_pass.attempt(slot, "abort", abort)


def _inspect_future_owned(slot, *, observation=None):
    """No blocking result wait and no inference from an adapter role alone."""
    from .planned_client import (
        _WorkerOutcome, _neutral_boundary_call, _neutral_method_call,
    )

    observe = slot.observe if observation is None else observation.observe
    if slot.future_settled:
        return True
    if slot.future is None:
        # Bootstrap shutdown is a separate unpublished-slot authority, never
        # evidence that an actual published Future completed.
        return False
    done = _neutral_boundary_call(_neutral_method_call, (slot.future, "done", (), {}), {})
    if _slot_neutral_owned(slot, done, observation=observation).error is not None:
        return False
    if done.value is not True:
        return False
    cancelled = _neutral_boundary_call(_neutral_method_call, (slot.future, "cancelled", (), {}), {})
    if _slot_neutral_owned(slot, cancelled, observation=observation).error is not None:
        return False
    if cancelled.value is True:
        if not slot.future_failure_observed:
            observe(_WorkerOutcome(error=RuntimeError("owned future cancelled before execution")))
            slot.future_failure_observed = True
        slot.future_settled = True
        return True
    inspected = _neutral_boundary_call(_neutral_future_exception_data, (slot.future,), {})
    if _slot_neutral_owned(slot, inspected, observation=observation).error is not None:
        return False
    actual = inspected.value
    if actual.role != "value":
        if not slot.future_failure_observed:
            _slot_neutral_owned(slot, actual, observation=observation)
            slot.future_failure_observed = True
        slot.future_settled = True
        return True
    completed = _neutral_boundary_call(_neutral_future_completion_data, (slot.future,), {})
    if _slot_neutral_owned(slot, completed, observation=observation).error is not None:
        return False
    if completed.value is not True:
        if not slot.future_failure_observed:
            observe(_WorkerOutcome(error=RuntimeError("owned bootstrap returned a non-neutral completion")))
            slot.future_failure_observed = True
    slot.future_settled = True
    return True


def _wait_slot_tick_owned(slot):
    from .planned_client import _capture_worker

    def wait():
        with slot.ticket._condition:
            slot.ticket._condition.wait(0.01)
    return slot.observe(_capture_worker(wait))


def _submit_future_owned(slot, executor, function, args, *, dispatch_lock, permitted, retirement_pass):
    from .planned_client import (
        _WorkerOutcome, _capture_worker, _neutral_boundary_call,
        _neutral_empty_context_method_call, _neutral_method_call,
    )

    try:
        slot.submission_state = "ambiguous"
        submitted = _neutral_boundary_call(_neutral_empty_context_method_call,
            (executor, "submit", (_neutral_method_call, slot.ticket, "driver", (), {}), {}), {})
        if submitted.role != "value":
            _slot_neutral_owned(slot, submitted)
            retirement_pass.observe(slot.settled())
            _abort_slot_owned(slot, retirement_pass=retirement_pass)
            return slot.settled()
        # Own the returned Future before any further classification/bookkeeping.
        slot.future = submitted.value
        if slot.future is None:
            slot.observe(_WorkerOutcome(error=RuntimeError("owned submission returned no future")))
            retirement_pass.observe(slot.settled())
            _abort_slot_owned(slot, retirement_pass=retirement_pass)
            return slot.settled()
        slot.submission_state = "known"
        while True:
            with slot.ticket._condition:
                started, retired = slot.ticket._started, slot.ticket._retired
            if started or retired:
                break
            if _inspect_future_owned(slot):
                break
            if slot.observations or _wait_slot_tick_owned(slot).error is not None:
                retirement_pass.observe(slot.settled())
                _abort_slot_owned(slot, retirement_pass=retirement_pass)
                return slot.settled()
        if slot.observations:
            retirement_pass.observe(slot.settled())
            _abort_slot_owned(slot, retirement_pass=retirement_pass)
            return slot.settled()
        def publish():
            with dispatch_lock:
                if not permitted():
                    return False
                return slot.ticket.publish(copy_context(), function, args)
        publication = slot.observe(_capture_worker(publish))
        retirement_pass.observe(publication)
        with slot.ticket._condition:
            published = slot.ticket._published
        if not published:
            if publication.error is None:
                slot.observe(_WorkerOutcome(error=RuntimeError("owned request publication was declined")))
            retirement_pass.observe(slot.settled())
            _abort_slot_owned(slot, retirement_pass=retirement_pass)
        return slot.settled()
    finally:
        executor = function = args = dispatch_lock = permitted = None


def _slot_shutdown_eligible(slot):
    with slot.ticket._condition:
        return slot.ticket._retired or (slot.ticket._aborted and not slot.ticket._published)


def _shutdown_slots_owned(executor, slots):
    from .planned_client import (
        _WorkerOutcome, _neutral_boundary_call, _neutral_empty_context_method_call,
    )

    result = _neutral_boundary_call(_neutral_empty_context_method_call,
        (executor, "shutdown", (), {"wait": True}), {})
    if result.role == "sanitizedOriginal":
        return _WorkerOutcome(error=result.value)
    if result.role != "value":
        return _WorkerOutcome(error=RuntimeError("owned executor shutdown sanitation failed"))
    for slot in slots:
        slot.bootstrap_exited = True
    return _WorkerOutcome()


def _adopt_future_owned(slot):
    from .planned_client import (
        _WorkerOutcome, _capture_worker, _neutral_boundary_call,
        _neutral_empty_context_method_call,
    )

    with slot.ticket._condition:
        published = slot.ticket._published
        retired = slot.ticket._retired
        aborted = slot.ticket._aborted
        claimed = slot.ticket._driver_claimed
        payload_free = slot.ticket._payload is None
    # Submission certainty, ticket retirement and even Future.done() cannot
    # authorize release of an unpublished bootstrap before executor shutdown.
    if not published and not slot.bootstrap_exited:
        return slot.settled(), False
    if slot.release_complete:
        return slot.settled(), True
    if published:
        # Shutdown is NOT a substitute for an actual published Future settling.
        while True:
            before = len(slot.observations)
            if _inspect_future_owned(slot):
                break
            if slot.bootstrap_exited:
                # No bootstrap remains to await. Keep the published slot rooted
                # unless actual Future settlement was independently observed.
                return slot.settled(), False
            if len(slot.observations) != before or _wait_slot_tick_owned(slot).error is not None:
                return slot.settled(), False
    else:
        # Observe available wrapper/cancellation/inspection failures BEFORE the
        # Future root is cleared. Observation cannot revoke shutdown's separate
        # unpublished-drain authority: a pending Future never starts a wait here.
        if not slot.unpublished_shutdown_observation.commit_owned(slot):
            return slot.settled(), False
        if not retired:
            # A retained Future may remain pending forever after a failed submit.
            # Authenticated shutdown, not that Future's state, owns this path.
            if not aborted or not payload_free:
                return slot.settled(), False
            if not claimed:
                # Shutdown proves there is no executor bootstrap left to race.
                # Drive ONLY the irreversibly aborted, never-published ticket.
                result = _neutral_boundary_call(_neutral_empty_context_method_call,
                    (slot.ticket, "driver", (), {}), {})
                if _slot_neutral_owned(slot, result).error is not None:
                    return slot.settled(), False
    while True:
        with slot.ticket._condition:
            retired = slot.ticket._retired
            if retired and slot.delivered is None:
                borrowed = slot.ticket._outcome
                if type(borrowed) is _WorkerOutcome:
                    slot.ticket_delivered = borrowed
                    slot.delivered = (borrowed.value if borrowed.error is None
                        and type(borrowed.value) is _WorkerOutcome else borrowed)
        if retired:
            break
        if slot.bootstrap_exited or _wait_slot_tick_owned(slot).error is not None:
            return slot.settled(), False
    if slot.delivered is None:
        slot.observe(_WorkerOutcome(error=RuntimeError("owned ticket has no deliverable outcome")))
        return slot.settled(), False
    if not slot.adoption_committed:
        if not slot.delivery_observed:
            slot.observe(slot.delivered)
            slot.delivery_observed = True
        adoption = slot.observe(_capture_worker(lambda: slot.destination.adopt(slot.delivered)))
        if adoption.error is not None:
            return slot.settled(), False
        slot.adoption_committed = True
        if slot.delivered.error is None:
            slot.delivered.value = None
        if slot.ticket_delivered.error is None:
            slot.ticket_delivered.value = None
    with slot.ticket._condition:
        consumed = slot.ticket._consumed
    if not consumed:
        released = slot.observe(_capture_worker(lambda: slot.ticket.take_outcome()))
        if released.error is None and type(released.value) is _WorkerOutcome:
            released.value.value = None
        released.value = None
    with slot.ticket._condition:
        # take_outcome claims consumption before clearing its reference. A
        # failed clear is recoverable only for the EXACT carrier borrowed above,
        # after destination adoption; never consume/adopt a replacement outcome.
        if (slot.adoption_committed and slot.ticket_delivered is not None
            and slot.ticket._retired and slot.ticket._consumed
            and slot.ticket._outcome is slot.ticket_delivered):
            slot.ticket._outcome = None
        consumed = slot.ticket._consumed and slot.ticket._outcome is None
    if consumed:
        slot.release_complete = True
        slot.future = None
        slot.ticket_delivered = None
        if slot.delivered.error is None:
            slot.delivered = None
    return slot.settled(), slot.release_complete


class _RetirementPass:
    """Invocation-local stage witnesses; keys retain owners until pass exit."""

    def __init__(self):
        self.attempted = {}
        self.outcomes = {}
        self.primary = None

    def observe(self, outcome):
        from .planned_client import _settle_owned

        if outcome.error is not None:
            snapshot = _settle_owned(outcome)
            self.outcomes[(outcome, "observed")] = snapshot
            if self.primary is None:
                self.primary = snapshot
        return outcome

    def attempt(self, owner, stage, invoke):
        from .planned_client import _WorkerOutcome, _capture_worker

        key = (id(owner), stage)
        if key in self.attempted:
            return self.outcomes[key]
        # Identity keys also support unhashable native owners. Strong values
        # prevent id reuse until this invocation-local pass is released.
        self.attempted[key] = owner
        self.outcomes[key] = _WorkerOutcome(error=ValueError("owned retirement stage is pending"))
        captured = _capture_worker(invoke)
        outcome = captured if captured.error is not None else captured.value
        if type(outcome) is not _WorkerOutcome:
            outcome = _WorkerOutcome()
        self.outcomes[key] = self.observe(outcome)
        return outcome

    def settle(self, outcome):
        from .planned_client import _settle_owned

        self.observe(outcome)
        if self.primary is None:
            return outcome
        return _settle_owned(self.primary, secondary=(outcome, *self.outcomes.values()))


def operation_digest(phase: str, step: dict[str, Any]) -> str:
    return hashlib.sha256(b"pllm.masked_wire_region.v1\0" + json.dumps(
        {"phase": phase, "step": step}, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


def validate_region(step: dict[str, Any], operations: dict[str, Any]) -> None:
    """Independently check the native region against the source graph."""
    if (step.get("executor") != EXECUTOR or step.get("operators") != ["silu", "multiply"]
        or len(step["operation_ids"]) != 2 or step.get("weight_ids") != []):
        raise ValueError("masked-wire region operators differ")
    silu, product = (operations[key] for key in step["operation_ids"])
    inputs = product["inputs"]
    if (len(inputs) != 2 or inputs.count(silu["id"]) != 1 or len(silu["inputs"]) != 1
        or silu["attributes"] != {} or product["attributes"] != {}
        or silu["output_shape"] != product["output_shape"]
        or step["input_ids"] != [silu["inputs"][0], next(x for x in inputs if x != silu["id"]) ]
        or step["outputs"] != [{"operation_id": product["id"],
            "output_shape": product["output_shape"], "stage_offset": 0,
            "stage_width": product["output_shape"][-1]}]
        or sum(silu["id"] in op["inputs"] for op in operations.values()) != 1):
        raise ValueError("masked-wire region dependencies or representation differ")


def _regions(schedule: dict[str, Any]) -> dict[str, tuple[int, int]]:
    result = {}
    for phase in ("prefill", "decode"):
        for step in schedule[phase]["steps"]:
            if step["executor"] == EXECUTOR:
                shape = step["outputs"][0]["output_shape"]
                result[operation_digest(phase, step)] = (shape[-1], int(np.prod(shape)))
    if not result or not schedule.get("nonlinear"):
        raise ValueError("masked-wire requires a compiled nonlinear schedule")
    return result


def _session_digest(schedule: str, ids: list[str] | tuple[str, str]) -> bytes:
    if (len(ids) != 2 or ids[0] == ids[1]
        or any(type(x) is not str or len(x) != 32
               or any(c not in "0123456789abcdef" for c in x) for x in ids)):
        raise ValueError("masked-wire requires two distinct worker-minted sessions")
    return hashlib.sha256(b"pllm.masked_wire_workers.v1\0" + bytes.fromhex(schedule)
        + bytes.fromhex(ids[0]) + bytes.fromhex(ids[1])).digest()


def encode_input(value: np.ndarray, *, gate: bool) -> np.ndarray:
    """Float32 -> signed Q24, explicit floor, public bounds, no saturation."""
    value = np.asarray(value)
    lower, upper = (-48, 48) if gate else (-128, 128)
    if (value.dtype != np.float32 or value.size == 0 or value.size > MAX_LANES
        or not np.all(np.isfinite(value)) or np.any(value < lower) or np.any(value > upper)):
        raise ValueError("masked-wire float32 input exceeds its public range")
    return np.floor(value.astype(np.float64) * (1 << 24)).astype("<i8")


def decode_output(value: bytes, size: int, shape: tuple[int, ...]) -> np.ndarray:
    if len(value) != size * 8:
        raise ValueError("masked-wire result size differs")
    return (np.frombuffer(value, dtype="<i8").astype(np.float32)
            / np.float32(1 << 12)).reshape(shape)


class WorkerRegions:
    """One pending party-local chunk; monotonic indices burn imported material."""

    def __init__(self, schedule: dict[str, Any], digest: str, party: int, max_new: int) -> None:
        self._init_inert()
        self._initialize(schedule, digest, party, max_new)

    @classmethod
    def _inert(cls):
        owner = cls.__new__(cls)
        owner._init_inert()
        return owner

    def _init_inert(self):
        self.digest = ""
        self.plan = b""
        self.layout = None
        self.material_encoding = "full"
        self.regions = {}
        self.limits = {}
        self.party_id = None
        self.session = None
        self.next_indices = {}
        self.pending = None
        self.pending_region = None
        self.closed = True

    def _initialize(self, schedule, digest, party, max_new):
        self.digest = digest
        self.plan = bytes.fromhex(digest)
        self.layout = schedule["nonlinear"]["layout"]
        self.material_encoding = schedule["nonlinear"].get("material_encoding", "full")
        self.regions = _regions(schedule)
        self.limits = {key: size * (max_new - 1 if key in {
            operation_digest("decode", s) for s in schedule["decode"]["steps"]
            if s["executor"] == EXECUTOR
        } else 1) for key, (_, size) in self.regions.items()}
        self.party_id = party
        self.session: bytes | None = None
        self.next_indices: dict[str, int] = {}
        self.pending = None
        self.pending_region: str | None = None
        self.closed = False

    def cancel(self) -> None:
        self.closed = True
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None
        if self.pending is None:
            self.pending_region = None

    @property
    def retired(self) -> bool:
        return self.closed and self.pending is None and self.pending_region is None

    def arm(self, own_id: str, document: dict[str, Any]) -> dict[str, str]:
        if (self.closed or self.session is not None or type(document) is not dict
            or set(document) != {"schema", "schedule_digest", "sessions"}
            or document["schema"] != _ARM_SCHEMA or document["schedule_digest"] != self.digest
            or type(document["sessions"]) is not list):
            raise ValueError("masked-wire session admission differs")
        session = _session_digest(self.digest, document["sessions"])
        if document["sessions"][self.party_id] != own_id:
            raise ValueError("masked-wire worker session is not its own")
        self.session = session
        return {"schema": _ARM_SCHEMA, "schedule_digest": self.digest, "session": session.hex()}

    def start(self, region: str, payload: bytes) -> bytes:
        if (self.closed or self.session is None or self.pending is not None
            or region not in self.regions or len(payload) < _START.size or len(payload) > MAX_FRAME):
            raise ValueError("masked-wire chunk admission differs")
        first, lanes, length = _START.unpack_from(payload)
        if (not 1 <= lanes <= MAX_LANES or first != self.next_indices.get(region, 0)
            or first + lanes > self.limits[region] or not 0 < length < len(payload) - _START.size):
            raise ValueError("masked-wire chunk is replayed or exceeds its tensor budget")
        self.next_indices[region] = first + lanes
        material = payload[_START.size:_START.size + length]
        self.pending = _native._MaskedWireParty(material, self.plan, self.session,
            bytes.fromhex(region), first, lanes, self.layout, self.party_id, self.material_encoding)
        self.pending_region = region
        return self.pending.start(payload[_START.size + length:])

    def advance(self, region: str, payload: bytes) -> bytes:
        if (self.closed or self.pending is None or self.pending_region != region
            or not 0 < len(payload) <= MAX_FRAME):
            raise ValueError("masked-wire peer frame has no pending region")
        done, frame = self.pending.advance(payload)
        if done:
            self.pending = None
            self.pending_region = None
        return bytes([done]) + frame


class ClientRegions:
    """Bounded trusted issuance; private values stay within client ownership."""

    def __init__(self, schedule: dict[str, Any], digest: str,
                 sessions: tuple[str, str], post: Callable[..., Any]) -> None:
        # Rollback may own this instance before any admission validation succeeds.
        self._state_lock = threading.Lock()
        self._retire_lock = threading.Lock()
        self._running = False
        self._cleanup_active = False
        self._cleanup_thread = None
        self._cleanup_lock_owned = False
        self._run_thread = None
        self._active_retirement_pass = None
        self._pool = None
        self._pool_shutdown_done = True
        self._pending_issue = None
        self._pending_send = None
        self._unused_chunk = None
        self._send_response = [None, None]
        self._finish_outcomes = []
        self._issue_thread = None
        self._send_threads = [None, None]
        self.closed = False
        self.current = None
        self.regions = _regions(schedule)
        self.plan = bytes.fromhex(digest)
        self.session = _session_digest(digest, sessions)
        self.layout = schedule["nonlinear"]["layout"]
        self.material_encoding = schedule["nonlinear"].get("material_encoding", "full")
        self.sessions = sessions
        self.post = post
        self.dispatch = schedule["nonlinear"].get("dispatch", "serial")
        if self.dispatch not in {"serial", "overlap"}:
            raise ValueError("masked-wire dispatch is unsupported")
        self.next_indices: dict[str, int] = {}
        self.stats = {"elements": 0, "chunks": 0, "party_key_bytes": 0, "peer_frame_bytes": 0,
                      "client_issuance_ns": 0, "client_issuance_cpu_ns": 0}
        for index, sid in enumerate(sessions):
            status, response = post(index, f"/v1/offset-reference/sessions/{sid}/nonlinear/arm",
                phase="setup", json={"schema": _ARM_SCHEMA, "schedule_digest": digest,
                                     "sessions": list(sessions)})
            if status != 200 or json.loads(response) != {
                "schema": _ARM_SCHEMA, "schedule_digest": digest, "session": self.session.hex(),
            }:
                raise ValueError("masked-wire worker did not acknowledge its compiled region")

    def cancel(self) -> None:
        # The running call owns native handles while their GIL-released methods
        # execute. Mark terminal now; that call drains/burns both chunks before
        # it returns. Cancellation must not mutably borrow an active PyO3 handle.
        with self._state_lock:
            self.closed = True

    @property
    def retired(self) -> bool:
        with self._state_lock:
            return (self.closed and not self._running and not self._cleanup_active and self.current is None
                    and self._unused_chunk is None and self._pending_issue is None
                    and self._pending_send is None and self._pool is None
                    and self._pool_shutdown_done and not self._cleanup_lock_owned
                    and all(value is None for value in self._send_response))

    @property
    def owns_current_thread(self) -> bool:
        with self._state_lock:
            thread = threading.get_ident()
            return (thread == self._run_thread or thread == self._cleanup_thread or thread == self._issue_thread
                    or thread in self._send_threads)

    def retire(self) -> None:
        from .planned_client import _resolve_owned

        self.cancel()
        with self._state_lock:
            own = threading.get_ident() in (self._run_thread, self._cleanup_thread, self._issue_thread)
            own = own or threading.get_ident() in self._send_threads
            retirement_pass = self._active_retirement_pass if own else None
        retirement_pass = retirement_pass or _RetirementPass()
        _resolve_owned(self._retire_owned(retirement_pass=retirement_pass))

    def _retire_owned(self, *, retirement_pass):
        from .planned_client import _capture_worker

        captured = _capture_worker(lambda: self._retire_body_owned(retirement_pass=retirement_pass))
        return retirement_pass.settle(captured if captured.error is not None else captured.value)

    def _retire_body_owned(self, *, retirement_pass):
        from .planned_client import _capture_worker

        def claim():
            with self._state_lock:
                self.closed = True
                thread = threading.get_ident()
                if (self._running or self._cleanup_active or thread == self._issue_thread
                    or thread in self._send_threads):
                    raise ValueError("masked-wire retirement is pending")
                if not self._retire_lock.acquire(blocking=False):
                    raise ValueError("masked-wire retirement is pending")
                self._cleanup_lock_owned = True
                self._cleanup_active = True
                self._cleanup_thread = thread
        claimed = retirement_pass.observe(_capture_worker(claim))
        if claimed.error is not None:
            return retirement_pass.settle(claimed)
        return self._cleanup_captured_owned(retirement_pass=retirement_pass)

    def _cleanup_captured_owned(self, *, retirement_pass):
        from .planned_client import _capture_worker, _settle_owned

        self._active_retirement_pass = retirement_pass
        def orchestrate():
            from .planned_client import _WorkerOutcome

            outcome = self._cleanup_owned(retirement_pass=retirement_pass)
            retirement_pass.observe(outcome)
            if outcome.error is not None:
                def remember():
                    self._finish_outcomes.append(outcome)
                    return _WorkerOutcome()
                retirement_pass.attempt(self, "cleanup_history", remember)
            return outcome
        captured = _capture_worker(orchestrate)
        outcome = captured if captured.error is not None else captured.value
        observed = _capture_worker(lambda: retirement_pass.observe(outcome))
        def release():
            with self._state_lock:
                if self._cleanup_lock_owned:
                    self._retire_lock.release()
                    self._cleanup_lock_owned = False
                self._active_retirement_pass = None
                self._cleanup_active = False
                self._cleanup_thread = None
        released = _capture_worker(release)
        # Capture whole orchestration, including outcome/history bookkeeping;
        # release failure leaves the ownership flags at their actual commit.
        return retirement_pass.settle(_settle_owned(outcome, secondary=(observed, released)))

    def _drain_slot_owned(self, name):
        slot = getattr(self, name)
        outcome, released = _adopt_future_owned(slot)
        if released:
            if name == "_pending_issue":
                self._unused_chunk = slot.destination.value
            elif slot.destination.value is not None:
                self._send_response[0] = slot.destination.value
            slot.destination.value = None
            setattr(self, name, None)
        return outcome

    def _cleanup_owned(self, *, retirement_pass):
        from .planned_client import _WorkerOutcome, _capture_worker

        def drain_eligible():
            for name in ("_pending_send", "_pending_issue"):
                slot = getattr(self, name)
                if slot is None:
                    continue
                with slot.ticket._condition:
                    published = slot.ticket._published
                if not published and not slot.bootstrap_exited:
                    _abort_slot_owned(slot, retirement_pass=retirement_pass)
                    continue
                retirement_pass.attempt(slot, "adopt", lambda name=name: self._drain_slot_owned(name))

        drain_eligible()
        slots = [slot for slot in (self._pending_send, self._pending_issue) if slot is not None]
        if self._pool is not None and all(_slot_shutdown_eligible(slot) for slot in slots):
            pool = self._pool
            def shutdown():
                outcome = _shutdown_slots_owned(pool, slots)
                if outcome.error is None:
                    self._pool_shutdown_done = True
                    self._pool = None
                return outcome
            retirement_pass.attempt(pool, "shutdown", shutdown)
        # Ambiguous/unpublished bootstraps become adoptable only after shutdown.
        # Previously failed adoption stages remain once-per-pass, including here.
        drain_eligible()
        if self._pending_send is None and self._pending_issue is None:
            for name in ("current", "_unused_chunk"):
                chunk = getattr(self, name)
                if chunk is None:
                    continue
                def cancel(chunk=chunk, name=name):
                    if chunk.client is not None and not chunk.cancelled:
                        outcome = _capture_worker(lambda: chunk.client.cancel())
                        if outcome.error is not None:
                            return outcome
                        chunk.cancelled = True
                        chunk.client = None
                    chunk.payloads = None
                    setattr(self, name, None)
                    return _WorkerOutcome()
                retirement_pass.attempt(chunk, "cancel", cancel)
            self._send_response[:] = [None, None]
        with self._state_lock:
            clear = (self.current is None and self._unused_chunk is None
                and self._pending_issue is None and self._pending_send is None
                and self._pool is None and self._pool_shutdown_done
                and all(value is None for value in self._send_response))
        return retirement_pass.settle(_WorkerOutcome() if clear else
            _WorkerOutcome(error=ValueError("masked-wire retirement is pending")))

    def _issue(self, region: str, first: int, lanes: int, chunk):
        if self.closed:
            raise ValueError("masked-wire issuance cancelled")
        started, cpu = time.perf_counter_ns(), time.thread_time_ns()
        with self._state_lock:
            self._issue_thread = threading.get_ident()
        try:
            issued = _native._masked_wire_issue(self.plan, self.session,
                bytes.fromhex(region), first, lanes, self.layout, self.material_encoding)
            chunk.client = issued[0]
            chunk.payloads = issued[1:]
            return chunk
        finally:
            # Process CPU would also count concurrent HTTP work. Issuance runs
            # on this thread, including its GIL-released native call.
            with self._state_lock:
                self._issue_thread = None
                self.stats["client_issuance_ns"] += time.perf_counter_ns() - started
                self.stats["client_issuance_cpu_ns"] += time.thread_time_ns() - cpu

    def _pair(self, pool, region: str, action: str, payloads: tuple[bytes, bytes], *, retirement_pass):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        if pool is None:
            values = []
            for index, body in enumerate(payloads):
                outcome = retirement_pass.observe(_capture_worker(self._send, index, region, action, body))
                if outcome.error is not None:
                    return outcome
                values.append(outcome.value)
            self._send_response[:] = [None, None]
            return _WorkerOutcome(value=values)
        # One thread issues the next chunk, one sends to worker A, and the
        # calling thread sends to B. Never have two requests to the same worker.
        self._pending_send = _FutureSlot(_SlotDestination())
        submitted = retirement_pass.observe(_submit_future_owned(self._pending_send, pool,
            self._send, (0, region, action, payloads[0]), dispatch_lock=self._state_lock,
            permitted=lambda: not self.closed, retirement_pass=retirement_pass))
        if submitted.error is not None:
            return submitted
        right = retirement_pass.observe(_capture_worker(self._send, 1, region, action, payloads[1]))
        slot = self._pending_send
        left = retirement_pass.attempt(slot, "adopt", lambda: self._drain_slot_owned("_pending_send"))
        if self._pending_send is not None and left.error is None:
            left = retirement_pass.observe(_WorkerOutcome(error=ValueError("masked-wire send adoption is pending")))
        if right.error is not None or left.error is not None:
            self.cancel()
            return retirement_pass.settle(_settle_owned(right, secondary=(left,)))
        values = [self._send_response[0], right.value]
        self._send_response[:] = [None, None]
        return _WorkerOutcome(value=values)

    def _send(self, index: int, region: str, action: str, payload: bytes) -> bytes:
        with self._state_lock:
            if self.closed:
                raise ValueError("masked-wire session is terminal")
            self._send_threads[index] = threading.get_ident()
        try:
            sid = self.sessions[index]
            status, response = self.post(index,
                f"/v1/offset-reference/sessions/{sid}/nonlinear/{region}/{action}",
                phase="online", content=payload, limit=MAX_FRAME)
            self._send_response[index] = response
            if status != 200:
                raise ValueError("masked-wire worker declined its committed frame")
            return response
        finally:
            with self._state_lock:
                self._send_threads[index] = None

    def run(self, phase: str, step: dict[str, Any], gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        from .planned_client import _resolve_owned

        return _resolve_owned(self._run_owned(phase, step, gate, up,
            retirement_pass=_RetirementPass()))

    def _admit_run(self, phase, step, gate, up):

        region = operation_digest(phase, step)
        gate, up = np.asarray(gate), np.asarray(up)
        if (self.closed or region not in self.regions or gate.shape != up.shape or gate.ndim not in (2, 3)
            or gate.dtype != np.float32 or up.dtype != np.float32 or gate.size == 0
            or gate.shape[-1] != self.regions[region][0] or gate.size > self.regions[region][1]):
            raise ValueError("masked-wire tensor differs from the compiled region")
        with self._state_lock:
            if (self.closed or self._running or self._cleanup_active or self._pool is not None
                or self.current is not None or self._unused_chunk is not None
                or self._pending_issue is not None or self._pending_send is not None
                or not self._pool_shutdown_done or self._cleanup_lock_owned
                or any(value is not None for value in self._send_response)):
                raise ValueError("masked-wire session is terminal or already executing")
            self._running = True
            self._run_thread = threading.get_ident()
        return region, gate, up

    def _run_owned(self, phase, step, gate, up, *, retirement_pass):
        from .planned_client import _capture_worker

        captured = _capture_worker(lambda: self._run_body_owned(phase, step, gate, up,
            retirement_pass=retirement_pass))
        return retirement_pass.settle(captured if captured.error is not None else captured.value)

    def _run_body_owned(self, phase, step, gate, up, *, retirement_pass):
        from .planned_client import _WorkerOutcome, _capture_worker

        admitted = retirement_pass.observe(_capture_worker(self._admit_run, phase, step, gate, up))
        if admitted.error is not None:
            return retirement_pass.settle(admitted)
        self._active_retirement_pass = retirement_pass
        captured = _capture_worker(self._evaluate_owned, *admitted.value,
                                   retirement_pass=retirement_pass)
        outcome = retirement_pass.observe(captured if captured.error is not None else captured.value)
        if outcome.error is not None:
            retirement_pass.observe(_capture_worker(self.cancel))
        with self._state_lock:
            self._running = False
            self._run_thread = None
            self._cleanup_active = True
            self._cleanup_thread = threading.get_ident()
            claimed = self._retire_lock.acquire(blocking=False)
            if claimed:
                self._cleanup_lock_owned = True
        if not claimed:
            # Atomic admission makes this unreachable for ordinary callers.
            with self._state_lock:
                self.closed = True
                self._cleanup_active = False
                self._cleanup_thread = None
            return retirement_pass.settle(_WorkerOutcome(error=ValueError(
                "masked-wire retirement is pending")))
        self._cleanup_captured_owned(retirement_pass=retirement_pass)
        settled = retirement_pass.settle(outcome)
        # Cleanup errors settle before success can be published. Cancellation
        # and successful publication share this final, non-waiting state fence.
        with self._state_lock:
            cancelled = self.closed and settled.error is None
        if cancelled:
            return retirement_pass.settle(_WorkerOutcome(error=ValueError(
                "masked-wire session cancelled before result publication")))
        return settled

    def _evaluate_owned(self, region, gate, up, *, retirement_pass):
        from .planned_client import _WorkerOutcome, _capture_worker

        try:
            result = np.empty(gate.size, dtype=np.float32)
            gates, ups = gate.reshape(-1), up.reshape(-1)
            if self.dispatch == "overlap":
                self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pllm-nonlinear")
                self._pool_shutdown_done = False
            for offset in range(0, gate.size, MAX_LANES):
                lanes = min(MAX_LANES, gate.size - offset)
                g = encode_input(gates[offset:offset + lanes], gate=True)
                u = encode_input(ups[offset:offset + lanes], gate=False)
                if self._pending_issue is None:
                    first = self.next_indices.get(region, 0)
                    self.next_indices[region] = first + lanes
                    self.current = _IssuedChunk()
                    self._issue(region, first, lanes, self.current)
                else:
                    first = self.next_indices[region] - lanes
                    slot = self._pending_issue
                    issued = retirement_pass.attempt(slot, "adopt", lambda:
                        self._drain_slot_owned("_pending_issue"))
                    if issued.error is not None:
                        return issued
                    if self._pending_issue is not None:
                        raise ValueError("masked-wire issuance adoption is pending")
                    self.current = self._unused_chunk
                    self._unused_chunk = None
                left, right = self.current.payloads
                if self.closed:
                    raise ValueError("masked-wire session cancelled during issuance")
                next_lanes = min(MAX_LANES, gate.size - offset - lanes)
                if self._pool is not None and next_lanes:
                    # Reserve once, before issuance. A failure burns this range;
                    # it is never resubmitted or exported to another session.
                    next_first = self.next_indices[region]
                    self.next_indices[region] = next_first + next_lanes
                    next_chunk = _IssuedChunk()
                    self._pending_issue = _FutureSlot(_SlotDestination(next_chunk))
                    submitted = retirement_pass.observe(_submit_future_owned(self._pending_issue,
                        self._pool, self._issue, (region, next_first, next_lanes, next_chunk),
                        dispatch_lock=self._state_lock, permitted=lambda: not self.closed,
                        retirement_pass=retirement_pass))
                    if submitted.error is not None:
                        return submitted
                masked = self.current.client.encode(g.tobytes(), u.tobytes())
                paired = self._pair(self._pool, region, "start", tuple(
                    _START.pack(first, lanes, len(key)) + key + masked for key in (left, right)),
                    retirement_pass=retirement_pass)
                if paired.error is not None:
                    return paired
                frames = paired.value
                self.stats["party_key_bytes"] += len(left) + len(right)
                for _ in range(8 if self.layout == "fused" else 11):
                    self.stats["peer_frame_bytes"] += sum(map(len, frames))
                    paired = self._pair(self._pool, region, "advance", (frames[1], frames[0]),
                                        retirement_pass=retirement_pass)
                    if paired.error is not None:
                        return paired
                    returned = paired.value
                    if (any(not body or body[0] not in (0, 1) for body in returned)
                        or returned[0][0] != returned[1][0]):
                        raise ValueError("masked-wire workers disagree on their phase")
                    frames = [body[1:] for body in returned]
                    if returned[0][0]:
                        decoded = self.current.client.decode(*frames)
                        self.current.client = None
                        self.current.payloads = None
                        self.current = None
                        result[offset:offset + lanes] = decode_output(decoded, lanes, (lanes,))
                        break
                else:
                    raise ValueError("masked-wire workers exceeded their phase bound")
                self.stats["elements"] += lanes
                self.stats["chunks"] += 1
            if self.closed:
                raise ValueError("masked-wire session cancelled during evaluation")
            return _WorkerOutcome(value=result.reshape(gate.shape))
        except BaseException as error:
            return _WorkerOutcome(error=error)
