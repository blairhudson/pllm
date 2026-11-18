"""Bounded same-client scopes; online execution and Preparation never overlap.

Scopes reserve a seat before private prefix lookup. Only ready scopes enter the
FIFO: a prefix waiter cannot block the producer it is waiting for. Shutdown wakes
queued callers without releasing the still-running caller's seat.
"""
from __future__ import annotations

from collections import deque
from contextvars import ContextVar, copy_context
import threading
import types


class PreparedQueueClosed(RuntimeError):
    pass


class PreparedCancellation:
    """Cross-thread cancellation reaches a waiter before a response ID exists."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._attempts: set[OwnedPreparedAttempt] = set()

    def register(self, attempt) -> None:
        with self._lock:
            self._attempts.add(attempt)
            cancelled = self.event.is_set()
        if cancelled:
            attempt.cancel()

    def unregister(self, attempt) -> None:
        with self._lock:
            self._attempts.discard(attempt)

    def cancel(self) -> None:
        self.event.set()
        with self._lock:
            attempts = tuple(self._attempts)
        for attempt in attempts:
            attempt.cancel()


prepared_cancellation: ContextVar[PreparedCancellation | None] = ContextVar(
    "pllm_prepared_cancellation", default=None)
prepared_attempt: ContextVar[OwnedPreparedAttempt | None] = ContextVar(
    "pllm_prepared_attempt", default=None)


_CONTEXT_MISSING = object()
_SOURCE_END = object()


class _PreparedCallClaim:
    """One saved-Context entry; retained until revocation is confirmed."""

    def __init__(self, attempt):
        self.attempt = attempt
        self.thread = None
        self.entered = False
        self.active = False
        self.selected = None
        self.carriers = []
        self.dispatches = []
        self.arming = None
        self.body = None
        self.source_action = None
        self.settlements = []
        self.remember_outcomes = []
        self.settlement_pending = False
        self.context_entry = None
        self.outer_revocation = None
        self.is_source_action = False
        self.delivered = False
        self.history_only = False
        self.finalization = None
        self.uncertain = False
        self.trampoline_started = False
        self.revoked = False


class _PreparedDispatch:
    def __init__(self, claim, operation):
        self.claim = claim
        self.operation = operation


class _AttemptContextReset:
    """Durable token owner; cleanup invokes this in the original saved Context."""

    def __init__(self, attempt, previous, token=None, installed=False,
                 reset_done=False):
        self.attempt = attempt
        self.previous = previous
        self.token = token
        self.installed = installed
        self._install_armed = False
        self.reset_done = reset_done

    def _check_context(self):
        # Thread check is only a misuse guard. Actual Context is supplied by
        # OwnedPreparedAttempt._call -> self.context.run, not authenticated here.
        if self.attempt._context_thread != threading.get_ident():
            raise RuntimeError("prepared context reset outside saved context")

    def install(self):
        self._check_context()
        self.previous = prepared_attempt.get(_CONTEXT_MISSING)
        if self.previous is self.attempt:
            raise RuntimeError("prepared attempt context already installed")
        # Arm before native mutation: interruption can occur after set changes
        # the binding but before token storage or the installed acknowledgement.
        self._install_armed = True
        self.token = prepared_attempt.set(self.attempt)
        self.installed = True

    def retired(self):
        return self.reset_done

    def close(self):
        self._check_context()
        if not (self.attempt._source_ended and self.attempt._source_notified):
            raise RuntimeError("prepared context reset before source notification")
        if self.retired():
            return
        if not self._install_armed:
            self.reset_done = True
            return
        if self.token is None:
            # A lost token is not authority to manufacture a replacement set or
            # reset. Only observation of the recorded prior binding can retire
            # an armed installation whose token was never durably stored.
            if prepared_attempt.get(_CONTEXT_MISSING) is self.previous:
                self.reset_done = True
                return
            raise self.attempt._pending_error
        try:
            prepared_attempt.reset(self.token)
        finally:
            # Reset can restore the binding and still report failure. Acknowledge
            # physical restoration without swallowing that failure's carrier.
            current = prepared_attempt.get(_CONTEXT_MISSING)
            if current is self.previous:
                self.reset_done = True
        if not self.reset_done:
            raise self.attempt._pending_error


class OwnedPreparedAttempt:
    """One generator, tokenizer context, queue seat and temporary prefix claim."""

    def __init__(self, client, body) -> None:
        self.client = client
        self.context = copy_context()
        self.lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._done = threading.Event()
        self.cancelled = threading.Event()
        self.cancellation = prepared_cancellation.get() or PreparedCancellation()
        self.scope: PreparedScope | None = None
        self.prefix = None
        # Source writer sets this ONLY immediately after this producer's own
        # successful publish return; joined/cache/computed results are not proof.
        self.published = False
        self._prefix_finished = False
        self._prefix_failed = False
        self._prefix_cancel_notified = False
        self.closed = False
        self.source = None
        # Queue-local, pre-SOURCE_DONE close obligation. Never put this behind
        # helper.close's source-done prerequisite: doing so would deadlock it.
        self._client_source = None
        self._outer_source_ended = False
        self._client_source_ended = False
        self._cleanup = None
        self._iteration_stopped = False
        self._source_ended = False
        self._source_outcome = None
        self._source_actions = []
        self._source_primary = None
        self._source_settlements = []
        self._source_observations = []
        self._source_aggregation_pending = False
        self._source_notified = False
        self._sealed = False
        self._close_started = False
        self._explicit_close = False
        self._busy = False
        self._deferred_close = False
        self._registered = False
        self._scope_closed = False
        self._done_notified = False
        self._context_thread = None
        self._call_claim = None
        self._call_history = []
        self._carriers = []
        self._context_reset = _AttemptContextReset(self, _CONTEXT_MISSING)
        self._history = None
        self._pass_outcome = None
        self._pass_contributors = []
        self._pass_claims = []
        self._pass_bookkeeping = []
        self._remember_outcomes = []
        self._bookkeeping_pending = False
        self._delivery = None
        self._deliveries = []
        self._source_delivered = False
        self._retirement_ready = False
        self._source_ack = None
        self._seal_ack = None
        self._helper_witness = None
        self._prefix_witness = None
        self._scope_ack = None
        self._pending_error = RuntimeError("prepared attempt retirement pending")
        self._integration_error = RuntimeError("prepared client cleanup integration pending")
        # Serialize publication THROUGH initialization. Never call client code
        # while holding the registry lock: shutdown takes the same owner gate.
        with self.lock:
            with client._prepared_attempt_lock:
                if client._closing:
                    raise PreparedQueueClosed("prepared client closed")
                client._prepared_attempts.add(self)
            self._busy = True
            try:
                self._begin_pass()
                outcome = self._call(lambda: self._initialize(body))
                if outcome.error is not None:
                    # Initialization is not a native source action. Its original
                    # body failure is a fallback only while no action exists.
                    claim = self._call_history[-1]
                    if (not self._source_actions and claim.body is not None
                            and claim.body.error is not None):
                        self._source_primary = claim.body
                    self._stop_source()
                    self._close_source()
                    self._retire()
                    self._finish_pass(initial=True)
                elif self._deferred_close:
                    self._close_source()
                    self._retire()
                    self._finish_pass(initial=True)
            finally:
                self._busy = False

    def _initialize(self, body):
        # Required CLOSED client API; deliberately no generator fallback.
        self._dispatch_cleanup_current(self._call_claim, 'initial')
        if self.cleanup is None:
            raise self._integration_error
        self._registered = True
        self.cancellation.register(self)
        self.scope = self.client._prepared_queue.admit(retain_until_close=True)
        self.source = self._events(body)
        if type(self.source) is not types.GeneratorType:
            raise TypeError("prepared execution source must be exact generator")

    @property
    def cleanup(self):
        return self._cleanup

    def bind_cleanup(self, handle, dispatch) -> None:
        from .client import _PreparedAttemptCleanup

        with self.lock:
            self._authenticate_dispatch(dispatch, 'initial')
            if (type(handle) is not _PreparedAttemptCleanup
                    or handle._attempt is not self or handle._client is not self.client
                    or self._cleanup is not None):
                raise RuntimeError("invalid prepared cleanup association")
            self._cleanup = handle

    def _remember(self, carrier) -> None:
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        self._carriers.append(carrier)
        self._pass_contributors.append(carrier)
        # Originals, failed merges and bookkeeping attempts remain separate.
        # Derived views never replace custody of a full carrier.
        current = _capture_worker(_settle_owned, _WorkerOutcome(),
                                  secondary=tuple(self._pass_contributors))
        self._remember_outcomes.append(current)
        self._pass_bookkeeping.append(current)
        history = _capture_worker(_settle_owned, _WorkerOutcome(),
                                  secondary=tuple(self._carriers))
        self._remember_outcomes.append(history)
        for result in (current, history):
            if result.error is not None:
                self._carriers.append(result)
                self._pass_contributors.append(result)
        self._bookkeeping_pending = current.error is not None or history.error is not None
        if current.error is None:
            self._pass_outcome = current.value
        if history.error is None:
            self._history = history.value

    def _begin_pass(self):
        from .planned_client import _WorkerOutcome

        self._pass_outcome = _WorkerOutcome()
        self._pass_contributors = []
        self._pass_claims = []
        self._pass_bookkeeping = []
        self._retirement_ready = False

    def _aggregate_source(self):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        primary = self._source_primary
        if primary is None:
            primary = self._source_actions[0] if self._source_actions else _WorkerOutcome()
        merged = _capture_worker(_settle_owned, primary,
                                 secondary=tuple(self._source_actions))
        self._source_settlements.append(merged)
        self._source_aggregation_pending = merged.error is not None
        if merged.error is None:
            self._source_outcome = merged.value
        else:
            recorded = _capture_worker(self._remember, merged)
            self._remember_outcomes.append(recorded)
            if recorded.error is not None:
                self._bookkeeping_pending = True
                self._carriers.append(recorded)
                self._pass_contributors.append(recorded)

    def _stop_source(self) -> None:
        self._iteration_stopped = True
        # Native predicates refresh before any aggregation/bookkeeping.
        self._refresh_source_termination()
        self._aggregate_source()

    def _refresh_source_termination(self):
        from .planned_client import _capture_worker

        # Authenticate each native generator independently. Outer exhaustion can
        # leave its actual client delegate suspended after a failed close.
        observation = dict(outer=None, client=None, bookkeeping=[])
        self._source_observations.append(observation)
        self._outer_source_ended = False
        self._client_source_ended = False
        self._source_ended = False
        outer = _capture_worker(lambda: self.source is None or (
            type(self.source) is types.GeneratorType and self.source.gi_frame is None))
        observation['outer'] = outer
        inner = _capture_worker(lambda: self._client_source is None or (
            type(self._client_source) is types.GeneratorType
            and self._client_source.gi_frame is None))
        observation['client'] = inner
        self._outer_source_ended = outer.error is None and outer.value is True
        self._client_source_ended = inner.error is None and inner.value is True
        self._source_ended = self._outer_source_ended and self._client_source_ended
        for original in (outer, inner):
            recorded = _capture_worker(self._remember, original)
            observation['bookkeeping'].append(recorded)
            if recorded.error is not None:
                self._bookkeeping_pending = True
                self._carriers.append(recorded)
                self._pass_contributors.append(recorded)

    def _arm_call(self, claim):
        if self._call_claim is not claim or claim.active or claim.entered:
            raise self._pending_error
        claim.thread = threading.get_ident()
        claim.entered = True
        claim.active = True
        self._context_thread = claim.thread

    def _revoke_call(self, claim):
        # Keep displaced references alive in the rooted record, outside registry
        # locks. An interrupted revocation leaves the record blocking all entry.
        claim.selected = None
        claim.active = False
        self._context_thread = None
        claim.thread = None
        claim.revoked = True

    def _in_saved_context(self, claim, callback):
        from .planned_client import _capture_worker

        claim.trampoline_started = True
        try:
            armed = _capture_worker(self._arm_call, claim)
            claim.arming = armed
            claim.carriers.append(armed)
            if armed.error is None:
                claim.body = _capture_worker(callback)
                if claim.is_source_action:
                    claim.source_action = claim.body
                    self._source_actions.append(claim.source_action)
                    if len(self._source_actions) == 1:
                        # An initialization fallback is no longer a source
                        # primary once an actual native action exists.
                        self._source_primary = None
                    self._source_aggregation_pending = True
                    if (claim.source_action.error is not None
                            and self._source_primary is None):
                        self._source_primary = claim.source_action
                claim.carriers.append(claim.body)
        finally:
            finalized = _capture_worker(self._revoke_call, claim)
            claim.finalization = finalized
            claim.carriers.append(finalized)

    def _settle_claim(self, claim):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        body = claim.body if claim.body is not None else _WorkerOutcome()
        merged = _capture_worker(
            _settle_owned, body,
            secondary=tuple(claim.carriers) + tuple(claim.settlements)
            + tuple(claim.remember_outcomes))
        claim.settlements.append(merged)
        claim.settlement_pending = merged.error is not None
        outcome = merged.value if merged.error is None else merged
        remembered = _capture_worker(
            self._remember, _WorkerOutcome() if (claim.delivered or claim.history_only)
            and merged.error is None
            else outcome)
        claim.remember_outcomes.append(remembered)
        if remembered.error is not None:
            claim.settlement_pending = True
            self._carriers.append(remembered)
            self._pass_contributors.append(remembered)
            return remembered
        return outcome

    def _call(self, callback, *, source_action=False):
        from .planned_client import _capture_worker

        with self.lock:
            if self._call_claim is not None:
                outcome = _capture_worker(self._pending)
                self._remember(outcome)
                return outcome
            claim = _PreparedCallClaim(self)
            claim.is_source_action = source_action
            self._call_history.append(claim)
            self._pass_claims.append(claim)
            self._call_claim = claim
            entered = _capture_worker(self.context.run, self._in_saved_context, claim, callback)
            claim.context_entry = entered
            claim.carriers.append(entered)
            # Context entry may fail without ever reaching the trampoline.
            revoked = _capture_worker(self._revoke_call, claim)
            claim.outer_revocation = revoked
            claim.carriers.append(revoked)
            confirmed = (revoked.error is None and claim.revoked
                         and not claim.active and claim.selected is None
                         and claim.thread is None and self._context_thread is None)
            # A failed inner finalization is not repaired into an acknowledgement
            # by the outer best-effort revocation.
            final_failed = (claim.trampoline_started and (
                claim.finalization is None or claim.finalization.error is not None))
            if confirmed and not final_failed and not claim.uncertain:
                self._call_claim = None
            else:
                claim.carriers.append(_capture_worker(self._pending))
            return self._settle_claim(claim)

    def _authenticate_dispatch(self, dispatch, operation):
        claim = self._call_claim
        if (type(claim) is not _PreparedCallClaim or claim.attempt is not self
                or not claim.entered or not claim.active or claim.revoked
                or claim.thread != threading.get_ident()
                or type(dispatch) is not _PreparedDispatch
                or claim.selected is not dispatch or dispatch.claim is not claim
                or dispatch.operation != operation):
            raise RuntimeError('invalid prepared cleanup dispatch')
        with self.client._prepared_attempt_lock:
            member = self in self.client._prepared_attempts
        if not member:
            raise RuntimeError('unrooted prepared cleanup dispatch')

    def _dispatch_cleanup_current(self, claim, operation, *args, **kwargs):
        from .planned_client import _capture_worker, _resolve_owned, _settle_owned

        if claim is not self._call_claim or claim is None or claim.selected is not None:
            raise self._pending_error
        dispatch = _PreparedDispatch(claim, operation)
        claim.selected = dispatch
        # Retain the selected record even after removing its live authority.
        claim.dispatches.append(dispatch)
        def invoke():
            self._authenticate_dispatch(dispatch, operation)
            if operation == 'initial':
                return self.client._new_prepared_attempt_cleanup(self, dispatch)
            helper = self.cleanup
            if helper is None or helper._attempt is not self or helper._client is not self.client:
                raise self._integration_error
            if operation == 'retired':
                return helper.retired
            if operation not in ('own', 'source_done', 'seal', 'close'):
                raise self._integration_error
            return getattr(helper, operation)(*args, **kwargs)
        result = _capture_worker(invoke)
        claim.carriers.append(result)
        self._carriers.append(result)
        revoked = _capture_worker(self._revoke_dispatch, claim, dispatch)
        claim.carriers.append(revoked)
        self._carriers.append(revoked)
        if revoked.error is not None or claim.selected is not None:
            claim.uncertain = True
        merged = _capture_worker(_settle_owned, result, secondary=(revoked,))
        claim.carriers.append(merged)
        self._carriers.append(merged)
        return _resolve_owned(merged.value if merged.error is None else merged)

    def _revoke_dispatch(self, claim, dispatch):
        if claim.selected is not dispatch:
            raise self._pending_error
        claim.selected = None

    def _call_cleanup(self, operation, *args, **kwargs):
        return self._call(lambda: self._dispatch_cleanup_current(
            self._call_claim, operation, *args, **kwargs))

    def _stage(self, callback) -> bool:
        return self._call(callback).error is None

    def _missing_cleanup(self):
        raise self._integration_error

    def _pending(self):
        raise self._pending_error

    def _retire(self) -> None:
        """Retry independent eligible stages; history is not ownership proof."""
        from .planned_client import _WorkerOutcome

        self._retirement_ready = False
        self._helper_witness = None
        self._prefix_witness = None
        for claim in self._call_history:
            if claim.settlement_pending:
                self._settle_claim(claim)
        if self._bookkeeping_pending:
            self._remember(_WorkerOutcome())
        if self._source_aggregation_pending:
            self._aggregate_source()
        if not self._source_ended:
            return
        if (self._source_aggregation_pending or self._bookkeeping_pending
                or not self._invocations_finalized()):
            return
        cleanup = self.cleanup
        if cleanup is None:
            # Explicit close may recover only the missing inert binding, never
            # repeat admission, cancellation registration, or source creation.
            if not self._explicit_close or self._call_cleanup('initial').error is not None:
                self._stage(self._missing_cleanup)
                return
            cleanup = self.cleanup
        if not self._source_notified:
            self._source_ack = self._call_cleanup('source_done', self._source_outcome)
            self._source_notified = self._source_ack.error is None
        if not self._source_notified or not self._invocations_finalized():
            return
        if self._source_notified and not self._sealed:
            self._seal_ack = self._call_cleanup('seal')
            self._sealed = self._seal_ack.error is None
        if not self._sealed or not self._invocations_finalized():
            return
        # source_done is a helper-wide prerequisite, not an ordering hint on a
        # reset stage name. The helper never enters Context itself.
        if self._source_notified and self._sealed:
            self._call_cleanup('close')
        quiescent = self._call_cleanup('retired')
        self._helper_witness = quiescent
        if (quiescent.error is not None or quiescent.value is not True
                or not self._invocations_finalized() or self._bookkeeping_pending):
            return
        prefix = self.prefix
        if prefix is not None:
            if prefix.is_producer and not self.published and not self._prefix_failed:
                self._prefix_failed = self._stage(prefix.fail)
            if (prefix.is_producer and not self._prefix_finished
                    and (self.published or self._prefix_failed)):
                self._prefix_finished = self._stage(prefix.finish_producer)
            retired = self._call(lambda: prefix.retired)
            producer_done = (not prefix.is_producer or self._prefix_finished
                             and (self.published or self._prefix_failed))
            if not (retired.error is None and retired.value is True and producer_done):
                # Retirement is nonmonotonic after a sibling departs. Drive at
                # most once this pass, then observe even when that drive fails.
                self._stage(prefix.close)
                retired = self._call(lambda: prefix.retired)
            self._prefix_witness = retired
            if (retired.error is not None or retired.value is not True
                    or prefix.is_producer and (
                    not self._prefix_finished
                    or not self.published and not self._prefix_failed)):
                return
        if not (self._source_notified and self._sealed):
            return
        if not self._scope_closed:
            if self.scope is None:
                self._scope_closed = True
            else:
                self._scope_ack = self._call(self.scope.close)
                succeeded = self._scope_ack.error is None
                self._scope_closed = succeeded and self.scope._release_done
        if not self._scope_closed:
            return
        if not self._done_notified:
            self._done_notified = self._stage(self._done.set)
        if not self._done_notified:
            return
        if self._registered:
            if not self._stage(lambda: self.cancellation.unregister(self)):
                return
            self._registered = False
        self._retirement_ready = (self._invocations_finalized()
                                  and not self._source_aggregation_pending
                                  and not self._bookkeeping_pending)

    def _invocations_finalized(self):
        return (self._call_claim is None and self._context_thread is None and all(
            claim.revoked and not claim.active and claim.selected is None
            and claim.thread is None and not claim.uncertain
            and claim.outer_revocation is not None
            and claim.outer_revocation.error is None
            and (not claim.trampoline_started or claim.finalization is not None
                 and claim.finalization.error is None)
            and not claim.settlement_pending for claim in self._call_history))

    def _commit_retirement(self, *, prepare_only=False):
        from .planned_client import _capture_worker

        if (not self._retirement_ready or self._delivery is None
                or not self._delivery['complete'] or self._delivery['aggregation_pending']
                or self._delivery['commit_failed_this_pass']
                or not self._invocations_finalized()
                or self._bookkeeping_pending or self._source_aggregation_pending
                or not self._source_ended or not self._outer_source_ended
                or not self._client_source_ended
                or not self._source_notified or not self._sealed
                or self._source_ack is None or self._source_ack.error is not None
                or self._seal_ack is None or self._seal_ack.error is not None
                or self._helper_witness is None or self._helper_witness.error is not None
                or self._helper_witness.value is not True
                or self.prefix is not None and (
                    self._prefix_witness is None or self._prefix_witness.error is not None
                    or self._prefix_witness.value is not True
                    or self.prefix.is_producer and (
                        not self._prefix_finished
                        or not self.published and not self._prefix_failed))
                or self.scope is not None and (
                    self._scope_ack is None or self._scope_ack.error is not None
                    or not self.scope._release_done or not self.scope._handoff_committed
                    or self.scope._settlement_pending or self.scope._postcommit_pending
                    or not self.scope._postcommit_notify_done)
                or not self._scope_closed or not self._done_notified
                or self._registered):
            raise self._pending_error
        terminal_pass = self._delivery['passes'][-1]
        if self.prefix is not None:
            # Sibling departure can invalidate the earlier true observation.
            # Observe both before presentation and AFTER its outward boundary.
            # Neither observation is atomic against every later sibling departure.
            # This is observation only: no second close drive in this pass.
            observation = dict(prepare_only=prepare_only, outcome=None)
            terminal_pass['prefix_observations'].append(observation)
            current = _capture_worker(lambda: self.prefix.retired)
            observation['outcome'] = current
            self._delivery['commit_observations'].append(current)
            if current.error is not None:
                raise current.error
            if current.value is not True:
                raise self._pending_error
        if prepare_only:
            terminal_pass['commit_prepared'] = True
            return
        if not (terminal_pass['commit_prepared'] and terminal_pass['outward_expected']):
            raise self._pending_error
        rooted_attempt = self
        with self.client._prepared_attempt_lock:
            self.client._prepared_attempts.discard(rooted_attempt)
            rooted_attempt.closed = True

    def _finish_pass(self, *, initial=False) -> None:
        from .planned_client import (
            _WorkerOutcome, _capture_worker)

        current = next((item for item in self._pass_contributors
                        if item.error is not None), None)
        delivery = self._delivery
        new_source_primary = (delivery is not None and not self._source_delivered
                              and self._source_primary is not None
                              and delivery['source_primary'] is not self._source_primary)
        predecessor = delivery if new_source_primary and delivery['aggregation_pending'] else None
        new_delivery = delivery is None or not delivery['aggregation_pending'] or new_source_primary
        if new_delivery:
            primary = (self._source_primary if not self._source_delivered
                       and self._source_primary is not None else
                       current if current is not None else _WorkerOutcome())
            delivery = dict(primary=primary, contributors=[], settlements=[],
                            prepared=[], inspections=[], emissions=[], claims=[],
                            scope_phases=[], commit_observations=[], commits=[],
                            captures=[], failures=[], raw_failures=[], outward=[], passes=[],
                            source_primary=self._source_primary, source_emitted=False,
                            predecessor=predecessor,
                            complete=False, aggregation_pending=True,
                            commit_failed_this_pass=False)
            self._deliveries.append(delivery)
            self._delivery = delivery
            if not self._source_delivered:
                for item in self._source_actions + self._source_settlements:
                    self._retain_delivery(delivery, 'contributors', item)
                for item in self._source_settlements:
                    if item.error is None:
                        self._retain_delivery(delivery, 'contributors', item.value)
        terminal_pass = dict(rounds=[], fresh_failures=[], raw_failures=[],
                             current=current, commit_prepared=False,
                             outward_expected=False, fallback=[], commit_capture=None,
                              prefix_observations=[])
        delivery['passes'].append(terminal_pass)
        delivery['commit_failed_this_pass'] = False
        if not self._retirement_ready:
            pending = _capture_worker(self._pending)
            self._retain_delivery(delivery, 'contributors', pending)
            self._carriers.append(pending)
            self._pass_contributors.append(pending)
            if terminal_pass['current'] is None:
                terminal_pass['current'] = pending
        # Root the terminal pass and every original before any fallible merge.
        for item in self._pass_contributors + self._pass_bookkeeping:
            self._retain_delivery(delivery, 'contributors', item)
        for item in self._pass_bookkeeping:
            if item.error is None:
                self._retain_delivery(delivery, 'contributors', item.value)
        for claim in self._pass_claims:
            if claim.delivered:
                continue
            self._retain_delivery(delivery, 'claims', claim)
            for item in claim.carriers + claim.settlements + claim.remember_outcomes:
                self._retain_delivery(delivery, 'contributors', item)
        if self.scope is not None:
            for phase in self.scope._phase_passes:
                if phase['delivered']:
                    continue
                self._retain_delivery(delivery, 'scope_phases', phase)
                for name in ('originals', 'settlements', 'recordings', 'boundaries',
                             'emissions', 'settle_calls', 'raw_failures'):
                    for item in phase[name]:
                        self._retain_delivery(delivery, 'contributors', item)
                for name in ('await_result', 'withdrawal', 'notification', 'aggregate'):
                    if phase[name] is not None:
                        self._retain_delivery(delivery, 'contributors', phase[name])
                for action in phase['actions']:
                    for name in ('carrier', 'recording', 'ack', 'result'):
                        if action[name] is not None:
                            self._retain_delivery(delivery, 'contributors', action[name])
                for retry in phase['retries']:
                    for name in ('capture', 'result'):
                        if (retry[name] is not None
                                and (name != 'result' or not retry['historical'])):
                            self._retain_delivery(delivery, 'contributors', retry[name])

        prepared = self._try_delivery_prepare(delivery, terminal_pass)
        if prepared is not None and self._retirement_ready:
            if not self._try_delivery_commit(delivery, terminal_pass, prepare_only=True):
                prepared = None
        if prepared is None:
            # Exactly one repair. Immutable original primary S wins over every
            # independent M; prior attempts are snapshots, never re-appended to
            # their own contributor list.
            prepared = self._try_delivery_prepare(delivery, terminal_pass)
            if (prepared is not None and self._retirement_ready
                    and not delivery['commit_failed_this_pass']):
                if not self._try_delivery_commit(delivery, terminal_pass, prepare_only=True):
                    prepared = None

        if prepared is not None:
            if self._source_delivered:
                # Recovery settles sticky S internally. It does not announce S
                # as a fresh close failure; only this call's current failure is
                # diagnostic, or a genuine successful close result.
                selected = terminal_pass['current']
                if selected is None:
                    selected = next(iter(terminal_pass['fresh_failures']), None)
                if selected is None:
                    selected = _WorkerOutcome()
                coverage = 'current_only' if selected.error is not None else 'recovery'
                covers_source = False
            else:
                selected = prepared
                coverage = 'aggregate'
                covers_source = delivery['source_primary'] is not None
            return self._emit_delivery_outward(
                delivery, terminal_pass, selected, coverage, covers_source)

        # Failed repair leaves S/M and raw failures pending in this same rooted
        # transaction. Fallback says only S was delivered, not that M was adopted.
        selected = delivery['source_primary'] or delivery['primary']
        covers_source = not self._source_delivered and delivery['source_primary'] is not None
        coverage = 'source_only' if covers_source else 'current_only'
        if self._source_delivered:
            selected = terminal_pass['current']
            if selected is None:
                selected = next(iter(terminal_pass['fresh_failures']), delivery['primary'])
        self._capture_delivery_fallback(delivery, terminal_pass, selected)
        # Even an unexpected fallback M2 permits only this final native attempt,
        # without settlement, recursive fallback, or provenance reconstruction.
        return self._emit_delivery_outward(
            delivery, terminal_pass, selected, coverage, covers_source)

    def _retain_delivery(self, delivery, bucket, item):
        if not any(item is previous for previous in delivery[bucket]):
            delivery[bucket].append(item)

    def _delivery_failure(self, delivery, terminal_pass, carrier):
        self._retain_delivery(delivery, 'failures', carrier)
        self._retain_delivery(terminal_pass, 'fresh_failures', carrier)
        delivery['aggregation_pending'] = True
        delivery['complete'] = False

    def _delivery_raw_failure(self, delivery, terminal_pass, error):
        # Allocation/capture itself may fail. Preserve the actual raw exception;
        # never manufacture a supposedly captured full carrier from .error.
        self._retain_delivery(delivery, 'raw_failures', error)
        self._retain_delivery(terminal_pass, 'raw_failures', error)
        delivery['aggregation_pending'] = True
        delivery['complete'] = False

    def _try_delivery_prepare(self, delivery, terminal_pass):
        from .planned_client import _capture_worker

        round_record = dict(built=None, prepared=None, inspections=[], emitted=None,
                            verified_primary=None, ready=False, capture=None,
                            prepared_inspection=None, emitted_inspection=None)
        terminal_pass['rounds'].append(round_record)
        try:
            captured = _capture_worker(self._prepare_delivery, delivery, terminal_pass, round_record)
        except BaseException as error:
            self._delivery_raw_failure(delivery, terminal_pass, error)
            return None
        round_record['capture'] = captured
        delivery['captures'].append(captured)
        if captured.error is not None:
            self._delivery_failure(delivery, terminal_pass, captured)
            return None
        return captured.value

    def _prepare_delivery(self, delivery, terminal_pass, round_record):
        from .planned_client import _capture_worker, _emit_prepared_owned, _settle_owned

        owners = (delivery,) if delivery['predecessor'] is None else (delivery['predecessor'], delivery)
        secondary = tuple(owner['primary'] for owner in owners if owner is not delivery) + tuple(
            item for owner in owners for name in (
            'contributors', 'settlements', 'prepared', 'commit_observations', 'commits',
            'inspections', 'emissions', 'failures', 'raw_failures') for item in owner[name])
        built = _capture_worker(_settle_owned, delivery['primary'], secondary=secondary)
        round_record['built'] = built
        delivery['settlements'].append(built)
        if built.error is not None:
            self._delivery_failure(delivery, terminal_pass, built)
            return None
        prepared = built.value
        round_record['prepared'] = prepared
        delivery['prepared'].append(prepared)
        inspection = _capture_worker(self._inspect_delivery, prepared)
        round_record['prepared_inspection'] = inspection
        round_record['inspections'].append(inspection)
        delivery['inspections'].append(inspection)
        if inspection.error is not None:
            self._delivery_failure(delivery, terminal_pass, inspection)
            return None
        round_record['verified_primary'] = inspection.value
        emitted = _capture_worker(_emit_prepared_owned, prepared)
        round_record['emitted'] = emitted
        delivery['emissions'].append(emitted)
        inspection = _capture_worker(self._inspect_delivery, emitted)
        round_record['emitted_inspection'] = inspection
        round_record['inspections'].append(inspection)
        delivery['inspections'].append(inspection)
        if inspection.error is not None:
            self._delivery_failure(delivery, terminal_pass, inspection)
            return None
        expected = ((prepared.error is None and emitted.error is None)
                    or prepared.error is not None and emitted.error is prepared.error)
        if not expected:
            if emitted.error is not None:
                self._delivery_failure(delivery, terminal_pass, emitted)
            else:
                missing = _capture_worker(self._pending)
                self._delivery_failure(delivery, terminal_pass, missing)
            return None
        round_record['ready'] = True
        delivery['aggregation_pending'] = False
        delivery['complete'] = True
        return prepared

    def _try_delivery_commit(self, delivery, terminal_pass, *, prepare_only):
        from .planned_client import _capture_worker

        if delivery['commit_failed_this_pass']:
            return False
        try:
            committed = _capture_worker(self._commit_retirement, prepare_only=prepare_only)
        except BaseException as error:
            self._delivery_raw_failure(delivery, terminal_pass, error)
            delivery['commit_failed_this_pass'] = True
            return False
        terminal_pass['commit_capture'] = committed
        delivery['commits'].append(committed)
        if committed.error is not None:
            self._delivery_failure(delivery, terminal_pass, committed)
            delivery['commit_failed_this_pass'] = True
            return False
        return True

    def _capture_delivery_fallback(self, delivery, terminal_pass, selected):
        from .planned_client import _capture_worker, _emit_prepared_owned

        fallback = dict(selected=selected, captured=None, expected=False)
        terminal_pass['fallback'].append(fallback)
        try:
            emitted = _capture_worker(_emit_prepared_owned, selected)
        except BaseException as error:
            self._delivery_raw_failure(delivery, terminal_pass, error)
            return
        fallback['captured'] = emitted
        delivery['emissions'].append(emitted)
        fallback['expected'] = ((selected.error is None and emitted.error is None)
                                or selected.error is not None and emitted.error is selected.error)
        if not fallback['expected']:
            self._delivery_failure(delivery, terminal_pass, emitted)

    def _emit_delivery_outward(self, delivery, terminal_pass, selected, coverage, covers_source):
        from .planned_client import _capture_worker, _emit_prepared_owned

        outward = dict(selected=selected, coverage=coverage, covers_source=covers_source,
                       expected_delivered=False, raw_failure=None, captured_failure=None,
                       capture_failure=None, claims=tuple(delivery['claims']),
                       scope_phases=tuple(delivery['scope_phases']),
                       covered_claims=[], covered_scope_phases=[])
        delivery['outward'].append(outward)
        if coverage == 'aggregate':
            outward['covered_claims'].extend(outward['claims'])
            outward['covered_scope_phases'].extend(outward['scope_phases'])
        else:
            for claim in outward['claims']:
                if (covers_source and claim.source_action is delivery['source_primary']
                        or claim.body is selected or claim.source_action is selected
                        or any(item.error is None and item.value is selected
                               for item in claim.settlements)):
                    outward['covered_claims'].append(claim)
        try:
            value = _emit_prepared_owned(selected)
        except BaseException as error:
            if error is selected.error:
                outward['expected_delivered'] = True
                terminal_pass['outward_expected'] = True
                self._complete_delivery_outward(delivery, terminal_pass, outward)
                # Shared emitter alone owns exception-context sanitation.
                raise
            outward['raw_failure'] = error
            self._delivery_raw_failure(delivery, terminal_pass, error)
            try:
                captured = _capture_worker(self._raise_delivery_failure, error)
                outward['captured_failure'] = captured
                self._delivery_failure(delivery, terminal_pass, captured)
            except BaseException as capture_error:
                outward['capture_failure'] = capture_error
                self._delivery_raw_failure(delivery, terminal_pass, capture_error)
            raise
        if selected.error is not None:
            # A trusted native emitter returning instead of raising is not an
            # expected source emission. Root its protocol failure, then report
            # that unexpected boundary failure without inventing source coverage.
            missing = _capture_worker(self._pending)
            outward['captured_failure'] = missing
            self._delivery_failure(delivery, terminal_pass, missing)
            raise missing.error
        outward['expected_delivered'] = True
        terminal_pass['outward_expected'] = True
        self._complete_delivery_outward(delivery, terminal_pass, outward)
        return value

    def _raise_delivery_failure(self, error):
        raise error

    def _complete_delivery_outward(self, delivery, terminal_pass, outward):
        # Internal captured emission was preparation only. At this point the
        # actual outward native call matched, and the pending exception is bare
        # re-raised even if an independently captured registry commit fails.
        if (terminal_pass['commit_prepared'] and self._retirement_ready
                and not delivery['aggregation_pending']
                and not delivery['commit_failed_this_pass']):
            self._try_delivery_commit(delivery, terminal_pass, prepare_only=False)
        if outward['covers_source']:
            delivery['source_emitted'] = True
            self._source_delivered = True
        for claim in outward['claims']:
            claim.history_only = True
        for claim in outward['covered_claims']:
            claim.delivered = True
        for phase in outward['scope_phases']:
            phase['history_only'] = True
        for phase in outward['covered_scope_phases']:
            phase['delivered'] = True

    def _inspect_delivery(self, carrier):
        from .planned_client import (
            _OwnedFailureLedger, _OwnedProvenanceUnsupported, _owned_history_nodes)

        if carrier._ledger is not None:
            for node in _owned_history_nodes((carrier._ledger,)):
                if type(node) is _OwnedFailureLedger:
                    for error in node.errors:
                        if type(error) is _OwnedProvenanceUnsupported:
                            raise error
            return carrier._ledger.primary
        return carrier.error

    def _reject_reentrant(self):
        from .planned_client import _capture_worker, _resolve_owned

        _resolve_owned(_capture_worker(self._pending))

    def __iter__(self):
        return self

    def __next__(self):
        with self.lock:
            if self._iteration_stopped:
                raise StopIteration
            if self._busy:
                self._reject_reentrant()
            self._busy = True
            try:
                self._begin_pass()
                outcome = self._call(self._advance_source, source_action=True)
                if outcome.error is None and outcome.value is not _SOURCE_END:
                    if not self._deferred_close:
                        return outcome.value
                    self._close_source()
                else:
                    self._stop_source()
                self._retire()
                self._finish_pass(initial=True)
                raise StopIteration
            finally:
                self._busy = False

    def _events(self, body):
        owner = self.client
        holder = self._context_reset
        self._dispatch_cleanup_current(
            self._call_claim, 'own', ('attempt_context_reset', 0), holder,
            holder.close, retired=holder.retired)
        holder.install()
        self.check_cancelled()
        with owner.tokenizer_scope():
            # Store directly on the rooted attempt before validation/delegation.
            # This registers an independent queue-owned close obligation even
            # if interruption or outer unwinding prevents reaching yield from.
            self._client_source = owner._events(body)
            if type(self._client_source) is not types.GeneratorType:
                raise TypeError("prepared client source must be exact generator")
            yield from self._client_source
        # No reset here: even reset failure must retain token and cleanup owner.

    def _advance_source(self):
        if type(self.source) is not types.GeneratorType:
            raise TypeError("prepared execution source must be exact generator")
        try:
            return next(self.source)
        except StopIteration:
            return _SOURCE_END

    def bind_prefix(self, request) -> None:
        with self._state_lock:
            if self._done.is_set() or self.closed or self.prefix is not None:
                raise RuntimeError("prepared prefix claim already bound or retired")
            self.prefix = request
            cancelled = self.cancelled.is_set()
        if cancelled and request is not None:
            request.cancel()
            with self._state_lock:
                self._prefix_cancel_notified = True

    def finish_prefix(self) -> None:
        """Compatibility hook; only termination/explicit close retires resources.

        An inner source callback cannot authenticate its own quiescence. The
        queue performs fail/finish after the CLOSED helper proves retirement.
        """

    def _defer_cancel(self) -> bool:
        # Read-only predicate: queue invokes this under its condition lock.
        # Do not acquire attempt lock or prefix owner lock here (lock inversion).
        return (self.prefix is not None and self.prefix.is_producer
                and not self.published and not self._prefix_finished
                and not self.prefix.producer_cancel.is_set())

    def is_set(self) -> bool:
        """Queue cancellation view; preserve pending producer with live waiters."""
        return self.client._closing or self.cancelled.is_set() and not self._defer_cancel()

    def check_cancelled(self) -> None:
        if self.client._closing:
            raise PreparedQueueClosed("prepared client closed")
        if self.cancelled.is_set():
            # Finish an already shared producer prefill for its surviving
            # callers; stop the departing caller before any private decode.
            if self._defer_cancel():
                return
            raise PreparedQueueClosed("prepared request cancelled")

    def enter(self) -> None:
        self.check_cancelled()
        # Dynamic view matters: last surviving waiter can depart while producer
        # is queued. Passing raw cancelled Event would kill shared work early.
        self.scope.enter(cancelled=self)
        self.check_cancelled()

    def cancel(self) -> None:
        try:
            with self._state_lock:
                if self._done.is_set() or self.closed or self.cancelled.is_set():
                    return
                self.cancelled.set()
                prefix = self.prefix
            if prefix is not None:
                prefix.cancel()
                with self._state_lock:
                    self._prefix_cancel_notified = True
        finally:
            self.client._prepared_queue.wake()

    def _cancel_for_close(self):
        # Capture both callbacks independently: a failed wakeup must not mask a
        # failed prefix cancellation, and neither runs under _state_lock.
        with self._state_lock:
            self.cancelled.set()
            prefix = self.prefix
            notified = self._prefix_cancel_notified
        if prefix is not None and not notified:
            if self._stage(prefix.cancel):
                with self._state_lock:
                    self._prefix_cancel_notified = True
        self._stage(self.client._prepared_queue.wake)

    def close(self) -> None:
        with self.lock:
            if self.closed:
                return
            if self._busy:
                self._deferred_close = True
                self._reject_reentrant()
            self._busy = True
            try:
                self._explicit_close = True
                self._begin_pass()
                initial = not self._iteration_stopped
                self._close_source()
                self._retire()
                self._finish_pass(initial=initial)
            finally:
                self._busy = False

    def _close_source(self) -> None:
        if self._source_ended:
            if self._source_aggregation_pending:
                self._aggregate_source()
            return
        drain = not self._close_started and not self._iteration_stopped
        self._close_started = True
        self._iteration_stopped = True
        self._cancel_for_close()
        # Only first close can drain shared prefill. Once stopped, every retry
        # targets the same generator.close, never next or a replacement source.
        while drain and self._defer_cancel():
            outcome = self._call(self._advance_source, source_action=True)
            if outcome.error is not None or outcome.value is _SOURCE_END:
                self._stop_source()
                break
        self._refresh_source_termination()
        if self._source_ended:
            self._aggregate_source()
            return
        # Parent first: its close may already close the delegate. Do not retry
        # that delegated close again in the same pass if it failed. A later
        # explicit close skips a terminated parent and retries ONLY the retained
        # unfinished client generator, before any helper-wide SOURCE_DONE gate.
        source = self.source if not self._outer_source_ended else self._client_source
        self._call(lambda: self._close_native_source(source), source_action=True)
        self._stop_source()

    def _close_native_source(self, source):
        if source is None:
            return
        if type(source) is not types.GeneratorType:
            raise TypeError("prepared execution source must be exact generator")
        try:
            source.close()
        except GeneratorExit:
            # GeneratorExit caused by close is successful execution termination;
            # the caller still authenticates the native frame before notifying.
            return


class PreparedExecutionQueue:
    def __init__(self, max_requests: int = 8) -> None:
        if type(max_requests) is not int or not 1 <= max_requests <= 64:
            raise ValueError("invalid prepared request capacity")
        self._maximum = max_requests
        self._condition = threading.Condition()
        self._scopes: set[PreparedScope] = set()
        self._ready: deque[PreparedScope] = deque()
        self._active: PreparedScope | None = None
        # Identity-keyed custody survives physical membership removal. Only a
        # verified precommit settlement may remove the exact scope's blocker.
        self._pending_handoffs: dict[PreparedScope, dict] = {}
        # The SAME obligation crosses the admission barrier. Diagnostic/wakeup
        # failures after handoff must never reinstall an admission blocker.
        self._postcommit_obligations: dict[PreparedScope, dict] = {}
        self._close_passes = []
        self._closed = False
        self._peak = 0

    def admit(self, *, retain_until_close: bool = False) -> PreparedScope:
        """Reserve initialization capacity, before prefix lookup or ready enqueue.

        Wrapper-owned scopes retain even failed-entry seats until inner cleanup
        calls close. Legacy standalone queued scopes still retire on entry error.
        """
        if type(retain_until_close) is not bool:
            raise ValueError("invalid prepared scope retirement policy")
        with self._condition:
            if self._closed:
                raise PreparedQueueClosed("prepared client closed")
            if len(self._scopes) >= self._maximum:
                raise RuntimeError("prepared concurrent request bound/capacity exceeded")
            scope = PreparedScope(self, retain_until_close=retain_until_close)
            self._scopes.add(scope)
            self._peak = max(self._peak, len(self._scopes))
            return scope

    def _enter(self, scope: PreparedScope,
               cancelled: threading.Event | OwnedPreparedAttempt | None):
        from .planned_client import _capture_worker, _settle_owned

        with self._condition:
            if scope not in self._scopes or scope._release_started:
                raise RuntimeError("prepared request scope retired")
            if scope._entered or scope._entry_claim is not None:
                raise RuntimeError("prepared request scope already entered/consumed")
            phase = scope._new_phase('entry')
            scope._entry_claim = phase
        outcome = _capture_worker(self._await_turn, scope, cancelled)
        phase['await_result'] = outcome
        recorded = _capture_worker(phase['originals'].append, outcome)
        phase['recordings'].append(recorded)
        if outcome.error is not None:
            # Capture outside the condition; each callback holds it only for its
            # existing state mutation. Bookkeeping cannot suppress notification.
            withdrawn = _capture_worker(self._condition_action, self._remove_ready, scope)
            phase['withdrawal'] = withdrawn
            recorded = _capture_worker(phase['originals'].append, withdrawn)
            phase['recordings'].append(recorded)
            if withdrawn.error is None:
                acknowledged = _capture_worker(setattr, scope, '_release_ready_done', True)
                phase['recordings'].append(acknowledged)
            notified = _capture_worker(self._notify_condition)
            phase['notification'] = notified
            recorded = _capture_worker(phase['originals'].append, notified)
            phase['recordings'].append(recorded)
        result = scope._capture_phase_settlement(phase)
        phase['actions_complete'] = True
        if outcome.error is not None and not scope._retain_until_close:
            # Entry's required precommit record is now closed. This additional
            # caller-facing diagnostic merge is POST-release, not a new handoff
            # prerequisite or a reason to reclaim an already committed seat.
            post = scope._new_phase('entry_delivery', precommit=False)
            post['originals'].append(result)
            released = _capture_worker(self._release, scope)
            post['boundaries'].append(released)
            post['originals'].append(released if released.error is not None else released.value)
            post['actions_complete'] = True
            built = _capture_worker(_settle_owned, outcome, secondary=tuple(post['originals']))
            post['settlements'].append(built)
            post['pending'] = built.error is not None
            if built.error is None:
                post['aggregate'] = built.value
            scope._refresh_settlement_pending()
            return built if built.error is not None else built.value
        return result

    def _await_turn(self, scope, cancelled):
        with self._condition:
            scope._entered = True
            self._ready.append(scope)
            while True:
                if self._closed or cancelled is not None and cancelled.is_set():
                    raise PreparedQueueClosed("prepared queued request cancelled")
                if scope not in self._scopes or scope._release_started:
                    raise PreparedQueueClosed("prepared queued request retired")
                if (self._active is None and not self._pending_handoffs
                        and self._ready[0] is scope):
                    self._ready.popleft()
                    self._active = scope
                    return
                self._condition.wait(timeout=0.05)

    def _condition_action(self, callback, *args):
        with self._condition:
            return callback(*args)

    def _notify_condition(self):
        with self._condition:
            self._condition.notify_all()

    def _clear_active(self, scope):
        if scope is self._active:
            self._active = None

    def _remove_ready(self, scope):
        if scope in self._ready:
            self._ready.remove(scope)

    def _release(self, scope: PreparedScope):
        return self._drive_release(scope, maintenance=False)

    def _release_pending(self, scope):
        from .planned_client import _capture_worker

        # Nonjoining observations remain scope/queue-rooted, not traceback-owned.
        phase = scope._new_phase('release_pending', precommit=False)
        try:
            pending = _capture_worker(scope._raise_handoff_pending)
            phase['originals'].append(pending)
            phase['aggregate'] = pending
            # This full one-carrier observation is ready for its caller's
            # diagnostic merge. Operationally pending does not mean an undone
            # physical action or require a new postcommit settlement barrier.
            phase['pending'] = False
            return pending
        except BaseException as error:
            phase['raw_failures'].append(error)
            raise
        finally:
            phase['actions_complete'] = True
            scope._refresh_settlement_pending()

    def _drive_release(self, scope, *, maintenance):
        from .planned_client import _capture_worker

        # Inventory: active generation, full outer/result carriers, raw failures,
        # unfinished ACK; phase history lives in the queue's obligation record.
        # Ordinary callers retain cross-thread serialization. Maintenance never
        # joins; an RLock alone would permit recursive same-thread release.
        acquired = scope._release_lock.acquire(blocking=not maintenance)
        if not acquired:
            return self._release_pending(scope)
        claim = None
        try:
            if scope._release_claim is not None:
                return self._release_pending(scope)
            claim = scope._new_phase('release_generation', precommit=False)
            claim['thread'] = threading.get_ident()
            claim['pending'] = False
            scope._release_claim = claim
            scope._refresh_settlement_pending()
            try:
                captured = _capture_worker(self._release_pass, scope)
                claim['boundaries'].append(captured)
                claim['originals'].append(captured)
                claim['pending'] = captured.error is not None
                if captured.error is None:
                    # Preserve the full result before revoking the generation.
                    claim['aggregate'] = captured.value
                    claim['originals'].append(captured.value)
                return captured if captured.error is not None else captured.value
            except BaseException as error:
                claim['raw_failures'].append(error)
                claim['pending'] = True
                raise
            finally:
                claim['actions_complete'] = True
                scope._refresh_settlement_pending()
                scope._release_claim = None
                self._retire_postcommit(scope)
        finally:
            scope._release_lock.release()

    def _release_pass(self, scope: PreparedScope):
        from .planned_client import _capture_worker

        with scope._release_lock:
            if scope._handoff_committed:
                return self._postcommit_wake(scope)
            phase = scope._new_phase('release')
            with self._condition:
                scope._release_started = True
                blocker = self._pending_handoffs.get(scope)
                if blocker is None:
                    blocker = dict(scope=scope, release_records=scope._phase_passes, committed=False)
                    scope._handoff_root = blocker
                    self._pending_handoffs[scope] = blocker
                elif blocker is not scope._handoff_root or blocker['scope'] is not scope:
                    raise RuntimeError('conflicting prepared scope handoff')
            stages = (
                ("_release_active_done", lambda: self._clear_active(scope)),
                ("_release_ready_done", lambda: self._remove_ready(scope)),
                ("_release_membership_done", lambda: self._scopes.discard(scope)),
            )
            for name, callback in stages:
                if getattr(scope, name):
                    continue
                # A later mutation retry needs a fresh wakeup, even if a prior
                # pass already notified after its partial state transition.
                action = dict(name=name, carrier=None, recording=None, ack=None, result=None)
                phase['actions'].append(action)
                completed = next((old['carrier'] for previous in scope._phase_passes
                                  for old in previous['actions']
                                  if old.get('name') == name and old['carrier'] is not None
                                  and old['carrier'].error is None), None)
                if (completed is None and name == '_release_ready_done'):
                    completed = next((previous['withdrawal'] for previous in scope._phase_passes
                                      if previous['withdrawal'] is not None
                                      and previous['withdrawal'].error is None), None)
                if completed is None:
                    scope._release_notify_done = False
                    current = _capture_worker(self._condition_action, callback)
                else:
                    # A failed ACK/bookkeeping attempt is not permission to
                    # repeat an action whose full success carrier is retained.
                    current = completed
                action['carrier'] = current
                action['recording'] = _capture_worker(phase['originals'].append, current)
                if current.error is None:
                    action['ack'] = _capture_worker(setattr, scope, name, True)
            if not scope._release_notify_done:
                notified = _capture_worker(self._notify_condition)
                phase['notification'] = notified
                recorded = _capture_worker(phase['originals'].append, notified)
                phase['recordings'].append(recorded)
                scope._release_notify_done = notified.error is None
            # Physical ACKs survive failed settlement. Retry only pending
            # aggregation, never an acknowledged mutation or notification.
            for previous in scope._phase_passes:
                if (previous is not phase and previous['precommit'] and previous['pending']
                        and previous['actions_complete']):
                    retry = dict(capture=None, result=None, historical=False)
                    phase['retries'].append(retry)
                    settled = _capture_worker(scope._capture_phase_settlement, previous)
                    retry['capture'] = settled
                    if settled.error is None:
                        retry['result'] = settled.value
                        retry['historical'] = ((previous['delivered'] or previous['history_only'])
                                               and not previous['pending'])
            phase['actions_complete'] = True
            outcome = scope._capture_phase_settlement(phase)
            if outcome.error is not None:
                scope._release_history = outcome
            # All fallible capture/settlement ran without the condition held.
            # Keep blocker and scope references local across unlock and removal.
            with self._condition:
                eligible = (self._pending_handoffs.get(scope) is blocker
                            and blocker is scope._handoff_root
                            and blocker['scope'] is scope
                            and scope._release_active_done and scope._release_ready_done
                            and scope._release_membership_done and scope._release_notify_done
                            and self._active is not scope and scope not in self._ready
                            and scope not in self._scopes
                            and not scope._settlement_pending
                            and all(not item['precommit'] or item['actions_complete']
                                    for item in scope._phase_passes))
                if eligible:
                    # Insert first: failure leaves the exact blocker in place.
                    # Detached references stay alive through condition unlock.
                    existing = self._postcommit_obligations.get(scope)
                    if existing is not None and existing is not blocker:
                        raise RuntimeError('conflicting prepared postcommit obligation')
                    self._postcommit_obligations[scope] = blocker
                    detached = self._pending_handoffs.pop(scope)
                    blocker['committed'] = detached is blocker
                    scope._handoff_committed = detached is blocker
                    scope._release_done = scope._handoff_committed
            if scope._handoff_committed:
                return self._postcommit_wake(scope, outcome)
            if outcome.error is None:
                pending = _capture_worker(scope._raise_handoff_pending)
                phase['originals'].append(pending)
                phase['pending'] = True
                scope._refresh_settlement_pending()
                return pending
            return outcome

    def _postcommit_wake(self, scope, precommit_outcome=None):
        from .planned_client import _capture_worker

        # A committed barrier stays committed even if this distinct wake fails.
        # Timed Condition.wait keeps checking the admission predicate meanwhile.
        if (scope._postcommit_notify_done and not scope._postcommit_pending
                and precommit_outcome is None):
            from .planned_client import _WorkerOutcome

            return _WorkerOutcome()
        phase = scope._new_phase('postcommit_wake', precommit=False)
        if precommit_outcome is not None:
            phase['originals'].append(precommit_outcome)
        if not scope._postcommit_notify_done:
            notified = _capture_worker(self._notify_condition)
            phase['notification'] = notified
            scope._postcommit_notify_done = notified.error is None
        for previous in scope._phase_passes:
            if (previous is not phase and not previous['precommit'] and previous['pending']
                    and previous['actions_complete']):
                retry = dict(capture=None, result=None, historical=False)
                phase['retries'].append(retry)
                settled = _capture_worker(scope._capture_phase_settlement, previous)
                retry['capture'] = settled
                if settled.error is None:
                    retry['result'] = settled.value
                    retry['historical'] = ((previous['delivered'] or previous['history_only'])
                                           and not previous['pending'])
        phase['actions_complete'] = True
        return scope._capture_phase_settlement(phase)

    def _retire_postcommit(self, scope):
        # No callbacks here. Hold both map references through unlock; a failed
        # close diagnostic is not a physical handoff prerequisite.
        obligation = scope._handoff_root
        detached = None
        with self._condition:
            if (obligation is not None
                    and self._postcommit_obligations.get(scope) is obligation
                    and obligation['scope'] is scope and obligation['committed']
                    and scope._postcommit_notify_done and not scope._postcommit_pending
                    and scope._release_claim is None):
                detached = self._postcommit_obligations.pop(scope)

    def _set_closed(self):
        self._closed = True

    def _snapshot_obligations(self, close_pass):
        # Called only under the condition. The rooted snapshot keeps every
        # detached record alive after unlock, including callback-bearing values.
        for mapping in (self._pending_handoffs, self._postcommit_obligations):
            for obligation in mapping.values():
                if not any(obligation is old for old in close_pass['obligations']):
                    close_pass['obligations'].append(obligation)

    def _close_capture(self, record, callback, *args, **kwargs):
        from .planned_client import _capture_worker

        # Inventory: full callback result, outer capture, raw capture failures.
        # Raw retention does not claim semantic import of a full M carrier.
        try:
            result = _capture_worker(callback, *args, **kwargs)
            record['originals'].append(result)
            return result
        except BaseException as error:
            record['raw_failures'].append(error)
            record['pending'] = True
            return None

    def _settle_close_pass(self, record):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        # Queue owns originals, raw failures, every merge and successful value.
        # A retry never invokes physical release, notification, or owner close.
        try:
            primary = next((item for item in record['originals']
                            if item.error is not None), _WorkerOutcome())
            built = _capture_worker(
                _settle_owned, primary,
                secondary=tuple(record['originals']) + tuple(record['raw_failures'])
                + tuple(record['settlements']) + tuple(record['prepared'])
                + tuple(record['emissions']))
            record['settlements'].append(built)
            record['pending'] = built.error is not None
            if built.error is None:
                record['prepared'].append(built.value)
                return built.value
            return built
        except BaseException as error:
            record['raw_failures'].append(error)
            record['pending'] = True
            return None

    def _emit_close_pass(self, record, prepared):
        from .planned_client import _capture_worker, _emit_prepared_owned

        # Inventory: rooted selected value, full emission/capture, raw failure,
        # expected-emission ACK. Shared Core emitter alone sanitizes context.
        try:
            emitted = _capture_worker(_emit_prepared_owned, prepared)
            record['emissions'].append(emitted)
            expected = ((prepared.error is None and emitted.error is None)
                        or prepared.error is not None and emitted.error is prepared.error)
            record['pending'] = record['pending'] or not expected
            return emitted
        except BaseException as error:
            record['raw_failures'].append(error)
            record['pending'] = True
            return None

    def _raise_close_failure(self, error):
        raise error

    def _claim_close_diagnostics(self, record):
        # Condition-only bookkeeping. Independent close calls may make progress,
        # but may not concurrently settle the same unfinished original pass.
        for previous in self._close_passes:
            if previous is not record and not previous['active']:
                record['predecessors'].append(previous)
                previous['active'] = True

    def _finish_close_diagnostics(self, record):
        # Inventory: record/predecessors plus detached refs across unlock. No
        # callback-bearing last reference is dropped under the condition.
        detached = []
        with self._condition:
            record['active'] = False
            for previous in record['predecessors']:
                previous['active'] = False
            if record['reported']:
                for index in range(len(self._close_passes) - 1, -1, -1):
                    candidate = self._close_passes[index]
                    if candidate is record or any(
                            candidate is previous and not previous['pending']
                            for previous in record['predecessors']):
                        detached.append(self._close_passes.pop(index))

    def _report_close_pass(self, record, prepared):
        from .planned_client import _capture_worker, _emit_prepared_owned

        # Inventory: actual outward selection, raw failure, full failure capture,
        # capture failure, expected outward ACK. No error-only reconstruction.
        outward = dict(selected=prepared, raw_failure=None, captured_failure=None,
                       capture_failure=None, expected=False)
        record['outward'].append(outward)
        try:
            value = _emit_prepared_owned(prepared)
        except BaseException as error:
            if error is prepared.error:
                outward['expected'] = True
                record['reported'] = not record['pending']
                # Shared emitter owns context sanitation; keep native outward S.
                raise
            outward['raw_failure'] = error
            record['raw_failures'].append(error)
            record['pending'] = True
            try:
                captured = _capture_worker(self._raise_close_failure, error)
                outward['captured_failure'] = captured
                record['originals'].append(captured)
            except BaseException as capture_error:
                outward['capture_failure'] = capture_error
                record['raw_failures'].append(capture_error)
            raise
        outward['expected'] = prepared.error is None
        record['pending'] = record['pending'] or not outward['expected']
        record['reported'] = outward['expected'] and not record['pending']
        return value

    def close(self) -> None:

        # Root BEFORE any work. Distinct unfinished originals survive later
        # close calls; successful passes retire instead of accumulating forever.
        record = dict(originals=[], raw_failures=[], obligations=[], attempts=[],
                      settlements=[], prepared=[], emissions=[], outward=[], pending=True,
                      reported=False, active=True, predecessors=[])
        self._close_passes.append(record)
        try:
            self._close_capture(record, self._condition_action, self._set_closed)
            # Independent notify: neither closed-flag failure nor notify failure
            # may skip already-published obligations.
            self._close_capture(record, self._notify_condition)
            self._close_capture(record, self._condition_action,
                                self._snapshot_obligations, record)
            for obligation in record['obligations']:
                attempt = dict(originals=[], raw_failures=[], pending=False,
                               obligation=obligation)
                record['attempts'].append(attempt)
                result = self._close_capture(
                    attempt, self._drive_release, obligation['scope'], maintenance=True)
                # Preserve original boundary AND its full returned result before
                # doing any further capture/settlement or trying another scope.
                if result is not None:
                    record['originals'].append(result)
                    if result.error is None:
                        attempt['result'] = result.value
                        record['originals'].append(result.value)
                record['raw_failures'].extend(attempt['raw_failures'])
            # All independent progress precedes diagnostic settlement/emission.
            # Active reentrant close passes are observed, never recursively run.
            self._close_capture(record, self._condition_action,
                                self._claim_close_diagnostics, record)
            for previous in record['predecessors']:
                prepared = self._settle_close_pass(previous)
                if prepared is not None:
                    record['originals'].append(prepared)
                else:
                    record['raw_failures'].extend(previous['raw_failures'])
            prepared = self._settle_close_pass(record)
            if prepared is None:
                # Raw-only delivery makes no full-M semantic import claim.
                raw = next(iter(record['raw_failures']), None)
                if raw is not None:
                    raise raw
                return
            emitted = self._emit_close_pass(record, prepared)
            if emitted is None:
                raise record['raw_failures'][-1]
            expected = ((prepared.error is None and emitted.error is None)
                        or prepared.error is not None and emitted.error is prepared.error)
            return self._report_close_pass(record, prepared if expected else emitted)
        finally:
            # Actual outward ACK covers the combined prepared view, never a
            # separately unfinished original. Retain popped refs through removal.
            self._finish_close_diagnostics(record)

    def wake(self) -> None:
        """Wake cancellation checks without releasing any active scope."""
        with self._condition:
            self._condition.notify_all()

    @property
    def requests(self) -> int:
        with self._condition:
            return len(self._scopes)

    @property
    def reserved_requests(self) -> int:
        return self.requests

    @property
    def active_requests(self) -> int:
        with self._condition:
            return int(self._active is not None)

    @property
    def peak_requests(self) -> int:
        with self._condition:
            return self._peak


class PreparedScope:
    def __init__(self, owner: PreparedExecutionQueue, *, retain_until_close: bool = False) -> None:
        self._owner = owner
        self._entered = False
        self._retain_until_close = retain_until_close
        self._release_started = False
        self._release_done = False
        self._release_active_done = False
        self._release_ready_done = False
        self._release_membership_done = False
        self._release_notify_done = False
        self._release_history = None
        self._entry_claim = None
        self._release_lock = threading.RLock()
        self._release_claim = None
        self._handoff_root = None
        self._handoff_committed = False
        self._handoff_pending_error = RuntimeError('prepared scope handoff pending')
        self._postcommit_notify_done = False
        self._postcommit_pending = False
        self._phase_passes = []
        self._settlement_pending = False

    def _new_phase(self, kind, *, precommit=True):
        phase = dict(kind=kind, await_result=None, actions=[], withdrawal=None,
                     notification=None, originals=[], settlements=[], aggregate=None,
                     pending=True, boundaries=[], recordings=[], retries=[],
                     emissions=[], delivered=False, history_only=False,
                     precommit=precommit, actions_complete=False, settle_calls=[], raw_failures=[])
        self._phase_passes.append(phase)
        self._refresh_settlement_pending()
        return phase

    def _refresh_settlement_pending(self):
        self._settlement_pending = any(item['precommit'] and item['pending']
                                       for item in self._phase_passes)
        self._postcommit_pending = any(not item['precommit'] and item['pending']
                                       for item in self._phase_passes)

    def _raise_handoff_pending(self):
        raise self._handoff_pending_error

    def _capture_phase_settlement(self, phase):
        from .planned_client import _capture_worker

        phase['pending'] = True
        self._refresh_settlement_pending()
        try:
            captured = _capture_worker(self._settle_phase, phase)
        except BaseException as error:
            phase['raw_failures'].append(error)
            phase['pending'] = True
            self._refresh_settlement_pending()
            raise
        phase['settle_calls'].append(captured)
        if captured.error is not None:
            phase['pending'] = True
            self._refresh_settlement_pending()
            return captured
        return captured.value

    def _settle_phase(self, phase):
        from .planned_client import _WorkerOutcome, _capture_worker, _settle_owned

        originals = list(phase['originals'])
        originals.extend(item for item in (
            phase['await_result'], phase['withdrawal'], phase['notification'])
            if item is not None)
        originals.extend(phase['recordings'])
        for action in phase['actions']:
            originals.extend(action[name] for name in ('carrier', 'recording', 'ack', 'result')
                             if action[name] is not None)
        for retry in phase['retries']:
            originals.extend(retry[name] for name in ('capture', 'result')
                             if retry[name] is not None
                             and (name != 'result' or not retry['historical']))
        primary = phase['await_result']
        if primary is None or primary.error is None:
            primary = next((item for item in originals
                            if item.error is not None), _WorkerOutcome())
        built = _capture_worker(
            _settle_owned, primary,
            secondary=tuple(originals) + tuple(phase['settlements'])
            + tuple(phase['boundaries']) + tuple(phase['settle_calls'])
            + tuple(phase['raw_failures']))
        phase['settlements'].append(built)
        phase['pending'] = built.error is not None
        if built.error is None:
            phase['aggregate'] = built.value
        self._refresh_settlement_pending()
        return built if built.error is not None else built.value

    def enter(self, cancelled: threading.Event | OwnedPreparedAttempt | None = None) -> None:
        from .planned_client import _capture_worker, _emit_prepared_owned

        outcome = _capture_worker(self._owner._enter, self, cancelled)
        if self._phase_passes:
            self._phase_passes[-1]['boundaries'].append(outcome)
        prepared = outcome.value if outcome.error is None else outcome
        if (self._entry_claim is not None
                and self._entry_claim['await_result'] is not None
                and self._entry_claim['await_result'].error is not None
                and (outcome.error is not None or self._settlement_pending
                     or self._postcommit_pending)):
            # Failed aggregation is not permission to replace original await S
            # with M. All full merge failures remain in the scope's records.
            prepared = self._entry_claim['await_result']
        emitted = _capture_worker(_emit_prepared_owned, prepared)
        if self._phase_passes:
            self._phase_passes[-1]['emissions'].append(emitted)
        if emitted.error is not None:
            raise emitted.error
        return emitted.value

    def close(self) -> None:
        from .planned_client import _capture_worker, _emit_prepared_owned

        outcome = _capture_worker(self._owner._release, self)
        if self._phase_passes:
            self._phase_passes[-1]['boundaries'].append(outcome)
        prepared = outcome.value if outcome.error is None else outcome
        emitted = _capture_worker(_emit_prepared_owned, prepared)
        if self._phase_passes:
            self._phase_passes[-1]['emissions'].append(emitted)
        if emitted.error is not None:
            raise emitted.error
        return emitted.value

    def __enter__(self) -> PreparedScope:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __copy__(self):
        raise TypeError("prepared scopes cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("prepared scopes cannot be copied")
