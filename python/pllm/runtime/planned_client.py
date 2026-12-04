"""Client-owned per-request planning, execution and bounded diagnostic ownership."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
from contextvars import Context, copy_context
import threading
import time
import weakref

from pllm.deployment.network import NetworkError


async def _drain(task):
    """A cancelled caller still owns the worker until its cleanup finishes."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
        except Exception:
            break
    return task.result()


_ERROR_TB = BaseException.__dict__["__traceback__"]
_ERROR_CAUSE = BaseException.__dict__["__cause__"]
_ERROR_CONTEXT = BaseException.__dict__["__context__"]
_ERROR_SUPPRESS = BaseException.__dict__["__suppress_context__"]
_ERROR_DICT = BaseException.__dict__.get("__dict__")
_GROUP_CHILDREN = BaseExceptionGroup.__dict__["exceptions"]
_OWNED_PROVENANCE_KEY = "_pllm_private_owned_provenance_v1"


def _owned_is(value, base):
    """Classify actual types, never an instance's overridden __class__."""
    return issubclass(type(value), base)


def _owned_add(items, value):
    if value is not None and not any(value is item for item in items):
        items.append(value)


class _OwnedFailureLedger:
    """Lifetime history of original identities; generated groups are not originals."""

    __slots__ = ("errors", "primary", "generated", "generation", "history", "external",
                 "custody", "consumed", "transport")

    def __init__(self, errors, primary, generated=(), generation=0, history=(), external=(),
                 custody=(), consumed=(), transport=None):
        try:
            object.__getattribute__(self, "errors")
        except AttributeError:
            pass
        else:
            raise TypeError("owned ledger is immutable")
        if any(type(items) not in (tuple, list) for items in (errors, generated, history, external)):
            raise TypeError("owned ledger has unsupported fields")
        errors, generated, history, external = tuple(errors), tuple(generated), tuple(history), tuple(external)
        if (not _owned_is(primary, BaseException)
                or any(not _owned_is(error, BaseException) for error in errors)
                or any(not _owned_is(group, BaseExceptionGroup) for group in generated)
                or any(type(item) is not _OwnedFailureLedger and type(item) is not _OwnedProvenance
                       for item in history)
                or any(not _owned_is(error, BaseException) for error in external)
                or type(generation) is not int or generation < 0):
            raise TypeError("owned ledger has unsupported fields")
        object.__setattr__(self, "errors", errors)
        object.__setattr__(self, "primary", primary)
        object.__setattr__(self, "generated", generated)
        object.__setattr__(self, "generation", generation)
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "external", external)
        object.__setattr__(self, "custody", custody)
        object.__setattr__(self, "consumed", consumed)
        object.__setattr__(self, "transport", transport)
        _owned_validate_records((self,))

    def __setattr__(self, name, value):
        raise TypeError("owned ledger is immutable")

    def __delattr__(self, name):
        raise TypeError("owned ledger is immutable")

    def __repr__(self):
        return "<_OwnedFailureLedger REDACTED private>"

    def __reduce__(self):
        return _owned_inert_provenance_marker, ()


class _OwnedTransportProjection:
    """Immutable semantic originals plus physically retained private history."""

    __slots__ = ("primary", "originals", "generated", "consumed", "custody")

    def __init__(self, primary, originals, generated, consumed, custody):
        try:
            object.__getattribute__(self, "primary")
        except AttributeError:
            pass
        else:
            raise TypeError("owned transport projection is immutable")
        object.__setattr__(self, "primary", primary)
        object.__setattr__(self, "originals", originals)
        object.__setattr__(self, "generated", generated)
        object.__setattr__(self, "consumed", consumed)
        object.__setattr__(self, "custody", custody)
        _owned_validate_records((self,))

    def __setattr__(self, name, value):
        raise TypeError("owned transport projection is immutable")

    def __delattr__(self, name):
        raise TypeError("owned transport projection is immutable")

    def __repr__(self):
        return "<_OwnedTransportProjection REDACTED private>"

    def __reduce__(self):
        return _owned_inert_provenance_marker, ()


class _OwnedTransportDisposition:
    __slots__ = ("kind", "exit_code")

    def __init__(self, kind, exit_code=None):
        try:
            object.__getattribute__(self, "kind")
        except AttributeError:
            pass
        else:
            raise TypeError("owned transport disposition is immutable")
        if (type(kind) is not str or kind not in ("ordinary", "cancel", "interrupt", "exit")
                or (exit_code is not None and type(exit_code) not in (int, str))
                or (kind != "exit" and exit_code is not None)):
            raise TypeError("owned transport disposition has unsupported fields")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "exit_code", exit_code)

    def __setattr__(self, name, value):
        raise TypeError("owned transport disposition is immutable")

    def __delattr__(self, name):
        raise TypeError("owned transport disposition is immutable")

    def __repr__(self):
        return "<_OwnedTransportDisposition REDACTED private>"

    def __reduce__(self):
        return _owned_inert_provenance_marker, ()


class _OwnedProvenance:
    """Private convention, not a capability; arbitrary tag tampering unsupported."""

    __slots__ = ("presented", "ledger")

    def __init__(self, presented, ledger):
        try:
            object.__getattribute__(self, "presented")
        except AttributeError:
            pass
        else:
            raise TypeError("owned provenance is immutable")
        if not _owned_is(presented, BaseException) or type(ledger) is not _OwnedFailureLedger:
            raise TypeError("owned provenance has unsupported fields")
        object.__setattr__(self, "presented", presented)
        object.__setattr__(self, "ledger", ledger)

    def __setattr__(self, name, value):
        raise TypeError("owned provenance is immutable")

    def __delattr__(self, name):
        raise TypeError("owned provenance is immutable")

    def __reduce__(self):
        # An ordinary error's dictionary may be pickled. Never serialize this
        # record's error/history graph, which may contain non-pickleable data.
        return _owned_inert_provenance_marker, ()

    def __repr__(self):
        return "<_OwnedProvenance REDACTED private>"


class _OwnedInertProvenanceMarker:
    __slots__ = ()

    def __repr__(self):
        return "<_OwnedInertProvenanceMarker REDACTED private>"


def _owned_inert_provenance_marker():
    # Loaded markers are foreign values, not valid provenance. Object-lifetime
    # history is deliberately not promised across serialization.
    return _OwnedInertProvenanceMarker()


class _OwnedProvenanceUnsupported(RuntimeError):
    def __init__(self):
        super().__init__("owned provenance storage unsupported")


def _owned_instance_dict(error):
    """Supported CPython native descriptor, not error.__dict__ or instance hooks."""
    if _ERROR_DICT is None:
        raise _OwnedProvenanceUnsupported()
    native = _ERROR_DICT.__get__(error, type(error))
    if type(native) is not dict:
        raise _OwnedProvenanceUnsupported()
    # Enumerate before ANY key membership or write. Exact str keys cannot run
    # foreign hash/equality hooks during subsequent native dictionary access.
    entries = tuple(dict.items(native))
    if any(type(key) is not str for key, value in entries):
        raise _OwnedProvenanceUnsupported()
    return native, entries


def _owned_history_nodes(roots):
    """Validate only exact private records/ledgers; never inspect foreign values."""
    _owned_validate_records(tuple(roots))
    pending = list(reversed(roots))
    seen_ids, nodes = set(), []
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen_ids:
            continue
        seen_ids.add(identity)
        nodes.append(current)
        if type(current) is _OwnedProvenance:
            if (not _owned_is(current.presented, BaseException)
                    or type(current.ledger) is not _OwnedFailureLedger):
                raise _OwnedProvenanceUnsupported()
            pending.append(current.ledger)
        elif type(current) is _OwnedFailureLedger:
            if (type(current.errors) is not tuple or type(current.generated) is not tuple
                    or type(current.history) is not tuple or type(current.external) is not tuple
                    or type(current.generation) is not int or current.generation < 0
                    or not _owned_is(current.primary, BaseException)
                    or any(not _owned_is(error, BaseException) for error in current.errors)
                    or any(not _owned_is(group, BaseExceptionGroup) for group in current.generated)
                    or any(not _owned_is(error, BaseException) for error in current.external)):
                raise _OwnedProvenanceUnsupported()
            pending.extend(reversed(current.history))
        else:
            raise _OwnedProvenanceUnsupported()
    return nodes


def _owned_validate_consumed(consumed):
    # The explicit tuple is the boundary's successful-take evidence, NOT a scan
    # of arbitrary capsules for a true flag. Resolve the class only at call time.
    if type(consumed) is not tuple:
        raise _OwnedProvenanceUnsupported()
    for index, capsule in enumerate(consumed):
        if (type(capsule) is not _OwnedFatalCapsule or capsule._consumed is not True
                or capsule._original is not None
                or any(capsule is old for old in consumed[:index])):
            raise _OwnedProvenanceUnsupported()


def _owned_validate_records(roots):
    """Validate record edges only; native exception-edge cycles are separate."""
    pending = [(root, False) for root in reversed(roots)]
    # Records are immutable and held by roots. Only compare integer identities,
    # including when an invalid edge points to an untrusted object.
    active, done = set(), set()
    while pending:
        current, leaving = pending.pop()
        identity = id(current)
        if leaving:
            active.remove(identity)
            done.add(identity)
            continue
        if identity in active:
            raise _OwnedProvenanceUnsupported()
        if identity in done:
            continue
        edges = []
        if type(current) is _OwnedProvenance:
            if (not _owned_is(current.presented, BaseException)
                    or type(current.ledger) is not _OwnedFailureLedger):
                raise _OwnedProvenanceUnsupported()
            edges.append(current.ledger)
        elif type(current) is _OwnedFailureLedger:
            if (any(type(items) is not tuple for items in
                    (current.errors, current.generated, current.history, current.external,
                     current.custody, current.consumed))
                    or not _owned_is(current.primary, BaseException)
                    or type(current.generation) is not int or current.generation < 0
                    or any(not _owned_is(error, BaseException) for error in current.errors)
                    or any(not _owned_is(group, BaseExceptionGroup) for group in current.generated)
                    or any(not _owned_is(error, BaseException) for error in current.external)
                    or any(type(item) not in (_OwnedFailureLedger, _OwnedProvenance)
                           for item in current.history)
                    or any(type(item) not in (_OwnedFailureLedger, _OwnedProvenance,
                                             _OwnedTransportProjection) for item in current.custody)
                    or (current.transport is not None
                        and type(current.transport) is not _OwnedTransportProjection)):
                raise _OwnedProvenanceUnsupported()
            _owned_validate_consumed(current.consumed)
            if (current.transport is not None
                    and (current.transport.primary is None
                         or not _owned_is(current.primary, BaseExceptionGroup)
                         or not any(current.primary is group for group in current.generated))):
                raise _OwnedProvenanceUnsupported()
            edges.extend(current.history)
            edges.extend(current.custody)
            if current.transport is not None:
                edges.append(current.transport)
        elif type(current) is _OwnedTransportProjection:
            if (any(type(items) is not tuple for items in
                    (current.originals, current.generated, current.consumed, current.custody))
                    or (current.primary is not None and not _owned_is(current.primary, BaseException))
                    or any(not _owned_is(error, BaseException) for error in current.originals)
                    or any(not _owned_is(group, BaseExceptionGroup) for group in current.generated)
                    or any(type(item) not in (_OwnedFailureLedger, _OwnedProvenance)
                           for item in current.custody)
                    or any(any(error is old for old in current.originals[:index])
                           for index, error in enumerate(current.originals))):
                raise _OwnedProvenanceUnsupported()
            _owned_validate_consumed(current.consumed)
            if (any(any(error is capsule for capsule in current.consumed)
                    for error in current.originals)
                    or any(any(error is group for group in current.generated)
                           for error in current.originals)
                    or (current.primary is None
                        and any(_owned_semantic_leaves(error, consumed=current.consumed)
                                for error in current.originals))
                    or (current.primary is not None
                        and (not any(current.primary is error for error in current.originals)
                             or not _owned_semantic_leaves(current.primary, consumed=current.consumed)))):
                raise _OwnedProvenanceUnsupported()
            edges.extend(current.custody)
        else:
            raise _OwnedProvenanceUnsupported()
        active.add(identity)
        pending.append((current, True))
        pending.extend((edge, False) for edge in reversed(edges))


def _owned_genuine_record(record, error):
    """Semantic ownership requires exact private type, owner and valid history."""
    if type(record) is not _OwnedProvenance or record.presented is not error:
        return False
    _owned_history_nodes((record,))
    return True


def _owned_native_records(error, entries):
    records = []
    for key, value in entries:
        if _owned_genuine_record(value, error):
            _owned_add(records, value)
    return records


def _owned_traceback_records(error, *, semantic=True):
    """Semantic ownership is qualified; sanitation also discovers foreign records."""
    records = []
    trace = _ERROR_TB.__get__(error, type(error))
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_code is _resolve_owned.__code__:
            record = frame.f_locals.get("provenance")
            if semantic:
                if _owned_genuine_record(record, error):
                    _owned_add(records, record)
            elif type(record) is _OwnedProvenance:
                _owned_history_nodes((record,))
                _owned_add(records, record)
        trace = trace.tb_next
    return records


def _owned_records(error):
    """Owner-qualified native records, then genuine traceback migration evidence."""
    native, entries = _owned_instance_dict(error)
    records = _owned_native_records(error, entries)
    for record in _owned_traceback_records(error):
        _owned_add(records, record)
    return records


def _owned_reachable_records(error):
    """Sanitation reachability is broader than semantic ownership.

    A valid Q record stored under P remains foreign semantic data, but its
    known private error graph is physically reachable and must be sanitized.
    No other foreign values or arbitrary attributes are inspected.
    """
    native, entries = _owned_instance_dict(error)
    records = []
    for key, value in entries:
        if type(value) in (_OwnedProvenance, _OwnedFailureLedger, _OwnedTransportProjection):
            _owned_validate_records((value,))
            _owned_add(records, value)
    for record in _owned_traceback_records(error, semantic=False):
        _owned_add(records, record)
    return records


def _owned_merge_history(roots, primary, *, advance=False, external=()):
    errors, generated, protected, generation = [], [], list(external), 0
    history, custody, consumed = [], [], []
    transport = None
    for root in roots:
        _owned_add(history, root)
    for root in history:
        ledger = root.ledger if type(root) is _OwnedProvenance else root
        if type(ledger) is _OwnedFailureLedger and ledger.primary is primary:
            transport = ledger.transport
            break
    for current in _owned_history_nodes(history):
        if type(current) is _OwnedFailureLedger:
            for original in current.errors:
                _owned_add(errors, original)
            for group in current.generated:
                _owned_add(generated, group)
            for original in current.external:
                _owned_add(protected, original)
            for record in current.custody:
                _owned_add(custody, record)
            for capsule in current.consumed:
                _owned_add(consumed, capsule)
            generation = max(generation, current.generation)
    _owned_add(errors, primary)
    # A generated historical presentation is never promoted into an original.
    errors = [error for error in errors if not any(error is group for group in generated)]
    return _OwnedFailureLedger(errors, primary, generated, generation + int(advance), history, protected,
                               tuple(custody), tuple(consumed), transport)


def _owned_recover(error):
    if error is None:
        return None
    try:
        records = _owned_records(error)
    except BaseException:
        # Unsupported native storage is explicit private control flow, not a
        # claim of lifetime recovery. Keep physical-request cleanup possible.
        return _OwnedFailureLedger((error, _OwnedProvenanceUnsupported()), error)
    if not records:
        return None
    return _owned_merge_history(records, records[0].ledger.primary)


def _owned_slot(error, native, entries, *, reuse):
    if reuse:
        for key, value in entries:
            if _owned_genuine_record(value, error):
                return key
    index = 0
    while True:
        key = _OWNED_PROVENANCE_KEY + "_" + str(index)
        if not dict.__contains__(native, key):
            return key
        index += 1


def _owned_tag(record):
    """Store merged owned-delivery history; never call on external originals."""
    try:
        _owned_history_nodes((record,))
        native, entries = _owned_instance_dict(record.presented)
        records = _owned_records(record.presented)
        ledger = _owned_merge_history((record, *records), record.ledger.primary, advance=True)
        stored = _OwnedProvenance(record.presented, ledger)
        key = _owned_slot(record.presented, native, entries, reuse=True)
        dict.__setitem__(native, key, stored)
        return stored
    except BaseException:
        return None


def _owned_persist_before_redaction(error, records):
    """Migrate historical records before losing traceback discovery evidence.

    Existing original tags are immutable snapshots and stay untouched. Missing
    historical records get new collision-free string slots, never parent tags.
    """
    native, entries = _owned_instance_dict(error)
    native_records = _owned_native_records(error, entries)
    durable = _owned_history_nodes(native_records)
    for record in records:
        if not _owned_genuine_record(record, error):
            continue
        if not any(record is item for item in durable):
            native, entries = _owned_instance_dict(error)
            key = _owned_slot(error, native, entries, reuse=False)
            dict.__setitem__(native, key, record)
            durable.extend(_owned_history_nodes((record,)))


class _WorkerOutcome:
    """Private continuation only, including payload-bearing results/tracebacks."""

    __slots__ = ("value", "error", "_ledger")

    def __init__(self, value=None, error=None):
        if error is not None and value is not None:
            raise ValueError("worker outcome has conflicting results")
        self.value, self.error = value, error
        self._ledger = _owned_recover(error)

    def __repr__(self):
        return "<_WorkerOutcome REDACTED private>"


class _OwnedOutcomeView:
    """Read-only owner snapshot, NOT a provenance or semantic-history record."""

    __slots__ = ("_value", "_error", "_captured_ledger")

    def __init__(self, value, error, ledger):
        try:
            object.__getattribute__(self, "_value")
        except AttributeError:
            pass
        else:
            raise TypeError("owned outcome view is immutable")
        valid = False
        try:
            if ((error is None or _owned_is(error, BaseException))
                    and (ledger is None or type(ledger) is _OwnedFailureLedger)):
                if ledger is not None:
                    _owned_validate_records((ledger,))
                valid = True
        except BaseException:
            pass
        if not valid:
            raise TypeError("owned outcome view unsupported")
        object.__setattr__(self, "_value", value)
        object.__setattr__(self, "_error", error)
        object.__setattr__(self, "_captured_ledger", ledger)

    @property
    def value(self):
        return self._value

    @property
    def error(self):
        return self._error

    @property
    def _ledger(self):
        return self._captured_ledger

    def __setattr__(self, name, value):
        raise TypeError("owned outcome view is immutable")

    def __delattr__(self, name):
        raise TypeError("owned outcome view is immutable")

    def __repr__(self):
        return "<_OwnedOutcomeView REDACTED private>"

    def __reduce__(self):
        return _owned_inert_provenance_marker, ()


def _owned_outcome_snapshot(outcome) -> _OwnedOutcomeView:
    if type(outcome) is not _WorkerOutcome:
        raise TypeError("owned outcome snapshot unsupported")
    fields = None
    try:
        fields = (outcome.value, outcome.error, outcome._ledger)
    except BaseException:
        pass
    if fields is None:
        raise TypeError("owned outcome snapshot unsupported")
    return _OwnedOutcomeView(*fields)


def _owned_outcome_restore(view) -> _WorkerOutcome:
    if type(view) is not _OwnedOutcomeView:
        raise TypeError("owned outcome restore unsupported")
    valid = False
    try:
        value, error, ledger = view.value, view.error, view._ledger
        if ((error is None or _owned_is(error, BaseException))
                and (ledger is None or type(ledger) is _OwnedFailureLedger)):
            if ledger is not None:
                _owned_validate_records((ledger,))
            valid = True
    except BaseException:
        pass
    if not valid:
        raise TypeError("owned outcome restore unsupported")
    # __init__ would recover current native tags and reject value+error. Neither
    # is permitted here: this is an exact-reference owner-boundary restoration.
    outcome = _WorkerOutcome.__new__(_WorkerOutcome)
    outcome.value, outcome.error, outcome._ledger = value, error, ledger
    return outcome


def _capture_worker(function, /, *args, **kwargs):
    try:
        return _WorkerOutcome(value=function(*args, **kwargs))
    except BaseException as error:
        return _WorkerOutcome(error=error)
    finally:
        function = args = kwargs = None


async def _capture_async(awaitable):
    try:
        return _WorkerOutcome(value=await awaitable)
    except BaseException as error:
        return _WorkerOutcome(error=error)
    finally:
        awaitable = None


def _owned_reaches(error, target):
    pending, seen = [error], []
    while pending:
        current = pending.pop()
        if current is target:
            return True
        if any(current is item for item in seen):
            continue
        seen.append(current)
        if _owned_is(current, BaseExceptionGroup):
            pending.extend(_GROUP_CHILDREN.__get__(current, type(current)))
        _owned_add(pending, _ERROR_CAUSE.__get__(current, type(current)))
        _owned_add(pending, _ERROR_CONTEXT.__get__(current, type(current)))
    return False


def _owned_leaves(error):
    # Legacy callers have supplied no successful-take evidence. Do not infer it
    # from capsule flags; transport paths pass their explicit tuple below.
    return _owned_semantic_leaves(error, consumed=())


def _owned_semantic_leaves(error, *, consumed):
    """Native group leaves, excluding ONLY explicitly authorized taken identities."""
    _owned_validate_consumed(consumed)
    if not _owned_is(error, BaseException):
        raise _OwnedProvenanceUnsupported()
    pending, seen, leaves = [error], [], []
    while pending:
        current = pending.pop()
        if any(current is old for old in seen):
            continue
        seen.append(current)
        if any(current is capsule for capsule in consumed):
            continue
        if _owned_is(current, BaseExceptionGroup):
            pending.extend(reversed(_GROUP_CHILDREN.__get__(current, type(current))))
        else:
            leaves.append(current)
    return leaves


def _owned_branches(originals, *, consumed=()):
    """Whole disjoint original groups first; overlapping groups stay in ledger.

    Uncovered original leaves complete the presentation. This is deliberately
    not a claim that flattening preserves an omitted group's identity.
    """
    branches, covered = [], []
    for original in originals:
        if _owned_is(original, BaseExceptionGroup):
            leaves = _owned_semantic_leaves(original, consumed=consumed)
            if leaves and not any(any(leaf is item for item in covered) for leaf in leaves):
                branches.append(original)
                covered.extend(leaves)
    for original in originals:
        for leaf in _owned_semantic_leaves(original, consumed=consumed):
            if not any(leaf is item for item in covered):
                branches.append(leaf)
                covered.append(leaf)
    return branches


def _settle_owned(outcome, *, primary=None, secondary=()):
    """Union lifetime provenance, selecting semantic primary without losing branches."""
    errors, generated, generation = [], [], 0
    new_generated = []
    history, external, custody, consumed = [], [], [], []
    candidate_transport = selected_transport = None
    transport_contributor = False

    def import_ledger(ledger):
        nonlocal generation, transport_contributor
        if ledger is not None:
            _owned_add(history, ledger)
            for current in _owned_history_nodes((ledger,)):
                if type(current) is _OwnedFailureLedger:
                    for original in current.errors:
                        _owned_add(errors, original)
                    for group in current.generated:
                        _owned_add(generated, group)
                    for original in current.external:
                        _owned_add(external, original)
                    for record in current.custody:
                        _owned_add(custody, record)
                    for capsule in current.consumed:
                        _owned_add(consumed, capsule)
                    transport_contributor = (transport_contributor or current.transport is not None
                                             or bool(current.custody) or bool(current.consumed))
                    generation = max(generation, current.generation)

    def import_error(error):
        nonlocal candidate_transport, transport_contributor
        candidate_transport = None
        if error is None:
            return None
        recovered = _owned_recover(error)
        import_ledger(recovered)
        if recovered is not None:
            candidate_transport = recovered.transport
        # Foreign known records are physical contributors, never semantic seeds.
        try:
            reachable = _owned_reachable_records(error)
        except BaseException:
            if transport_contributor:
                raise _OwnedProvenanceUnsupported() from None
            reachable = ()
        for record in reachable:
            _owned_add(custody, record)
            if type(record) is _OwnedTransportProjection:
                transport_contributor = True
                continue
            for current in _owned_history_nodes((record,)):
                if type(current) is _OwnedFailureLedger:
                    transport_contributor = (transport_contributor or current.transport is not None
                                             or bool(current.custody) or bool(current.consumed))
        if recovered is None:
            if not any(error is item for item in generated):
                _owned_add(errors, error)
            return error
        return recovered.primary

    # Carrier snapshot selects its branch's primary; newer tags add history,
    # never silently replace that selection or discard disconnected branches.
    import_ledger(outcome._ledger)
    recovered_primary = import_error(outcome.error)
    selected = outcome._ledger.primary if outcome._ledger is not None else recovered_primary
    selected_transport = outcome._ledger.transport if outcome._ledger is not None else candidate_transport
    transport_primary = selected
    inherited_transport = selected_transport
    if primary is not None:
        selected = import_error(primary)
        selected_transport = candidate_transport
        if primary is outcome.error and outcome._ledger is not None:
            selected = outcome._ledger.primary
            selected_transport = outcome._ledger.transport
        if (any(selected is original for original in external)
                and transport_primary is not None
                and not any(transport_primary is original for original in external)
                and not _owned_is(primary, asyncio.CancelledError)):
            # Historical external primary P is data, not a replacement for the
            # fresh transport envelope E that imported its immutable history.
            selected = transport_primary
            selected_transport = inherited_transport
    for error in secondary:
        if type(error) is _WorkerOutcome:
            import_ledger(error._ledger)
            candidate = import_error(error.error)
            if error._ledger is not None:
                candidate = error._ledger.primary
                candidate_transport = error._ledger.transport
        else:
            candidate = import_error(error)
        if selected is None:
            selected = candidate
            selected_transport = candidate_transport
    if selected is None:
        return outcome
    _owned_add(errors, selected)
    cause = _ERROR_CAUSE.__get__(selected, type(selected))
    if cause is not None and not any(cause is item for item in generated):
        import_error(cause)
    errors = [error for error in errors if not any(error is group for group in generated)]

    if transport_contributor:
        return _owned_settle_transport(
            outcome, selected, errors, generated, generation, history, external,
            custody, tuple(consumed), selected_transport)

    primary_leaves = _owned_semantic_leaves(selected, consumed=())
    fatal = any(not _owned_is(leaf, Exception)
                and not any(leaf is item for item in primary_leaves)
                 for original in errors for leaf in _owned_semantic_leaves(original, consumed=()))
    if fatal:
        branches = _owned_branches([selected, *(e for e in errors if e is not selected)])
        presented = BaseExceptionGroup("owned operation control-flow collision", branches)
        _owned_add(generated, presented)
        new_generated.append(presented)
    else:
        safe = [error for error in errors if error is not selected
                and not _owned_reaches(error, selected)]
        branches = _owned_branches(safe)
        if branches and (cause is None or not _owned_reaches(cause, selected)):
            linked = (branches[0] if len(branches) == 1 else
                      BaseExceptionGroup("owned cleanup failed", branches))
            if len(branches) > 1:
                _owned_add(generated, linked)
                new_generated.append(linked)
            _ERROR_CAUSE.__set__(selected, linked)
            _ERROR_SUPPRESS.__set__(selected, True)
        presented = selected
    ledger = _OwnedFailureLedger(errors, selected, generated, generation, history, external)
    stored = _owned_tag(_OwnedProvenance(presented, ledger))
    if stored is None:
        _owned_add(errors, _OwnedProvenanceUnsupported())
        ledger = _OwnedFailureLedger(errors, selected, generated, generation + 1, history, external)
    else:
        ledger = stored.ledger
    settled = _WorkerOutcome(error=presented)
    settled._ledger = ledger
    for group in new_generated:
        if group is not presented:
            if _owned_tag(_OwnedProvenance(group, ledger)) is None:
                settled._ledger = _OwnedFailureLedger(
                    (*ledger.errors, _OwnedProvenanceUnsupported()), selected,
                    ledger.generated, ledger.generation + 1, (ledger,), ledger.external)
    return settled


def _owned_settle_transport(outcome, selected, errors, generated, generation, history,
                            external, custody, consumed, transport):
    """Transport participation forbids tagging/chaining ANY original or old E."""
    originals = [error for error in errors
                 if _owned_semantic_leaves(error, consumed=consumed)]
    if not _owned_semantic_leaves(selected, consumed=consumed):
        selected = originals[0] if originals else None
        transport = None
    if selected is None:
        settled = _WorkerOutcome(value=outcome.value)
        # Private normalization may retain an existing empty semantic snapshot;
        # the parent transport builder deliberately attaches NO success ledger.
        if outcome._ledger is not None:
            settled._ledger = _OwnedFailureLedger(
                (), outcome._ledger.primary, tuple(generated), generation,
                tuple(history), tuple(external), tuple(custody), consumed)
        return settled
    ordered = [selected, *(error for error in originals if error is not selected)]
    branches = _owned_branches(ordered, consumed=consumed)
    presented = BaseExceptionGroup("owned transport settlement failed", branches)
    _owned_add(generated, presented)
    ledger = _OwnedFailureLedger(
        tuple(originals), selected, tuple(generated), generation, tuple(history),
        tuple(external), tuple(custody), consumed, transport)
    # Only this newly allocated presentation receives a native provenance slot.
    record = _OwnedProvenance(presented, ledger)
    native, entries = _owned_instance_dict(presented)
    key = _owned_slot(presented, native, entries, reuse=False)
    dict.__setitem__(native, key, record)
    settled = _WorkerOutcome(error=presented)
    settled._ledger = ledger
    return settled


def _resolve_owned(outcome, *, primary=None, secondary=()):
    settled = _settle_owned(outcome, primary=primary, secondary=secondary)
    if settled.error is not None:
        presented = settled.error
        # Local record remains migration evidence, not the sole authority after
        # successful native storage. Foreign string slots are never overwritten.
        provenance = _OwnedProvenance(presented, settled._ledger)
        stored = _owned_tag(provenance)
        if stored is not None:
            provenance = stored
    return _emit_prepared_owned(settled)


def _emit_prepared_owned(outcome):
    if outcome.error is None:
        return outcome.value
    presented = outcome.error
    saved_context = _ERROR_CONTEXT.__get__(presented, type(presented))
    try:
        raise presented
    except BaseException as delivered:
        if delivered is presented:
            new_context = _ERROR_CONTEXT.__get__(presented, type(presented))
            if (new_context is not saved_context and new_context is not None
                    and _owned_reaches(new_context, presented)):
                _ERROR_CONTEXT.__set__(presented, saved_context)
        raise


class _NeutralBoundarySentinel(BaseException):
    __slots__ = ()


class _NeutralBoundaryResult:
    """Explicit roles: value, sanitizedOriginal, sanitizeFailed; never parent state."""

    __slots__ = ("role", "value")

    def __init__(self, role, value=None):
        self.role, self.value = role, value

    def __repr__(self):
        return "<_NeutralBoundaryResult REDACTED private>"


def _project_owned_transport(outcome, *, histories, consumed) -> tuple[_WorkerOutcome, _OwnedTransportProjection]:
    """Normalize private carriers without exporting their successful payload."""
    if (type(outcome) is not _WorkerOutcome or type(histories) is not tuple
            or type(consumed) is not tuple):
        raise _OwnedProvenanceUnsupported()
    _owned_validate_consumed(consumed)
    originals, generated, custody, semantic, authorized = [], [], [], [], list(consumed)
    candidates = []
    selected = selected_transport = None
    generation = 0

    def import_ledger(ledger):
        nonlocal generation
        if ledger is None:
            return
        if type(ledger) is not _OwnedFailureLedger:
            raise _OwnedProvenanceUnsupported()
        _owned_add(custody, ledger)
        for current in _owned_history_nodes((ledger,)):
            if type(current) is not _OwnedFailureLedger:
                continue
            for original in current.errors:
                _owned_add(originals, original)
            _owned_add(originals, current.primary)
            for group in current.generated:
                _owned_add(generated, group)
            for capsule in current.consumed:
                _owned_add(authorized, capsule)
            generation = max(generation, current.generation)
        _owned_add(semantic, ledger)

    def import_carrier(carrier):
        if type(carrier) is not _WorkerOutcome:
            raise _OwnedProvenanceUnsupported()
        if carrier.error is not None and not _owned_is(carrier.error, BaseException):
            raise _OwnedProvenanceUnsupported()
        if carrier.error is not None and carrier.value is not None:
            raise _OwnedProvenanceUnsupported()
        import_ledger(carrier._ledger)
        primary = carrier._ledger.primary if carrier._ledger is not None else carrier.error
        transport = carrier._ledger.transport if carrier._ledger is not None else None
        if carrier.error is not None:
            # Owner-qualified records alone add semantics. Foreign recognized
            # records are retained by physical closure, never imported here.
            records = _owned_records(carrier.error)
            for record in records:
                _owned_add(custody, record)
                import_ledger(record.ledger)
            if carrier._ledger is None and records:
                primary, transport = records[0].ledger.primary, records[0].ledger.transport
            for record in _owned_reachable_records(carrier.error):
                # Projections directly stored on an original remain reachable
                # through that original, not as a forbidden projection->projection
                # custody edge. They have no semantic import authority.
                if type(record) is not _OwnedTransportProjection:
                    _owned_add(custody, record)
            if not any(carrier.error is group for group in generated):
                _owned_add(originals, carrier.error)
        candidates.append((primary, transport))

    import_carrier(outcome)
    for historical in histories:
        if type(historical) is _OwnedFailureLedger:
            # Closed caller captured this semantic snapshot from a validated
            # live carrier. Later native-tag replacement/removal cannot revoke it.
            import_ledger(historical)
            candidates.append((historical.primary, historical.transport))
        elif type(historical) is _OwnedProvenance:
            _owned_validate_records((historical,))
            _owned_add(custody, historical)
            # Supplied provenance is physical custody ONLY. Any owner-qualified
            # recovery happened before the caller captured a semantic ledger.
        else:
            raise _OwnedProvenanceUnsupported()
    authorized = tuple(authorized)
    _owned_validate_consumed(authorized)
    # Validate every physical record before trusting the normalized snapshot.
    _owned_validate_records(tuple(custody))
    originals = [error for error in originals
                 if not any(error is group for group in generated)
                 and not any(error is capsule for capsule in authorized)]
    surviving = [error for error in originals
                 if _owned_semantic_leaves(error, consumed=authorized)]
    for primary, transport in candidates:
        if primary is not None and _owned_semantic_leaves(primary, consumed=authorized):
            selected, selected_transport = primary, transport
            break
    if selected is None and surviving:
        selected = surviving[0]
    designated = selected
    if selected_transport is not None:
        designated = selected_transport.primary
    if designated is not None and not _owned_semantic_leaves(designated, consumed=authorized):
        designated = None
    if designated is not None and not any(designated is original for original in originals):
        if any(designated is group for group in generated):
            designated = surviving[0] if surviving else None
        else:
            _owned_add(originals, designated)
    if not surviving:
        selected = designated = selected_transport = None
    elif designated is None:
        designated = surviving[0]
    # Freeze delivery-frame migration evidence before sanitation removes ANY
    # traceback. Physical discovery never promotes foreign records semantically.
    physical = (*originals, *generated, *authorized, *custody)
    physical_errors, physical_records = _owned_error_history_closure(physical)
    for record in physical_records:
        _owned_add(custody, record)
    projection = _OwnedTransportProjection(
        designated, tuple(originals), tuple(generated), authorized, tuple(custody))
    if selected is None:
        normalized = _WorkerOutcome(value=outcome.value)
    else:
        normalized = _WorkerOutcome(error=selected)
        normalized._ledger = _OwnedFailureLedger(
            tuple(originals), selected, tuple(generated), generation, tuple(semantic), (),
            (projection, *custody), authorized, selected_transport)
    return normalized, projection


def _sanitize_owned_transport(projection) -> _NeutralBoundaryResult:
    """Traceback-only mutation of the complete known physical projection graph."""
    clean = False
    errors = records = None
    try:
        if type(projection) is not _OwnedTransportProjection:
            raise _OwnedProvenanceUnsupported()
        _owned_validate_records((projection,))
        errors, records = _owned_error_history_closure((projection,))
        for error in errors:
            _ERROR_TB.__set__(error, None)
        clean = all(_ERROR_TB.__get__(error, type(error)) is None for error in errors)
    except BaseException:
        # No original, record, traceback or sanitizer failure in the result.
        pass
    finally:
        projection = errors = records = error = None
    return _NeutralBoundaryResult("value" if clean else "sanitizeFailed", None)


def _owned_parent_transport_envelope(projection, *, value=None) -> _WorkerOutcome:
    """Build only from a fully sanitized projection; write only the fresh E."""
    result = None
    try:
        if type(projection) is not _OwnedTransportProjection:
            raise _OwnedProvenanceUnsupported()
        _owned_validate_records((projection,))
        errors, records = _owned_error_history_closure((projection,))
        if any(_ERROR_TB.__get__(error, type(error)) is not None for error in errors):
            raise _OwnedProvenanceUnsupported()
        if projection.primary is None:
            result = _WorkerOutcome(value=value)
        else:
            branches = _owned_branches(projection.originals, consumed=projection.consumed)
            envelope = BaseExceptionGroup("owned neutral transport failed", branches)
            ledger = _OwnedFailureLedger(
                projection.originals, envelope, (*projection.generated, envelope), 0,
                (), projection.originals, (projection, *projection.custody),
                projection.consumed, projection)
            record = _OwnedProvenance(envelope, ledger)
            native, entries = _owned_instance_dict(envelope)
            key = _owned_slot(envelope, native, entries, reuse=False)
            dict.__setitem__(native, key, record)
            result = _WorkerOutcome(error=envelope)
            result._ledger = ledger
    except BaseException:
        pass
    finally:
        projection = value = errors = records = branches = envelope = ledger = record = native = entries = None
    # Construct the fixed fallback AFTER leaving the active failure handler.
    if result is None:
        return _WorkerOutcome(error=RuntimeError("owned transport construction failed"))
    return result


def _owned_transport_disposition(outcome) -> _OwnedTransportDisposition:
    """Classify filtered semantic originals; never return an original to raise."""
    if (type(outcome) is not _WorkerOutcome
            or (outcome.error is not None and not _owned_is(outcome.error, BaseException))
            or (outcome.error is not None and outcome.value is not None)):
        raise _OwnedProvenanceUnsupported()
    ledger = outcome._ledger
    if ledger is None and outcome.error is not None:
        records = _owned_records(outcome.error)
        ledger = _owned_merge_history(records, records[0].ledger.primary) if records else None
    consumed, originals, transport = (), (), None
    if ledger is not None:
        _owned_validate_records((ledger,))
        authorized, originals, generated = [], [], []
        for current in _owned_history_nodes((ledger,)):
            if type(current) is not _OwnedFailureLedger:
                continue
            for capsule in current.consumed:
                _owned_add(authorized, capsule)
            for original in (*current.errors, current.primary):
                _owned_add(originals, original)
            for group in current.generated:
                _owned_add(generated, group)
        consumed = tuple(authorized)
        originals = [error for error in originals if not any(error is group for group in generated)]
        # This explicit root ref alone designates original control flow. History
        # or custody containing a projection cannot install root authority.
        transport = ledger.transport
    elif outcome.error is not None:
        originals = (outcome.error,)
    semantic_primary = ledger.primary if ledger is not None else outcome.error
    if (semantic_primary is not None and _owned_is(semantic_primary, asyncio.CancelledError)
            and _owned_semantic_leaves(semantic_primary, consumed=consumed)):
        return _OwnedTransportDisposition("cancel")
    if transport is not None and transport.primary is not None:
        if (_owned_is(transport.primary, asyncio.CancelledError)
                and _owned_semantic_leaves(transport.primary, consumed=consumed)):
            return _OwnedTransportDisposition("cancel")
    leaves = []
    for original in originals:
        for leaf in _owned_semantic_leaves(original, consumed=consumed):
            _owned_add(leaves, leaf)
    if any(_owned_is(leaf, KeyboardInterrupt) for leaf in leaves):
        return _OwnedTransportDisposition("interrupt")
    for leaf in leaves:
        if _owned_is(leaf, SystemExit):
            code = SystemExit.__dict__["code"].__get__(leaf, type(leaf))
            if type(code) is bool:
                code = int(code)
            elif code is not None and type(code) not in (int, str):
                code = 1
            return _OwnedTransportDisposition("exit", code)
    return _OwnedTransportDisposition("ordinary")


def _owned_error_history_closure(roots, *, semantic=False):
    """Identity closure; physical sanitation and semantic ownership stay separate."""
    pending, seen, errors, records = list(reversed(roots)), [], [], []
    current = cause = context = None
    try:
        while pending:
            current = pending.pop()
            if current is None or any(current is item for item in seen):
                continue
            seen.append(current)
            if _owned_is(current, BaseException):
                errors.append(current)
                # Discover native and delivery-TB records BEFORE redaction.
                discovered = (_owned_records(current) if semantic else
                              _owned_reachable_records(current))
                pending.extend(reversed(discovered))
                cause = _ERROR_CAUSE.__get__(current, type(current))
                context = _ERROR_CONTEXT.__get__(current, type(current))
                _owned_add(pending, cause)
                _owned_add(pending, context)
                if _owned_is(current, BaseExceptionGroup):
                    pending.extend(reversed(_GROUP_CHILDREN.__get__(current, type(current))))
            elif type(current) is _OwnedProvenance:
                _owned_history_nodes((current,))
                records.append(current)
                pending.append(current.presented)
                pending.append(current.ledger)
            elif type(current) is _OwnedFailureLedger:
                _owned_history_nodes((current,))
                pending.append(current.primary)
                pending.extend(reversed(current.errors))
                pending.extend(reversed(current.generated))
                pending.extend(reversed(current.external))
                pending.extend(reversed(current.history))
                pending.extend(reversed(current.custody))
                pending.extend(reversed(current.consumed))
                _owned_add(pending, current.transport)
            elif type(current) is _OwnedTransportProjection:
                _owned_validate_records((current,))
                _owned_add(pending, current.primary)
                pending.extend(reversed(current.originals))
                pending.extend(reversed(current.generated))
                pending.extend(reversed(current.consumed))
                pending.extend(reversed(current.custody))
            else:
                raise _OwnedProvenanceUnsupported()
        return errors, records
    finally:
        roots = current = cause = context = discovered = None
        pending.clear()
        seen.clear()


def _sanitize_neutral_original(raw, sentinel):
    """User-approved recursive traceback redaction, including pre-existing traces.

    Preserve original identities, meaningful causes/contexts and group children.
    Remove only this adapter's sentinel links. This does not scrub error args or
    custom attributes, nor repair external hostile concurrent mutation.
    """
    errors = records = current = cause = context = None
    try:
        errors, records = _owned_error_history_closure((raw, sentinel))
        # Two phases: persist ALL discovered lifetime history before clearing
        # ANY traceback. Existing original tags stay immutable and unchanged.
        for current in errors:
            # A foreign native binding is not migration authority. Genuine
            # delivery-frame records migrate only to their OWN presented error.
            historical = _owned_traceback_records(current, semantic=False)
            for record in historical:
                _owned_persist_before_redaction(record.presented, (record,))
        for current in errors:
            cause = _ERROR_CAUSE.__get__(current, type(current))
            context = _ERROR_CONTEXT.__get__(current, type(current))
            _ERROR_TB.__set__(current, None)
            if current is sentinel:
                _ERROR_CAUSE.__set__(current, None)
                _ERROR_CONTEXT.__set__(current, None)
            else:
                if cause is sentinel:
                    _ERROR_CAUSE.__set__(current, None)
                if context is sentinel:
                    _ERROR_CONTEXT.__set__(current, None)
        if any(_ERROR_TB.__get__(error, type(error)) is not None for error in errors):
            return False
        return True
    except BaseException:
        # Unsupported sanitation has no dirty original in its return value.
        return False
    finally:
        raw = sentinel = current = cause = context = None
        errors = records = historical = record = None


def _owned_parent_envelope(original):
    """Read-only snapshot of sanitized external history; only E gets new tags."""
    errors = records = envelope = ledger = stored = None
    try:
        errors, records = _owned_error_history_closure((original,), semantic=True)
        if any(_ERROR_TB.__get__(error, type(error)) is not None for error in errors):
            return None
        envelope = BaseExceptionGroup("owned neutral transport failed", [original])
        seed = _OwnedFailureLedger((envelope,), envelope, history=records, external=errors)
        ledger = _owned_merge_history((seed,), envelope)
        stored = _owned_tag(_OwnedProvenance(envelope, ledger))
        if stored is not None:
            return envelope
    except BaseException:
        # No dirty original or failed-storage exception crosses to the parent.
        pass
    finally:
        original = errors = records = envelope = ledger = stored = None
    return None


def _neutral_method_call(receiver, method_name, args, kwargs):
    """Fixed internal method names only; lookup AND invocation run in adapter."""
    method = None
    try:
        method = getattr(receiver, method_name)
        return method(*args, **kwargs)
    finally:
        receiver = method_name = args = kwargs = method = None


def _neutral_empty_context_method_call(receiver, method_name, args, kwargs):
    """Submit/register lookup and invocation both occur in an empty Context."""
    try:
        return Context().run(_neutral_method_call, receiver, method_name, args, kwargs)
    finally:
        receiver = method_name = args = kwargs = None


def _neutral_boundary_call(operation, args, kwargs):
    """Synchronous adapter for NEUTRAL operands only, including returned errors.

    Never pass request functions/arguments/contexts, cancellation callbacks or
    parent state. An empty Context alone does not mask an inherited active
    exception: the fresh, cleared sentinel does that separately.
    """
    sentinel = _NeutralBoundarySentinel()
    raw = sanitized_original = value = None
    role = "value"
    try:
        try:
            raise sentinel
        except _NeutralBoundarySentinel:
            _ERROR_TB.__set__(sentinel, None)
            _ERROR_CAUSE.__set__(sentinel, None)
            _ERROR_CONTEXT.__set__(sentinel, None)
            try:
                value = operation(*args, **kwargs)
            except BaseException as caught:
                raw = caught
            if raw is None and _owned_is(value, BaseException):
                raw, value = value, None
            if raw is not None:
                if _sanitize_neutral_original(raw, sentinel):
                    sanitized_original, raw = raw, None
                    role = "sanitizedOriginal"
                else:
                    raw = value = None
                    role = "sanitizeFailed"
            elif not _sanitize_neutral_original(None, sentinel):
                value = None
                role = "sanitizeFailed"
        # Leave the sentinel's active except state BEFORE constructing a return
        # carrier. Parent-raised envelopes are allocated only by the caller.
        return _NeutralBoundaryResult(
            role, sanitized_original if role == "sanitizedOriginal" else value)
    finally:
        operation = args = kwargs = raw = sanitized_original = value = sentinel = None


class _OwnedFatalCapsule(BaseException):
    """Private framework transport, not protection against frame inspection.

    Raise only at a clean framework boundary, outside an active except block.
    External code can subsequently chain exceptions onto any raised object.
    """

    __slots__ = ("_original", "_consumed")

    def __init__(self, private_outcome):
        super().__init__()
        self._original = private_outcome
        self._consumed = False

    def __repr__(self):
        return "<_OwnedFatalCapsule private>"

    __str__ = __repr__


def _take_owned_fatal(capsule, trusted_boundary):
    """Internal boundary convention only; this is not a security capability."""
    if not trusted_boundary or not _owned_is(capsule, _OwnedFatalCapsule):
        raise ValueError("owned fatal requires an internal boundary")
    if capsule._consumed:
        raise RuntimeError("owned fatal already consumed")
    capsule._consumed = True
    outcome, capsule._original = capsule._original, None
    return outcome


class _OwnedTicket:
    """One launch/transfer/retirement owner; notification is never authority.

    Abort is not retirement. A neutral, irreversibly aborted bootstrap may still
    belong to the existing executor. Thread launchers retain and join the actual
    Thread themselves; this predicate is request cleanup, not a Thread join.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._retirement = threading.Event()
        self._driver_claimed = False
        self._started = False
        self._aborted = False
        self._published = False
        self._retired = False
        self._consumed = False
        self._payload = None
        self._outcome = None
        self._notifications = []

    def __repr__(self):
        return "<_OwnedTicket private>"

    def snapshot(self):
        with self._condition:
            return {"started": self._started, "aborted": self._aborted,
                    "retired": self._retired, "published": self._published}

    def publish(self, context, function, args, kwargs=None):
        """True only for the sole, atomic transfer to an already-started driver."""
        with self._condition:
            if (not self._started or self._aborted or self._retired
                    or self._published):
                return False
            self._payload = (context, function, args, kwargs)
            self._published = True
            # Committed publication intentionally owns the request. A failed
            # ready signal must not strand it: driver waits are bounded polls.
            notification = _capture_worker(self._condition.notify_all)
            if notification.error is not None:
                self._notifications.append(notification.error)
            return True

    def abort(self):
        """Irreversible before transfer; never a claim of driver retirement."""
        with self._condition:
            if self._published or self._retired:
                return False
            self._aborted = True
            self._condition.notify_all()
            return True

    def wait_retired(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + max(0, timeout)
        while True:
            with self._condition:
                if self._retired:
                    return True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            # A broken/unset Event cannot strand a completed predicate. Even
            # an unbounded caller wait rechecks authoritative state every tick.
            self._retirement.wait(0.01 if remaining is None else min(0.01, remaining))

    def take_outcome(self):
        with self._condition:
            if not self._retired or self._consumed:
                raise RuntimeError("owned ticket outcome unavailable")
            self._consumed = True
            outcome, self._outcome = self._outcome, None
            return outcome

    def driver(self):
        # Claim BEFORE the retirement-owner try/finally. A duplicate cannot
        # mutate payload, outcome, predicate, Event or the first driver's work.
        with self._condition:
            if self._driver_claimed:
                return _WorkerOutcome(error=RuntimeError("owned ticket driver rejected"))
            self._driver_claimed = True
        payload = context = function = args = kwargs = outcome = None
        try:
            outcome = _WorkerOutcome()
            with self._condition:
                self._started = True
                startup = _capture_worker(self._condition.notify_all)
                if startup.error is not None:
                    outcome = startup
                    return
                while self._payload is None and not self._aborted:
                    self._condition.wait(0.01)
                if not self._aborted:
                    payload, self._payload = self._payload, None
            if payload is not None:
                context, function, args, kwargs = payload
                payload = None
                if kwargs is None:
                    outcome = _capture_worker(context.run, function, *args)
                else:
                    outcome = _capture_worker(context.run, function, *args, **kwargs)
        except BaseException as error:
            if outcome is None:
                outcome = _WorkerOutcome(error=error)
            else:
                outcome = _settle_owned(outcome, secondary=(error,))
        finally:
            # Clear even a published but unexecuted payload after bootstrap
            # failure. Private outcome/tracebacks may legitimately retain data.
            payload = context = function = args = kwargs = None
            with self._condition:
                self._payload = None
                # Both wake aids run BEFORE the authoritative commit. Waiters
                # recheck under this same lock, so cannot consume early.
                ready = _capture_worker(self._condition.notify_all)
                retired = _capture_worker(self._retirement.set)
                final_errors = [*self._notifications]
                if ready.error is not None:
                    final_errors.append(ready.error)
                if retired.error is not None:
                    final_errors.append(retired.error)
                self._notifications.clear()
                self._outcome = _settle_owned(outcome, secondary=final_errors)
                outcome = None
                startup = ready = retired = final_errors = None
                # Sole authority; every notification failure is already in the
                # final outcome. No subsequent fallible notification or update.
                self._retired = True
        # Default executor transport carries no naked request BaseException.


_YIELDED = object()
_CALLER_CANCEL_DELIVERED = object()
_WAIT_FAILED_BEFOREYIELD = object()


class _CallerDeliveryObserver:
    """Caller-owned synchronous delivery hook; never a worker/transport operand."""

    __slots__ = ("_task", "_publish")

    def __init__(self, task, publish):
        self._task, self._publish = task, publish

    def deliver(self, outcome):
        # Closed handles are inert even outside a running event loop. Check
        # before task lookup, and never invoke a publisher for another Task.
        if self._task is None or self._publish is None:
            return _WorkerOutcome()
        try:
            if asyncio.current_task() is self._task:
                # The publisher may record first delivery before fallible
                # secondary work; preserve its complete failure carrier.
                return _capture_worker(self._publish, outcome)
        except BaseException as error:
            return _WorkerOutcome(error=error)
        return _WorkerOutcome()

    def close(self):
        self._task = self._publish = None


class _OwnedWaitState:
    """Caller cancellation history and one cancellation signal attempt."""

    def __init__(self, cancel=None, primary=None, *, caller_delivery=None):
        self.cancel = cancel
        self.primary = primary
        self.caller_delivery = caller_delivery
        self.first_cancel = None
        self.signalled = False
        self.failures = []
        self.zero_delay = False
        self.wait_failed = False
        self.neutral_originals = []
        self.sanitize_failed = False
        if primary is not None:
            inherited = _owned_recover(primary)
            if inherited is not None:
                self.primary = inherited.primary
                self.fail(primary)  # Retain all inherited presentation history.

    def fail(self, error):
        if error is not None and not any(error is item for item in self.failures):
            self.failures.append(error)

    def caller_cancel(self, error):
        delivered = _WorkerOutcome(error=error)
        if self.first_cancel is None:
            self.first_cancel = error
        self.fail(delivered)
        if self.primary is None or not _owned_is(self.primary, asyncio.CancelledError):
            self.fail(self.primary)
            self.primary = error
        if self.caller_delivery is not None:
            observed = self.caller_delivery.deliver(delivered)
            if observed.error is not None:
                self.fail(observed)
        if not self.signalled:
            self.signalled = True  # Mark BEFORE invoking arbitrary cancellation.
            if self.cancel is not None:
                cancelled = _capture_worker(self.cancel)
                if cancelled.error is not None:
                    self.fail(cancelled)

    def settle(self, outcome):
        return _settle_owned(outcome, primary=self.primary, secondary=self.failures)

    def boundary(self, result):
        """Parent-only envelopes; never decorate/raise a neutral original child."""
        if result.role == "sanitizeFailed":
            if not self.sanitize_failed:
                self.sanitize_failed = True
                self.fail(RuntimeError("owned neutral boundary sanitation unsupported"))
            return None
        if result.role == "sanitizedOriginal":
            original = result.value
            if not any(original is item for item in self.neutral_originals):
                self.neutral_originals.append(original)
                # Allocation occurs AFTER the adapter has returned and cleared
                # the original graph's traces, never in that original's frame.
                parent_envelope = _owned_parent_envelope(original)
                if parent_envelope is None:
                    if not self.sanitize_failed:
                        self.sanitize_failed = True
                        self.fail(_OwnedProvenanceUnsupported())
                else:
                    self.fail(parent_envelope)
            return None
        return result.value

    async def checkpoint(self, delay):
        """Tri-state; catch each delivered cancellation once per pass."""
        self.wait_failed = False
        delivered = None
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError as error:
            delivered = error
        except BaseException as error:
            self.fail(error)
            self.zero_delay = True
            self.wait_failed = True
            return _WAIT_FAILED_BEFOREYIELD
        # Leave the active cancellation handler before notifying arbitrary
        # parent code or signalling cleanup. Only this bare await is observed.
        if delivered is not None:
            self.caller_cancel(delivered)
            return _CALLER_CANCEL_DELIVERED
        return _YIELDED

    async def completion_checkpoint(self):
        # Only a pre-yield wait failure retries. A delivered cancellation IS a
        # completed checkpoint; never demand cancellation-free progress forever.
        while True:
            result = await self.checkpoint(0)
            if result is not _WAIT_FAILED_BEFOREYIELD:
                return result


class _OwnedWrapperObservation:
    """Neutral callback only; never retain parent failures or authorize exit."""

    __slots__ = ("_closed", "_originals", "_sanitize_failed")

    def __init__(self):
        self._closed = False
        self._originals = []
        self._sanitize_failed = False

    def _retain(self, result):
        if result.role == "sanitizedOriginal":
            _owned_add(self._originals, result.value)
        elif result.role == "sanitizeFailed":
            self._sanitize_failed = True

    def __call__(self, wrapper):
        try:
            cancelled = _neutral_boundary_call(
                _neutral_method_call, (wrapper, "cancelled", (), {}), {})
            if not self._closed:
                self._retain(cancelled)
            if cancelled.role == "value" and not cancelled.value:
                inspected = _neutral_boundary_call(
                    _neutral_method_call, (wrapper, "exception", (), {}), {})
                if not self._closed:
                    self._retain(inspected)
            # Even after parent release, consume/sanitize late neutral failures
            # rather than leave a Future exception for implicit formatting.
        except BaseException as error:
            # Callback infrastructure failures also cross the sanitizing adapter.
            # These operands originate only in this empty-context callback.
            inspected = _neutral_boundary_call(_neutral_identity, (error,), {})
            if not self._closed:
                self._retain(inspected)

    def close(self):
        self._closed = True
        originals, self._originals = self._originals, []
        failed, self._sanitize_failed = self._sanitize_failed, False
        return originals, failed

    def inspect(self):
        return bool(self._originals), self._sanitize_failed


def _neutral_identity(value):
    return value


async def _drain_owned(task, *, cancel=None, primary=None, caller_delivery=None):
    """Drain existing carrier Tasks only, not proof of physical thread exit.

    Poll rather than shield a cancelled Task: only the sleep can deliver caller
    cancellation. A transport's own CancelledError remains a worker-side value.
    Ticket launchers separately own physical request retirement.
    """
    completion = getattr(task, "_owned_completion", task)
    state = _OwnedWaitState(cancel, primary, caller_delivery=caller_delivery)
    while True:
        inspected = _capture_worker(completion.done)
        state.fail(inspected.error)
        if inspected.error is None and inspected.value:
            break
        await state.checkpoint(0 if state.zero_delay else 0.01)
    await state.completion_checkpoint()
    delivered = _capture_worker(completion.result)
    if delivered.error is not None:
        outcome = delivered
    elif type(delivered.value) is _WorkerOutcome:
        outcome = delivered.value
    else:
        outcome = _WorkerOutcome(error=TypeError("owned completion requires a private carrier"))
    return state.settle(outcome)


async def _owned_thread(function, *args, cancel, caller_delivery=None):
    # Preserve to_thread's context and default executor, with no relay Task.
    state = _OwnedWaitState(cancel, caller_delivery=caller_delivery)
    setup = _capture_worker(asyncio.get_running_loop)
    if setup.error is not None:
        return _resolve_owned(setup)
    loop = setup.value
    copied = _capture_worker(copy_context)
    if copied.error is not None:
        return _resolve_owned(copied)
    context = copied.value
    ticket = _OwnedTicket()
    observer = _OwnedWrapperObservation()
    # asyncio's standard wrapping callbacks also copy the submission context.
    # Keep those neutral too; the original context transfers only via publish.
    submitted = _neutral_boundary_call(
        _neutral_empty_context_method_call,
        (loop, "run_in_executor", (None, ticket.driver), {}), {})
    if submitted.role != "value":
        # Submission may have launched a neutral bootstrap before wrapping failed.
        state.boundary(submitted)
        state.fail(_capture_worker(ticket.abort).error)
        await state.completion_checkpoint()
        return _resolve_owned(state.settle(_WorkerOutcome()))
    completion = submitted.value

    wrapper_seen = False

    def inspect_observer(close=False):
        inspected = _neutral_boundary_call(
            _neutral_method_call, (observer, "inspect", (), {}), {})
        flags = state.boundary(inspected)
        if close or (flags is not None and (flags[0] or flags[1])):
            transferred = _neutral_boundary_call(
                _neutral_method_call, (observer, "close", (), {}), {})
            contents = state.boundary(transferred)
            if contents is not None:
                originals, failed = contents
                for original in originals:
                    state.boundary(_NeutralBoundaryResult("sanitizedOriginal", original))
                if failed:
                    state.boundary(_NeutralBoundaryResult("sanitizeFailed"))

    def inspect_wrapper():
        nonlocal wrapper_seen
        try:
            inspected = _neutral_boundary_call(
                _neutral_method_call, (completion, "done", (), {}), {})
            done = state.boundary(inspected)
            if inspected.role == "value" and done and not wrapper_seen:
                wrapper_seen = True
                cancelled = _neutral_boundary_call(
                    _neutral_method_call, (completion, "cancelled", (), {}), {})
                is_cancelled = state.boundary(cancelled)
                if cancelled.role == "value":
                    if is_cancelled:
                        # Parent-only transport value, not caller cancellation.
                        state.fail(RuntimeError("owned executor transport cancelled"))
                    else:
                        state.boundary(_neutral_boundary_call(
                            _neutral_method_call, (completion, "exception", (), {}), {}))
            inspect_observer()
        except BaseException as error:
            state.fail(error)

    # Before publication, any failure/cancellation aborts without ever handing
    # request references to an unknown queued/running executor bootstrap.
    try:
        registration = _neutral_boundary_call(
            _neutral_empty_context_method_call,
            (completion, "add_done_callback", (observer,), {"context": Context()}), {})
        state.boundary(registration)
        while True:
            inspect_wrapper()
            snapshot = ticket.snapshot()
            if state.primary is not None or state.failures or snapshot["retired"]:
                ticket.abort()
                break
            if wrapper_seen and not snapshot["started"]:
                state.fail(RuntimeError("owned wrapper ended before driver start"))
                ticket.abort()
                break
            if snapshot["started"]:
                # Mandatory delivering await, even when start was instantaneous.
                # No await between this last checkpoint and atomic publication.
                checked = await state.checkpoint(0)
                inspect_wrapper()
                if checked is not _YIELDED or state.primary is not None or state.failures:
                    ticket.abort()
                elif not ticket.publish(context, function, args):
                    state.fail(RuntimeError("owned ticket rejected publication"))
                    ticket.abort()
                break
            await state.checkpoint(0 if state.zero_delay else 0.01)
    except BaseException as error:
        # Also covers a publish failure AFTER its atomic transfer. Abort then
        # fails harmlessly, and the published state below still requires drain.
        state.fail(error)
        state.fail(_capture_worker(ticket.abort).error)

    # Owner locals are no longer needed after the transfer/irreversible abort.
    function = args = context = copied = None
    snapshot = ticket.snapshot()
    if not snapshot["published"]:
        # Deliberately not a join: existing executor owns any neutral bootstrap.
        if snapshot["retired"]:
            outcome = ticket.take_outcome()
        else:
            outcome = _WorkerOutcome()
        inspect_wrapper()
        inspect_observer(close=True)
        await state.completion_checkpoint()
        return _resolve_owned(state.settle(outcome))

    # Once published, ALL failures still drain the actual request and its driver
    # reference cleanup. Neither wrapper cancellation nor callbacks prove this.
    while True:
        retirement = _capture_worker(ticket.wait_retired, 0)
        state.fail(retirement.error)
        if retirement.error is None and retirement.value:
            break
        inspect_wrapper()
        was_zero = state.zero_delay
        await state.checkpoint(0 if was_zero else 0.01)
        if was_zero and state.wait_failed:
            # A broken zero-delay await leaves only synchronous Event custody.
            # No claim of cancellation observation while this blocks; scheduler
            # liveness is required for the mandatory post-drain checkpoint below.
            waited = _capture_worker(ticket.wait_retired)
            state.fail(waited.error)
    await state.completion_checkpoint()
    inspect_wrapper()
    inspect_observer(close=True)
    outcome = ticket.take_outcome()
    # Resolve worker CancelledError OUTSIDE any caller cancellation catch.
    return _resolve_owned(state.settle(outcome))


class _PlannedCancellation:
    """Prepared-cancellation bridge: flags only, never registered cleanup inline."""

    def __init__(self, event):
        self.event = event
        self.lock = threading.RLock()
        self.attempts = set()

    def register(self, attempt):
        with self.lock:
            self.attempts.add(attempt)
            cancelled = self.event.is_set()
        if cancelled:
            attempt.cancelled.set()

    def unregister(self, attempt):
        with self.lock:
            self.attempts.discard(attempt)

    def cancel(self):
        self.event.set()
        with self.lock:
            attempts = tuple(self.attempts)
        # Prepared queue cancellation already has bounded predicate polling.
        # In particular, do NOT call attempt.cancel()/prefix cleanup here.
        for attempt in attempts:
            attempt.cancelled.set()


class _PlannedRetirement:
    def __init__(self):
        self.thread = None
        self.started = False
        self.done = False
        self.outcome = None
        self.failures = []


class _OwnedAttempt:
    """One issued reservation, persistent acquisition roots and retryable stages."""

    def __init__(self, owner, body, cancelled):
        # Inert only. The owner publishes this identity before initialize().
        self.owner, self.body, self.cancelled = owner, body, cancelled
        self.lock = threading.RLock()
        self.state = threading.Condition(threading.RLock())
        self._cancel_lock = threading.Lock()
        self._issued = self._continued = self._sealed = self._retired = False
        self.handoff = None
        self._reads_sealed = False
        self._cancel_signalled = False
        self._operation_thread = None
        self._operation_depth = 0
        self._context_thread = None
        self._retiring = None
        self._retirement = None
        self._history = []
        self._coalesced_history = []
        # No authenticated lower owner/transaction binding is established here.
        # B integration is UNRESOLVED; do not infer it from lower private flags.
        self._lower_bindings = {"stream": None, "client": None}
        self._lower_ambiguous = {"stream": False, "client": False}
        self._provider_failures = []
        self._provider_retirement_unverified = False
        self._stages = {name: [False, None] for name in
                        ("source", "stream", "client", "context", "audit", "bridge")}
        self.context = self.source = self.bridge = self.bridge_token = None
        self.context_manager = self.entered = self.client = self.provider_stream = None
        self.provider_iterator = None
        self.delivery = self.async_delivery = None
        self.streaming = False
        self._factory_started = self._factory_returned = self._entered = False
        self._context_exit_failed = False
        self.acquisition = None
        self.response_id = self.last_response = None

    def initialize(self):
        return self._operate(self._initialize, initializing=True)

    def _initialize(self):
        from .prepared_queue import prepared_cancellation

        self.context = copy_context()
        self.bridge = _PlannedCancellation(self.cancelled)
        self.bridge_token = self.context.run(prepared_cancellation.set, self.bridge)
        self.source = self._events(self.body)

    def __iter__(self):
        return self

    def _seal(self):
        with self.state:
            self._sealed = True

    def seal_reads(self):
        with self.state:
            self._reads_sealed = self._sealed = True
            if self.async_delivery is not None:
                self.async_delivery.sealed = True

    def retain_coalesced(self, outcome):
        # Recover all current provenance while it is available. Neither carrier
        # is an operand of public settlement: later caller CE is not fatal work.
        snapshot = _settle_owned(outcome)
        with self.state:
            self._coalesced_history.append((outcome, snapshot, snapshot._ledger))

    def cancel(self):
        with self._cancel_lock:
            if self._retired or self._cancel_signalled:
                return
            self._cancel_signalled = True
        if self.bridge is None:
            self.cancelled.set()
        else:
            self.bridge.cancel()

    def _operate(self, function, *, continuing=False, initializing=False):
        with self.lock:
            with self.state:
                if self._sealed:
                    if continuing or initializing:
                        raise RuntimeError("delivery is sealed")
                    raise StopIteration
                if self._context_thread == threading.get_ident():
                    raise RuntimeError("delivery context is already executing")
                self._operation_thread = threading.get_ident()
                self._operation_depth += 1
            self.owner._enter_extent()
            outcome = _capture_worker(function)
            with self.state:
                if outcome.error is not None:
                    if self.acquisition is None:
                        self.acquisition = outcome
                    self._sealed = True
                self._operation_depth -= 1
                outermost = self._operation_depth == 0
                if outermost:
                    self._operation_thread = None
                cleanup = outermost and self._sealed and not self._retired
                # Bind under the same state lock as the cleanup decision. The
                # chosen generation survives another claimant's completion.
                retirement = self._bind_retirement_locked() if cleanup else None
        # Never join a cleanup claimant while retaining the execution lock.
        self.owner._leave_extent()
        retired = _WorkerOutcome()
        if retirement is not None:
            if self.owner._in_extent():
                self.owner._defer_retirements(((self, retirement),))
                retired = _WorkerOutcome(error=RuntimeError(
                    "delivery retirement deferred until owner execution unwinds"))
            else:
                retired = _capture_worker(self._run_retirement, retirement)
        swept = _capture_worker(self.owner._drain_deferred)
        deferred = swept if swept.error is not None else swept.value
        retired = _settle_owned(retired, secondary=(deferred,))
        if outcome.error is not None and _owned_is(outcome.error, StopIteration):
            _resolve_owned(retired)
            raise outcome.error
        return _resolve_owned(_settle_owned(outcome, secondary=(retired,)))

    def __next__(self):
        return self._operate(self._next)

    def _next(self):
        with self.state:
            self._context_thread = threading.get_ident()
        try:
            return self.context.run(next, self.source)
        finally:
            with self.state:
                self._context_thread = None

    def continue_delivery(self):
        # Claim once before waiting behind an executing context. A duplicate
        # must not wait for, enter, or replay the first request's native work.
        with self.state:
            if self._continued:
                raise RuntimeError("delivery continuation already consumed")
            if self._sealed:
                raise RuntimeError("delivery is sealed")
            self._continued = True
        return self._operate(self._deliver, continuing=True)

    def _deliver(self):
        from .client import ProtocolError
        from .types import Response

        stream = _planned_response_stream(self)
        self.delivery = stream  # Adopt before any iteration or return.
        self.streaming = bool(self.body.get("stream"))
        if self.streaming:
            return stream
        final = None
        for event in stream:
            if event.type in {"response.completed", "response.incomplete"}:
                final = Response.from_dict(event.response)
                self.delivery = final
        if final is None:
            raise ProtocolError("response stream ended without a terminal response")
        self._seal()
        return final

    def _events(self, body):
        from .http_gateway import resource_dict, validate_response_body

        owner = self.owner
        body = dict(body)
        body.setdefault("model", owner.default_model)
        if body.get("previous_response_id"):
            raise NetworkError("per-response network leases do not retain continuation state")
        body = validate_response_body(body)
        models = getattr(owner.factory, "model_ids", None)
        if models is not None and body["model"] not in models:
            raise NetworkError("request model conflicts with configured deployment")
        if self.cancelled.is_set():
            return
        self._factory_started = True
        planned = hasattr(owner.factory, "open")
        self.context_manager = (owner.factory.open(cancelled=self.cancelled)
                                if planned else owner.factory())
        self._factory_returned = True
        self.entered = self.context_manager.__enter__()
        self._entered = True
        if planned:
            self.client, decision = self.entered
        else:
            self.client, decision = self.entered, None
        if self.cancelled.is_set():
            return
        # Keep the ordinary lease resource wrapper and its admission contract.
        # Build request data outside the lower-call boundary: formatting errors
        # are not evidence that a lower delivery was lost or internally sealed.
        request = {**body, "stream": True}
        created = self._provider_boundary("create", self._create_provider_stream, request)
        self.provider_stream = _resolve_owned(created)
        acquired = self._provider_boundary("iter", iter, self.provider_stream)
        self.provider_iterator = _resolve_owned(acquired)
        while True:
            advanced = self._provider_boundary("next", next, self.provider_iterator)
            if advanced.error is not None and _owned_is(advanced.error, StopIteration):
                return
            event = _resolve_owned(advanced)
            if self.cancelled.is_set():
                return
            value = resource_dict(event)
            response = value.get("response")
            if isinstance(response, dict):
                self.response_id = response.get("id", self.response_id)
                self.last_response = response
            owner._remember(event, decision)
            if value.get("type") in {"response.completed", "response.incomplete",
                                     "response.cancelled", "response.failed"}:
                self._seal()
            yield event

    def _create_provider_stream(self, request):
        # Include actual lower method lookup and invocation in the boundary.
        return self.client.responses.create(**request)

    def _provider_boundary(self, phase, operation, *args):
        outcome = _capture_worker(operation, *args)
        exhausted = (phase == "next" and outcome.error is not None
                     and _owned_is(outcome.error, StopIteration))
        if outcome.error is not None and not exhausted:
            # A request failure proves uncertainty, NOT cleanup failure. Keep
            # its full carrier even when no stream/iterator was returned. With
            # no authenticated lower binding, a subsequent close no-op cannot
            # resolve this uncertainty or authorize dependent release.
            self._provider_failures.append((phase, outcome))
            self._provider_retirement_unverified = True
        return outcome

    def _stage(self, name, operation):
        stage = self._stages[name]
        if stage[0]:
            return _WorkerOutcome()
        outcome = _capture_worker(operation)
        stage[1] = outcome
        if outcome.error is None:
            stage[0] = True
        elif name in self._lower_ambiguous and not self._provider_retirement_unverified:
            self._lower_ambiguous[name] = True
        return outcome

    def _close_source(self):
        if self.source is not None:
            self.source.close()

    def _close_stream(self):
        if self._provider_retirement_unverified:
            # Check even when create failed before publishing provider_stream.
            raise RuntimeError("provider retirement UNVERIFIED after request boundary failure; lower binding unresolved")
        if self.provider_stream is not None:
            if self._lower_ambiguous["stream"]:
                raise RuntimeError("provider stream retirement unsupported after ambiguous close failure")
            self.provider_stream.close()

    def _close_client(self):
        if self.client is not None:
            if self._lower_ambiguous["client"]:
                raise RuntimeError("provider client retirement unsupported after ambiguous close failure")
            self.client.close()

    def _exit_context(self):
        if self._factory_started and not self._factory_returned:
            raise RuntimeError("factory acquisition has no published retirement owner")
        if self.context_manager is None:
            return
        if not self._entered:
            raise RuntimeError("factory entry has no verified retirement witness")
        if self._context_exit_failed:
            from types import GeneratorType

            generator = getattr(self.context_manager, "gen", None)
            if type(generator) is GeneratorType and generator.gi_frame is None:
                # A consumed contextmanager's no-op second exit is not evidence
                # that its failed, already-popped dependency cleanup completed.
                raise RuntimeError("failed factory context has no retryable exit owner")
        outcome = _capture_worker(self.context_manager.__exit__, None, None, None)
        if outcome.error is not None:
            self._context_exit_failed = True
        _resolve_owned(outcome)

    def _audit(self):
        if self.client is not None:
            values = self.client.privacy_audit.to_dict()
            with self.owner.lock:
                self.owner._add_audit_values(values)

    def _reset_bridge(self):
        if self.bridge_token is not None:
            from .prepared_queue import prepared_cancellation

            prepared_cancellation.reset(self.bridge_token)

    def _cleanup(self):
        outcomes = [self._stage("source", self._close_source),
                    self._stage("stream", self._close_stream)]
        # Do not release dependent native clients/capacity after a failed drain.
        if self._stages["source"][0] and self._stages["stream"][0]:
            outcomes.append(self._stage("client", self._close_client))
        if self._stages["client"][0]:
            outcomes.append(self._stage("context", self._exit_context))
        if self._stages["context"][0]:
            outcomes.append(self._stage("audit", self._audit))
        if self._stages["audit"][0]:
            outcomes.append(self._stage("bridge", self._reset_bridge))
        return _settle_owned(_WorkerOutcome(), secondary=outcomes)

    def _bind_retirement_locked(self, *, explicit=False):
        self._sealed = True
        retirement = self._retirement
        if not self._retired and (retirement is None or (explicit and retirement.done)):
            retirement = _PlannedRetirement()
            self._retirement = self._retiring = retirement
        return retirement

    def bind_retirement(self, *, explicit=False):
        with self.state:
            return self._bind_retirement_locked(explicit=explicit)

    def _run_retirement(self, retirement):
        # Allocate the terminal fallback and failure sidecar references BEFORE
        # claiming the generation. Even failed ledger/history bookkeeping must
        # leave an authoritative outcome and DONE for every waiter.
        fallback = _WorkerOutcome(error=RuntimeError("delivery retirement bookkeeping failed"))
        failures = retirement.failures
        retain = failures.append
        thread = threading.get_ident()

        def settle(outcome, *, secondary=()):
            settled = _capture_worker(_settle_owned, outcome, secondary=secondary)
            if settled.error is None:
                return settled.value
            retain(outcome)
            for carrier in secondary:
                retain(carrier)
            retain(settled)
            return fallback

        outcome = fallback
        entered = claimed = False
        try:
            with self.state:
                if retirement.done:
                    return _resolve_owned(_settle_owned(retirement.outcome, secondary=failures))
                if retirement.started:
                    if retirement.thread == thread:
                        raise RuntimeError("delivery retirement is already executing on this thread")
                    while not retirement.done:
                        self.state.wait(0.01)
                    return _resolve_owned(_settle_owned(retirement.outcome, secondary=failures))
                retirement.thread = thread
                retirement.started = True
                claimed = True
            try:
                with self.lock:
                    entry = _capture_worker(self.owner._enter_extent)
                    if entry.error is not None:
                        outcome = entry
                    else:
                        entered = True
                        if self.context is None:
                            called = _capture_worker(self._cleanup)
                        else:
                            called = _capture_worker(self.context.run, self._cleanup)
                        outcome = called if called.error is not None else called.value
            finally:
                if entered:
                    left = _capture_worker(self.owner._leave_extent)
                    outcome = settle(outcome, secondary=(left,))
            with self.state:
                if outcome.error is None and all(stage[0] for stage in self._stages.values()):
                    with self.owner.lock:
                        prepared = _capture_worker(
                            self.owner._prepare_delivery_release_locked, self, retired=True)
                        if prepared.error is None:
                            commit = self.owner._commit_delivery_release_locked
                            self._retired = True
                            committed = _capture_worker(commit, prepared.value)
                            outcome = settle(outcome, secondary=(committed,))
                            if committed.error is not None:
                                self.owner.active.add(self)
                                if self.handoff is not None:
                                    self.handoff.publication_pending = True
                                    self.owner._delivery_handoffs[id(self.handoff)] = self.handoff
                                self.owner._retain_delivery_failure_locked(self, self.handoff, committed)
                        else:
                            outcome = settle(outcome, secondary=(prepared,))
                elif outcome.error is None:
                    outcome = _WorkerOutcome(error=RuntimeError("delivery retirement remains unfinished"))
        except BaseException as error:
            if not claimed:
                raise
            failed = _WorkerOutcome(error=error)
            retain(failed)
            outcome = settle(outcome, secondary=(failed,))
        finally:
            if claimed:
                with self.state:
                    try:
                        outcome = settle(outcome)
                        recorded = _capture_worker(self._history.append, outcome)
                        if recorded.error is not None:
                            retain(recorded)
                            outcome = settle(outcome, secondary=(recorded,))
                    except BaseException as error:
                        retain(_WorkerOutcome(error=error))
                        outcome = fallback
                    finally:
                        # Nothing fallible can bypass these controlled terminal
                        # stores after a claim, including history/ledger failures.
                        retirement.outcome = outcome
                        retirement.done = True
                        if self._retiring is retirement:
                            self._retiring = None
                        # Notify only AFTER publication. Notification failures are
                        # full sidecar carriers; they never reopen this generation.
                        notification = _capture_worker(self.state.notify_all)
                        if notification.error is not None:
                            retain(notification)
        _resolve_owned(_settle_owned(retirement.outcome, secondary=failures))

    def retire(self):
        self.seal_reads()
        with self.state:
            if self._retired:
                return
        extent = self.owner._in_extent()
        retirement = self.bind_retirement(explicit=not extent)
        if extent:
            self.owner._defer_retirements(((self, retirement),))
            raise RuntimeError("delivery retirement deferred until owner execution unwinds")
        outcome = _capture_worker(self._run_retirement, retirement)
        swept = _capture_worker(self.owner._drain_deferred)
        deferred = swept if swept.error is not None else swept.value
        _resolve_owned(_settle_owned(outcome, secondary=(deferred,)))

    def close(self):
        self.owner._cancel_delivery(self)
        self.owner._retire_delivery(self)

    def retirement_snapshot(self):
        with self.state:
            retirement = self._retirement
            if self._retiring is not None or retirement is None or not retirement.done:
                return None
            return _settle_owned(retirement.outcome, secondary=retirement.failures)


def _planned_response_stream(attempt):
    from .client import ResponseStream

    class _PlannedResponseStream(ResponseStream):
        def close(self):
            # Unlike a pop-before-call close wrapper, failed retirement retries.
            self.iterator.close()
            self._closed = self.iterator.owner._delivery_retired(self.iterator)

        def _cancel(self):
            self.iterator.owner._cancel_delivery(self.iterator)

    return _PlannedResponseStream(attempt)


class _PlannedAsyncCustody:
    """One public async call, including its retirement and cancellation passes."""

    def __init__(self, owner, transaction):
        self.owner, self.transaction = owner, transaction
        self.primary = None
        self.coalesced = []

    async def call(self, function, *args):
        signalled = False

        def signal():
            nonlocal signalled
            # This callback identifies DELIVERED caller cancellation, unlike an
            # arbitrary worker CancelledError. Mark before invoking the signal.
            signalled = True
            self.owner._cancel_delivery(self.transaction)

        outcome = await _capture_async(_owned_thread(function, *args, cancel=signal))
        if signalled:
            semantic = outcome._ledger.primary if outcome._ledger is not None else outcome.error
            if semantic is not None and _owned_is(semantic, asyncio.CancelledError):
                if self.primary is None:
                    self.primary = semantic
                elif semantic is not self.primary:
                    # Later caller cancellation is control flow, not a distinct
                    # fatal worker failure. Persist full carrier/snapshot beyond
                    # this public call, without selecting it as a public error.
                    self.coalesced.append(outcome)
                    self.transaction.retain_coalesced(outcome)
                    errors = outcome._ledger.errors if outcome._ledger is not None else ()
                    public = []
                    for error in errors:
                        leaves = _owned_leaves(error)
                        if any(leaf is semantic for leaf in leaves):
                            # Original overlapping groups remain intact in the
                            # private snapshot, not in public fatal escalation.
                            public.extend(leaf for leaf in leaves if leaf is not semantic)
                        else:
                            public.append(error)
                    outcome = _settle_owned(_WorkerOutcome(), secondary=tuple(public))
        return outcome

    def settle(self, outcome, *, secondary=()):
        return _settle_owned(outcome, primary=self.primary, secondary=secondary)


class _PlannedAsyncStream:
    """Explicit ownership even when __anext__ has never been called."""

    def __init__(self, owner, transaction, stream):
        self.owner, self.transaction, self.stream = owner, transaction, stream
        self.lock = asyncio.Lock()
        self.sealed = transaction._reads_sealed
        self.closed = False

    def __aiter__(self):
        return self

    async def _close_outcome(self, custody):
        self.sealed = True
        self.transaction.seal_reads()
        signalled = _capture_worker(self.owner._cancel_delivery, self.transaction)
        retired = await custody.call(self.owner._retire_delivery, self.transaction)
        self.closed = self.owner._delivery_retired(self.transaction)
        return custody.settle(retired, secondary=(signalled,))

    async def __anext__(self):
        from .client import _next_or

        async with self.lock:
            if (self.sealed or self.closed or self.transaction._reads_sealed
                    or self.owner._closing):
                raise StopAsyncIteration
            sentinel = object()
            custody = _PlannedAsyncCustody(self.owner, self.transaction)
            outcome = await custody.call(_next_or, self.stream, sentinel)
            if outcome.error is not None or outcome.value is sentinel:
                # An automatic drain must not retry a failed stage again in the
                # same read. A later explicit aclose/owner retirement may retry.
                retired = self.transaction.retirement_snapshot()
                if retired is None:
                    retired = await self._close_outcome(custody)
                else:
                    self.closed = self.owner._delivery_retired(self.transaction)
                _resolve_owned(custody.settle(outcome if outcome.error is not None else
                                             _WorkerOutcome(), secondary=(retired,)))
                raise StopAsyncIteration
            # aclose/owner.close may have completed while advancement awaited.
            # Do not expose a produced event after the logical delivery seal.
            if (self.sealed or self.closed or self.transaction._reads_sealed
                    or self.owner._closing):
                raise StopAsyncIteration
            return outcome.value

    async def aclose(self):
        # Signal before any wait for an in-flight __anext__. Attempt retirement
        # itself is single-flight and serializes with its executing context.
        self.sealed = True
        self.transaction.seal_reads()
        if not self.closed:
            custody = _PlannedAsyncCustody(self.owner, self.transaction)
            _resolve_owned(await self._close_outcome(custody))


class _PlannedRegistrationPass:
    """One append-only set of full outcomes, rooted before registry operations."""

    __slots__ = ("previous", "weak_insert", "pending_insert", "pending", "weak",
                 "pending_absent", "weak_absent", "bookkeeping", "terminal")

    def __init__(self, previous=None):
        self.previous = previous
        self.weak_insert = self.pending_insert = None
        self.pending = self.weak = None
        self.pending_absent = self.weak_absent = None
        self.bookkeeping = self.terminal = None

    def __repr__(self):
        return "<_PlannedRegistrationPass REDACTED private>"


class _PlannedHandoffRegistration:
    """Provider-free local custody until registry publication or rollback settles."""

    __slots__ = ("handoff", "key", "phase", "original", "history", "running",
                 "factory_active", "staged")

    def __init__(self, handoff):
        self.handoff = handoff
        self.key = id(handoff)
        self.phase = "created"
        self.original = None
        self.history = []
        self.running = False
        self.factory_active = True
        self.staged = _PlannedRegistrationPass()

    def __repr__(self):
        return "<_PlannedHandoffRegistration REDACTED private>"


class PlannedClient:
    """SDK/gateway adapter; all arithmetic and protocol work uses ordinary clients.

    Stored responses and immutable explanations have separate 4 MiB ceilings.
    Capacity, inventories and response-local decoder state retire each attempt.
    """

    _RECORD_BYTES = 4 << 20

    def __init__(self, factory):
        from .client import PrivacyAudit

        self.factory = factory
        self.default_model = getattr(factory, "default_model", None)
        self.lock = threading.RLock()
        self.active = set()
        self._delivery_handoffs = {}
        self._delivery_handoff_issuance = weakref.WeakValueDictionary()
        self._delivery_handoff_registrations = {}
        self._delivery_retirement_history = {}
        self.records = OrderedDict()
        self._decisions = OrderedDict()
        self._audit = PrivacyAudit()
        self._closing = False
        self._execution_extents = {}
        self._deferred_retirements = []
        self._deferred_history = []
        self._draining = set()
        self._experiment_budget = None
        self.prefill_cache_mode = "off"
        self.prepared_inventory_rows = 0

    def tokenizer_scope(self):
        return nullcontext()  # Each ordinary request owns its actual tokenizer.

    def _enter_extent(self):
        thread = threading.get_ident()
        with self.lock:
            self._execution_extents[thread] = self._execution_extents.get(thread, 0) + 1

    def _leave_extent(self):
        thread = threading.get_ident()
        with self.lock:
            depth = self._execution_extents[thread] - 1
            if depth:
                self._execution_extents[thread] = depth
            else:
                del self._execution_extents[thread]

    def _in_extent(self):
        with self.lock:
            return bool(self._execution_extents.get(threading.get_ident(), 0))

    def _defer_retirements(self, bindings):
        with self.lock:
            for transaction, retirement in bindings:
                if not any(transaction is old_tx and retirement is old_pass
                           for old_tx, old_pass in self._deferred_retirements):
                    self._deferred_retirements.append((transaction, retirement))

    def _drain_deferred(self):
        thread = threading.get_ident()
        with self.lock:
            if self._execution_extents.get(thread, 0) or thread in self._draining:
                return _WorkerOutcome()
            self._draining.add(thread)
        outcomes = []
        try:
            while True:
                with self.lock:
                    bindings, self._deferred_retirements = self._deferred_retirements, []
                if not bindings:
                    break
                for transaction, retirement in bindings:
                    # Run or join exactly the queued generation, including its
                    # already-published failure. Never manufacture a retry here.
                    outcome = _capture_worker(transaction._run_retirement, retirement)
                    outcomes.append(outcome)
                    with self.lock:
                        self._deferred_history.append((transaction, retirement, outcome))
            with self.lock:
                if self._closing and not self.active and not self._delivery_handoffs:
                    self.records.clear()
                    self._decisions.clear()
        finally:
            with self.lock:
                self._draining.discard(thread)
        return _settle_owned(_WorkerOutcome(), secondary=outcomes)

    def _remember(self, event, decision):
        from .http_gateway import resource_dict
        from pllm.deployment.network import canonical

        response = resource_dict(event).get("response")
        if not isinstance(response, dict) or response.get("status") not in {
            "completed", "incomplete", "cancelled"
        }:
            return
        identifier = response["id"]
        # Serialization can call provider/factory code. Keep it outside the
        # coordinator lock so deferred close can seal other attempts safely.
        if response.get("store", True):
            encoded = canonical(response)
            with self.lock:
                self._bounded_put(self.records, identifier, encoded)
        if decision is not None:
            encoded = decision.canonical_bytes()
            with self.lock:
                self._bounded_put(self._decisions, identifier, encoded)

    def _bounded_put(self, records, key, value):
        if len(value) > self._RECORD_BYTES:
            return
        records[key] = value
        while len(records) > 64 or sum(map(len, records.values())) > self._RECORD_BYTES:
            records.popitem(last=False)

    def _add_audit(self, other):
        self._add_audit_values(other.to_dict())

    def _add_audit_values(self, values):
        for name, value in values.items():
            if name.startswith("role_link."):
                _, role, metric = name.split(".", 2)
                phases = self._audit.role_link_bodies.setdefault(role, {})
                phases[metric] = phases.get(metric, 0) + value
            elif name == "inflight_peak_reserved_bytes":
                # An owner high-water is not a simultaneous multi-attempt peak.
                setattr(self._audit, name, max(getattr(self._audit, name), value))
            else:
                setattr(self._audit, name, getattr(self._audit, name) + value)

    @property
    def audit(self):
        return self._audit

    def _authenticate_delivery(self, transaction):
        with self.lock:
            if (type(transaction) is not _OwnedAttempt or transaction.owner is not self
                    or not transaction._issued
                    or (not transaction._retired
                        and not any(transaction is active for active in self.active))):
                raise ValueError("foreign delivery transaction")
        return transaction

    def _new_delivery_handoff(self):
        from .client import _DeliveryHandoff

        handoff = _DeliveryHandoff(self)
        registration = _PlannedHandoffRegistration(handoff)
        key = registration.key
        original = None
        secondary = ()

        def insert_weak():
            self._delivery_handoff_issuance[key] = handoff

        def insert_pending():
            self._delivery_handoffs[key] = handoff

        with self.lock:
            if self._closing:
                raise NetworkError("client is closed")
            if self._delivery_handoff_registrations:
                raise NetworkError("client has pending delivery registration; retry close")
            # This exact native local root precedes BOTH fallible hold-registry
            # insertions. A root failure cannot begin registry/provider acquisition.
            rooted = _capture_worker(
                dict.__setitem__, self._delivery_handoff_registrations, key, registration)
            if rooted.error is not None:
                registration.original = original = rooted
                registration.phase = "rootFailed"
                registration.factory_active = False
            else:
                staged = registration.staged
                try:
                    registration.phase = "weakInsert"
                    inserted = _capture_worker(insert_weak)
                    staged.weak_insert = inserted
                    if inserted.error is not None:
                        registration.original = inserted
                    else:
                        registration.phase = "pendingInsert"
                        inserted = _capture_worker(insert_pending)
                        staged.pending_insert = inserted
                        if inserted.error is not None:
                            registration.original = inserted
                    # Every insertion outcome and the first failure are already
                    # durable BEFORE tuple/history bookkeeping can fail.
                    registration.phase = "adoptingInsertions"
                    adopted = _capture_worker(
                        registration.history.append,
                        ("insertions", staged.weak_insert, staged.pending_insert))
                    staged.bookkeeping = adopted
                    if adopted.error is not None and registration.original is None:
                        registration.original = adopted
                    if registration.original is None:
                        # The native local-root removal is the transfer commit.
                        # No fallible history work follows this controlled store.
                        dict.__delitem__(self._delivery_handoff_registrations, key)
                        registration.phase = "transferred"
                    else:
                        registration.phase = "failed"
                except BaseException as error:
                    terminal = _WorkerOutcome(error=error)
                    staged.terminal = terminal
                    if registration.original is None:
                        registration.original = terminal
                    registration.phase = "failed"
                finally:
                    # original=None is NOT a proxy for a live factory. Every
                    # post-root exceptional path first stores a full terminal.
                    registration.factory_active = False
                original = registration.original
                if original is not None:
                    secondary = tuple(carrier for carrier in (staged.bookkeeping, staged.terminal)
                                      if carrier is not None)
                    retried = _capture_worker(self._retry_delivery_registration_locked, registration)
                    if retried.error is not None:
                        failed_pass = _PlannedRegistrationPass(registration.staged)
                        failed_pass.terminal = retried
                        registration.staged = failed_pass
                        secondary = (*secondary, retried)
                    else:
                        secondary = (*secondary, *retried.value)
        if original is not None:
            _resolve_owned(_settle_owned(original, secondary=secondary))
        return handoff

    def _retry_delivery_registration_locked(self, registration):
        """Retry only exact owner-created local records, without issued auth."""
        if (type(registration) is not _PlannedHandoffRegistration
                or dict.get(self._delivery_handoff_registrations, registration.key) is not registration):
            raise ValueError("foreign delivery registration")
        if registration.factory_active or registration.running:
            # Reentrant close cannot roll back an in-flight factory or recurse
            # into its rollback. The local root remains a close-pending witness.
            return ()
        if registration.original is None:
            raise RuntimeError("delivery registration has no terminal outcome")
        staged = _PlannedRegistrationPass(registration.staged)
        registration.staged = staged
        registration.running = True
        handoff, key = registration.handoff, registration.key

        def remove_matching(registry):
            if registry.get(key) is handoff:
                del registry[key]

        def pending_absent():
            return key not in self._delivery_handoffs

        def weak_absent():
            return key not in self._delivery_handoff_issuance

        try:
            registration.phase = "rollbackPending"
            pending = _capture_worker(remove_matching, self._delivery_handoffs)
            staged.pending = pending
            # Independent capture: failure above must NEVER skip weak cleanup.
            registration.phase = "rollbackWeak"
            weak = _capture_worker(remove_matching, self._delivery_handoff_issuance)
            staged.weak = weak
            registration.phase = "checkingAbsence"
            absent_pending = _capture_worker(pending_absent)
            staged.pending_absent = absent_pending
            absent_weak = _capture_worker(weak_absent)
            staged.weak_absent = absent_weak
            # BOTH removals/lookups AND BOTH independent absence checks have
            # completed, with full carriers staged, before ANY history adoption.
            outcomes = (pending, weak, absent_pending, absent_weak)
            registration.phase = "adoptingRollback"
            adopted = _capture_worker(registration.history.append, ("rollback", outcomes))
            staged.bookkeeping = adopted
            terminal = (*outcomes, adopted)
            releasable = (adopted.error is None and absent_pending.error is None and absent_pending.value
                          and absent_weak.error is None and absent_weak.value)
            # A failing/pending retry reports the original registration failure
            # first; new cleanup/bookkeeping carriers are strictly secondary.
            terminal = ((registration.original, *terminal)
                        if not releasable or any(carrier.error is not None for carrier in terminal)
                        else terminal)
            if releasable:
                registration.phase = "rolledBack"
                dict.__delitem__(self._delivery_handoff_registrations, key)
            else:
                registration.phase = "rollbackPending"
            return terminal
        except BaseException as error:
            failed = _WorkerOutcome(error=error)
            staged.terminal = failed
            registration.phase = "rollbackPending"
            return tuple(carrier for carrier in
                         (registration.original, staged.pending, staged.weak, staged.pending_absent, staged.weak_absent,
                          staged.bookkeeping, failed) if carrier is not None)
        finally:
            registration.running = False

    def _authenticate_handoff_locked(self, handoff):
        from .client import _DeliveryHandoff

        if (type(handoff) is not _DeliveryHandoff or handoff.issuer is not self
                or self._delivery_handoff_issuance.get(id(handoff)) is not handoff):
            raise ValueError("foreign delivery handoff")
        transaction = handoff.tx
        if handoff.bound:
            if (type(transaction) is not _OwnedAttempt or transaction.owner is not self
                    or not transaction._issued or transaction.handoff is not handoff):
                raise ValueError("delivery handoff has no issued attempt")
        elif transaction is not None:
            raise ValueError("delivery handoff has no issued attempt")
        return handoff

    def _prepare_delivery_release_locked(self, transaction, *, handoff=None,
                                         retired=None, creator_done=None,
                                         finished=None, publication_pending=None):
        """Prepare references/keys before critical stores, under state -> owner."""
        if transaction is not None:
            if (type(transaction) is not _OwnedAttempt or transaction.owner is not self
                    or not transaction._issued):
                raise ValueError("foreign delivery transaction")
            if handoff is None:
                handoff = transaction.handoff
            if transaction.handoff is not handoff:
                raise ValueError("delivery handoff has no issued attempt")
            if retired is None:
                retired = transaction._retired
        else:
            retired = True
        key = None
        eligible = retired
        if handoff is not None:
            self._authenticate_handoff_locked(handoff)
            if handoff.tx is not transaction:
                raise ValueError("delivery handoff has no issued attempt")
            key = id(handoff)
            creator_done = handoff.creator_done if creator_done is None else creator_done
            finished = handoff.finished if finished is None else finished
            publication_pending = (handoff.publication_pending if publication_pending is None
                                   else publication_pending)
            eligible = retired and creator_done and finished and not publication_pending
            pending = self._delivery_handoffs.get(key)
            if pending is not handoff:
                if pending is not None or not eligible:
                    raise ValueError("delivery handoff pending ownership missing")
                # Weak issuance authenticates already-pruned terminal handles.
                return None
        if not eligible:
            return None
        history = self._delivery_retirement_history
        retained = history.get(key)
        return self.active, self._delivery_handoffs, transaction, handoff, key, history, retained

    def _commit_delivery_release_locked(self, prepared):
        """Only prevalidated controlled removals; weak issuance stays intact."""
        if prepared is None:
            return
        active, pending, transaction, handoff, key, history, retained = prepared
        if transaction is not None:
            active.discard(transaction)
        if handoff is not None:
            # prepared retains the removed history until after mutex release.
            history.pop(key, None)
            del pending[key]

    def _retain_delivery_failure_locked(self, transaction, handoff, outcome):
        """Failure roots belong to an attempt, or only to a pending unbound hold."""
        if transaction is not None:
            transaction._history.append(outcome)
        elif handoff is not None:
            key = id(handoff)
            if self._delivery_handoffs.get(key) is handoff:
                self._delivery_retirement_history.setdefault(key, []).append(outcome)

    def _finish_delivery_handoff(self, handoff, *, published: bool) -> None:
        if type(published) is not bool:
            raise TypeError("delivery disposition requires bool")
        with self.lock:
            self._authenticate_handoff_locked(handoff)
            transaction = handoff.tx
        # Never acquire attempt state while holding the coordination lock.
        with transaction.state if transaction is not None else nullcontext():
            with self.lock:
                self._authenticate_handoff_locked(handoff)
                if handoff.finished:
                    if handoff.published is not published:
                        raise ValueError("delivery handoff disposition conflicts")
                    # Idempotence is observational, including after pruning.
                    return
                if handoff.published and not published:
                    raise ValueError("delivery handoff disposition conflicts")
                if published:
                    if transaction is None:
                        raise ValueError("delivery handoff has no issued attempt")
                    if self._closing or transaction._reads_sealed:
                        raise RuntimeError("delivery is sealed")
                # Validate future release before the disposition stores. Actual
                # removal follows completion ownership confirmation, not finish.
                self._prepare_delivery_release_locked(
                    transaction, handoff=handoff, finished=True)
                handoff.published = published
                handoff.finished = True

    def _complete_delivery_handoff(self, handoff, outcome, completion):
        from .client import _DeliveryCompletion

        if type(outcome) is not _WorkerOutcome or type(completion) is not _DeliveryCompletion:
            raise TypeError("delivery completion requires private carrier and completion")
        with self.lock:
            self._authenticate_handoff_locked(handoff)
            transaction = handoff.tx
        with transaction.state if transaction is not None else nullcontext():
            with self.lock:
                self._authenticate_handoff_locked(handoff)
                already_done = completion.done()
                if already_done and (completion.result() is not outcome
                                     or handoff.creator_outcome is not outcome
                                     or not handoff.creator_done):
                    raise ValueError("delivery completion ownership conflicts")
                prepared = _capture_worker(
                    self._prepare_delivery_release_locked, transaction, handoff=handoff,
                    creator_done=True, publication_pending=not handoff.finished)
                if prepared.error is not None:
                    self._delivery_handoffs[id(handoff)] = handoff
                    if transaction is not None:
                        self.active.add(transaction)
                    if already_done:
                        handoff.publication_pending = True
                        self._retain_delivery_failure_locked(transaction, handoff, prepared)
                        return
                    outcome = _settle_owned(outcome, secondary=(prepared,))
                can_release = prepared.error is None
                release = prepared.value
                publication_pending = not can_release or not handoff.finished
                commit = self._commit_delivery_release_locked
                publish = completion.publish
                pending, active = self._delivery_handoffs, self.active
                retain_failure, key = self._retain_delivery_failure_locked, id(handoff)
                # No fallible discovery or settlement after immutable publication.
                if not already_done:
                    publish(outcome)
                handoff.creator_outcome = outcome
                handoff.creator_done = True
                handoff.publication_pending = publication_pending
                if can_release:
                    try:
                        commit(release)
                    except BaseException as error:
                        # Removal faults are owner history, never a replacement
                        # for an immutable creator completion. Retain both roots.
                        handoff.publication_pending = True
                        pending[key] = handoff
                        if transaction is not None:
                            active.add(transaction)
                        retain_failure(transaction, handoff, _WorkerOutcome(error=error))

    def _reconcile_delivery_handoff(self, handoff):
        """Recover a DONE creator from durable owner state, without its local completion."""
        with self.lock:
            self._authenticate_handoff_locked(handoff)
            transaction = handoff.tx
        outcome = _WorkerOutcome()
        with transaction.state if transaction is not None else nullcontext():
            with self.lock:
                self._authenticate_handoff_locked(handoff)
                if not handoff.creator_done:
                    return
                if type(handoff.creator_outcome) is not _WorkerOutcome:
                    raise RuntimeError("delivery creator completion is not durable")
                # A committed publication is never converted to unpublished,
                # even when an unexpected commit fault left finish incomplete.
                if not handoff.finished and not handoff.published:
                    outcome = _capture_worker(
                        self._finish_delivery_handoff, handoff, published=False)
                if outcome.error is None:
                    prepared = _capture_worker(
                        self._prepare_delivery_release_locked, transaction, handoff=handoff,
                        finished=True, publication_pending=False)
                    if prepared.error is not None:
                        outcome = prepared
                    else:
                        commit = self._commit_delivery_release_locked
                        handoff.finished = True
                        handoff.publication_pending = False
                        outcome = _capture_worker(commit, prepared.value)
                if outcome.error is not None:
                    handoff.publication_pending = True
                    self._delivery_handoffs[id(handoff)] = handoff
                    if transaction is not None:
                        self.active.add(transaction)
                    self._retain_delivery_failure_locked(transaction, handoff, outcome)
        _resolve_owned(outcome)

    def _reserve_delivery(self, body, *, cancelled=None, handoff=None):
        event = threading.Event() if cancelled is None else cancelled
        transaction = _OwnedAttempt(self, body, event)
        with self.lock:
            if handoff is not None:
                self._authenticate_handoff_locked(handoff)
                if (handoff.bound or handoff.tx is not None or handoff.finished
                        or handoff.creator_done or handoff.published
                        or handoff.publication_pending
                        or self._delivery_handoffs.get(id(handoff)) is not handoff):
                    raise ValueError("delivery handoff already used")
            if self._closing:
                raise NetworkError("client is closed")
            if len(self.active) >= 8:
                raise NetworkError("client already owns eight response attempts")
            self.active.add(transaction)
            transaction._issued = True
            if handoff is not None:
                transaction.handoff = handoff
                handoff.tx = transaction
                handoff.bound = True
        # Context/import/generator setup is fallible, but now has durable custody.
        initialized = _capture_worker(transaction.initialize)
        if initialized.error is not None:
            transaction.acquisition = initialized
            _resolve_owned(initialized)
        return transaction

    def _continue_delivery(self, transaction):
        return self._authenticate_delivery(transaction).continue_delivery()

    def _cancel_delivery(self, transaction):
        self._authenticate_delivery(transaction).cancel()

    def _retire_delivery(self, transaction):
        transaction = self._authenticate_delivery(transaction)
        transaction.retire()
        if not self._delivery_retired(transaction):
            raise RuntimeError("delivery has not physically retired")

    def _delivery_retired(self, transaction):
        self._authenticate_delivery(transaction)
        with self.lock:
            return transaction._retired

    def create(self, body, cancelled=None):
        transaction = self._reserve_delivery(body, cancelled=cancelled)
        return self._continue_delivery(transaction)

    async def async_create(self, body):
        from .client import _DeliveryCompletion

        # Allocate callback-free completion before acquiring any admission seat.
        completion = _DeliveryCompletion()
        completion_result = completion.result
        handoff = transaction = observer = None
        parent = _OwnedWaitState()
        cleanup_started = finish_attempted = False
        terminal = _WorkerOutcome()

        def delivered(outcome):
            parent.fail(outcome)
            parent.caller_cancel(outcome.error)

        async def call(function, *args):
            outcome = await _capture_async(_owned_thread(
                function, *args, cancel=parent.cancel, caller_delivery=observer))
            return parent.settle(outcome)

        async def cleanup_unpublished():
            nonlocal transaction, observer, terminal, cleanup_started, finish_attempted
            if handoff is None or handoff.published:
                return
            if transaction is None:
                transaction = handoff.tx
            if transaction is not None and not cleanup_started:
                # A failed commit may follow the precommit observer close. New
                # cleanup observation is still parent-only, never a worker arg.
                if observer is None or observer._task is None:
                    observer = _CallerDeliveryObserver(asyncio.current_task(), delivered)
                parent.cancel = lambda: self._cancel_delivery(transaction)
                cleanup_started = True
                signalled = _capture_worker(self._cancel_delivery, transaction)
                snapshot = _capture_worker(transaction.retirement_snapshot)
                retired = snapshot if snapshot.error is not None else snapshot.value
                if retired is None:
                    retired = await call(self._retire_delivery, transaction)
                terminal = _settle_owned(terminal, primary=parent.primary,
                                         secondary=(signalled, retired))
            if not finish_attempted:
                finish_attempted = True
                finished = _capture_worker(
                    self._finish_delivery_handoff, handoff, published=False)
                if finished.error is not None:
                    with transaction.state if transaction is not None else nullcontext():
                        with self.lock:
                            if not handoff.published:
                                handoff.finished = False
                            handoff.publication_pending = True
                terminal = _settle_owned(terminal, primary=parent.primary,
                                         secondary=(finished,))

        async def acquire():
            nonlocal handoff, transaction, observer, terminal
            handoff = self._new_delivery_handoff()
            observer = _CallerDeliveryObserver(asyncio.current_task(), delivered)
            # A bound reservation remains recoverable even if initialize raises.
            transaction = self._reserve_delivery(body, handoff=handoff)
            parent.cancel = lambda: self._cancel_delivery(transaction)
            terminal = await call(self._continue_delivery, transaction)
            if terminal.error is None and transaction.streaming:
                terminal = _capture_worker(
                    _PlannedAsyncStream, self, transaction, terminal.value)
                if terminal.error is None:
                    with transaction.state:
                        transaction.async_delivery = terminal.value
            # All creator exit policy and the final delivering await precede
            # publication. Worker CancelledError is never delivery evidence.
            await parent.completion_checkpoint()
            terminal = parent.settle(terminal)

        async def finalize():
            nonlocal terminal
            # One terminal finalizer covers acquisition, adoption, cleanup,
            # policies, finish and bookkeeping, including postcommit faults.
            try:
                if terminal.error is None:
                    closed = _capture_worker(observer.close)
                    terminal = _settle_owned(terminal, primary=parent.primary,
                                             secondary=(closed,))
                    if terminal.error is None:
                        with transaction.state:
                            with self.lock:
                                self._authenticate_handoff_locked(handoff)
                                prepared = self._prepare_delivery_release_locked(
                                    transaction, handoff=handoff, creator_done=True,
                                    finished=True, publication_pending=False)
                                commit = self._commit_delivery_release_locked
                                publish = completion.publish
                                finish = self._finish_delivery_handoff
                                pending, active = self._delivery_handoffs, self.active
                                retain_failure = self._retain_delivery_failure_locked
                                key = id(handoff)
                                # Every fallible operand/policy is prepared.
                                # Finish rechecks closing/read seal atomically.
                                handoff.publication_pending = True
                                finish(handoff, published=True)
                                publish(terminal)
                                handoff.creator_outcome = terminal
                                handoff.creator_done = True
                                handoff.publication_pending = False
                                try:
                                    commit(prepared)
                                except BaseException as error:
                                    handoff.publication_pending = True
                                    pending[key] = handoff
                                    active.add(transaction)
                                    retain_failure(transaction, handoff, _WorkerOutcome(error=error))
            except BaseException as error:
                if completion.done():
                    raise
                else:
                    terminal = _settle_owned(terminal, primary=parent.primary,
                                             secondary=(_WorkerOutcome(error=error),))
            finally:
                if not completion.done():
                    if handoff is not None and handoff.published:
                        with transaction.state if transaction is not None else nullcontext():
                            with self.lock:
                                handoff.publication_pending = True
                    # Never false-finish or clean up a committed publication.
                    cleaned = await _capture_async(cleanup_unpublished())
                    terminal = _settle_owned(terminal, primary=parent.primary,
                                             secondary=(cleaned,))
                    if observer is not None:
                        closed = _capture_worker(observer.close)
                        terminal = _settle_owned(terminal, primary=parent.primary,
                                                 secondary=(closed,))
                    if handoff is None:
                        completion.publish(terminal)
                    else:
                        self._complete_delivery_handoff(handoff, terminal, completion)
                terminal = completion_result()

        try:
            acquired = await _capture_async(acquire())
            if acquired.error is not None:
                terminal = _settle_owned(terminal, primary=parent.primary,
                                         secondary=(acquired,))
        except BaseException as error:
            terminal = _settle_owned(terminal, primary=parent.primary,
                                     secondary=(_WorkerOutcome(error=error),))
        finally:
            # Capture the entire finalizer, not merely its individual cleanup
            # calls: policy/ledger/bookkeeping faults also get a terminal DONE.
            finalizer_error = None
            try:
                await finalize()
            except BaseException as error:
                finalizer_error = error
            if finalizer_error is not None:
                finalized = _WorkerOutcome(error=finalizer_error)
                if not completion.done():
                    terminal = _settle_owned(terminal, primary=parent.primary,
                                             secondary=(finalized,))
                    if observer is not None:
                        closed = _capture_worker(observer.close)
                        terminal = _settle_owned(terminal, primary=parent.primary,
                                                 secondary=(closed,))
                    completion.publish(terminal)
                # A finalized completion is immutable. Unexpected later failure
                # is separate owner history; retain roots for confirmed retry.
                if handoff is not None:
                    if transaction is None:
                        transaction = handoff.tx
                    with transaction.state if transaction is not None else nullcontext():
                        with self.lock:
                            handoff.creator_outcome = completion_result()
                            handoff.creator_done = True
                            handoff.publication_pending = True
                            self._delivery_handoffs[id(handoff)] = handoff
                            if transaction is not None:
                                self.active.add(transaction)
                            self._retain_delivery_failure_locked(transaction, handoff, finalized)
            terminal = completion_result()
        # Error presentation/ledger was settled before immutable publication.
        # Do not re-settle or replace its full carrier after completion is DONE.
        if terminal.error is not None:
            raise terminal.error
        return terminal.value

    def planning(self, response_id):
        from pllm.plan import PlanningResult
        from pllm.deployment.network import strict_load

        with self.lock:
            return PlanningResult.from_spec(strict_load(self._decisions[response_id]))

    def list_models(self):
        return {"object": "list", "data": [
            {"id": model, "object": "model", "created": 0, "owned_by": "pllm"}
            for model in getattr(self.factory, "model_ids", ())
        ]}

    def retrieve(self, response_id):
        from .types import Response
        from pllm.deployment.network import strict_load

        with self.lock:
            return Response.from_dict(strict_load(self.records[response_id]))

    def evict_response(self, response_id):
        with self.lock:
            self.records.pop(response_id, None)
            self._decisions.pop(response_id, None)

    def cancel(self, response_id):
        from .types import Response

        with self.lock:
            streams = tuple(self.active)
        for stream in streams:
            if stream.response_id == response_id:
                stream.close()
                response = dict(stream.last_response)
                if response.get("status") not in {"completed", "incomplete", "cancelled"}:
                    response["status"] = "cancelled"
                self._remember({"response": response}, None)
                return Response.from_dict(response)
        return self.retrieve(response_id)

    def preprocess(self, *args, **kwargs):
        raise NetworkError("automatic admission prepares within each bounded response attempt")

    prepare_response = preprocess
    prepared_rows_for_response = preprocess
    prepared_inventory_status = preprocess

    def close(self):
        outcomes = []
        with self.lock:
            self._closing = True
            registrations = tuple(self._delivery_handoff_registrations.values())
        # Snapshot references outlive every mutex scope, including successful
        # rollback/unrooting. No failed registration needs ordinary issued auth.
        for registration in registrations:
            with self.lock:
                if dict.get(self._delivery_handoff_registrations, registration.key) is not registration:
                    continue
                retried = _capture_worker(self._retry_delivery_registration_locked, registration)
                if retried.error is not None:
                    failed_pass = _PlannedRegistrationPass(registration.staged)
                    failed_pass.terminal = retried
                    registration.staged = failed_pass
            if retried.error is not None:
                if registration.original is not None:
                    outcomes.append(registration.original)
                outcomes.append(retried)
            else:
                outcomes.extend(retried.value)
        with self.lock:
            streams = tuple(self.active)
            pending_registrations = tuple(self._delivery_handoff_registrations.values())
            handoffs = tuple(handoff for handoff in self._delivery_handoffs.values()
                             if not any(handoff is record.handoff for record in pending_registrations))
            extent = bool(self._execution_extents.get(threading.get_ident(), 0))
        # Every callback holding ANY execution extent must defer the whole owner,
        # not merely its own attempt. Two callbacks must never join each other.
        bindings = []
        for handoff in handoffs:
            outcomes.append(_capture_worker(self._reconcile_delivery_handoff, handoff))
        for stream in streams:
            with self.lock:
                if stream not in self.active:
                    continue
            outcomes.append(_capture_worker(self._cancel_delivery, stream))
            outcomes.append(_capture_worker(stream.seal_reads))
            with stream.state:
                with self.lock:
                    handoff = stream.handoff
                    creator_pending = (handoff is not None
                                       and not handoff.creator_done)
                    physically_retired = stream._retired
            if creator_pending:
                continue
            if physically_retired:
                if handoff is not None:
                    outcomes.append(_capture_worker(self._reconcile_delivery_handoff, handoff))
                else:
                    with stream.state:
                        with self.lock:
                            prepared = _capture_worker(self._prepare_delivery_release_locked, stream)
                            released = (prepared if prepared.error is not None else
                                        _capture_worker(self._commit_delivery_release_locked, prepared.value))
                            if released.error is not None:
                                self.active.add(stream)
                                self._retain_delivery_failure_locked(stream, None, released)
                            outcomes.append(released)
                # A completed cleanup generation never gates release recovery.
                continue
            bound = _capture_worker(stream.bind_retirement, explicit=not extent)
            if bound.error is None:
                bindings.append((stream, bound.value))
            else:
                outcomes.append(bound)
        if extent:
            self._defer_retirements(bindings)
            outcomes.append(_WorkerOutcome(error=RuntimeError(
                "client close deferred until owner execution unwinds")))
            with self.lock:
                pending = bool(self.active or self._delivery_handoffs
                               or self._delivery_handoff_registrations)
            if pending:
                outcomes.append(_WorkerOutcome(error=RuntimeError(
                    "client close pending delivery handoff or retirement; retry close")))
            _resolve_owned(_settle_owned(_WorkerOutcome(), secondary=outcomes))
        for stream, retirement in bindings:
            outcomes.append(_capture_worker(stream._run_retirement, retirement))
        with self.lock:
            creators_pending = (bool(self._delivery_handoff_registrations)
                                or any(not handoff.creator_done
                                       for handoff in self._delivery_handoffs.values()))
        if not creators_pending:
            swept = _capture_worker(self._drain_deferred)
            outcomes.append(swept if swept.error is not None else swept.value)
        with self.lock:
            remaining_registrations = tuple(self._delivery_handoff_registrations.values())
            remaining_handoffs = tuple(handoff for handoff in self._delivery_handoffs.values()
                                      if not any(handoff is record.handoff for record in remaining_registrations))
        for handoff in remaining_handoffs:
            outcomes.append(_capture_worker(self._reconcile_delivery_handoff, handoff))
        with self.lock:
            pending = bool(self.active or self._delivery_handoffs
                           or self._delivery_handoff_registrations)
            if not pending:
                self.records.clear()
                self._decisions.clear()
        if pending:
            outcomes.append(_WorkerOutcome(error=RuntimeError(
                "client close pending delivery handoff or retirement; retry close")))
        _resolve_owned(_settle_owned(_WorkerOutcome(), secondary=outcomes))
