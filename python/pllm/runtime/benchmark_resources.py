"""Bounded same-window process RSS sampling for native benchmark roles."""
from __future__ import annotations

import json
import os
import math
import select
import signal
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from asyncio import CancelledError

import psutil

from .client_process_usage import ClientUsagePopen as _TRUSTED_CLIENT_POPEN
from .benchmark_memory import BenchmarkMemoryError as _BenchmarkMemoryError


_TRUSTED_POPEN = subprocess.Popen
_TRUSTED_POPEN_INIT = _TRUSTED_POPEN.__init__
_TRUSTED_POPEN_WAIT = _TRUSTED_POPEN.wait
_TRUSTED_POPEN_POLL = _TRUSTED_POPEN.poll
_TRUSTED_CLIENT_POPEN_INIT = _TRUSTED_CLIENT_POPEN.__init__


_POLICY_MAX_IDENTITIES = 256
_POLICY_HIGH_CHURN_MAX_IDENTITIES = 1024
_POLICY_OBSERVATION_SECONDS = 0.5
_POLICY_CLEANUP_SECONDS = 30.0
_MAX_OWNED_RESULT_BYTES = 64 << 10
_POLICY_SCOPE = "controller_registered_helpers_workers_observed_owned_descendants.v1"
_POLICY_WINDOW = "before_final_observation"
_POLICY_LIMITATIONS = ("Periodic sequential sampled RSS may miss short children/inter-sample peaks; "
    "no hard RSS cap, every-fork preflight or OS-hard deadline. Enforcement continues through "
    "publication and monitor retirement; serialized extrema precede final observations, not shutdown. "
    "Kernel calls and output writes are not preemptible; failed cleanup is not monitored-byte assurance.")
_POLICY_HOST_FIELDS = {"schema", "abi", "counter_source", "page_size_source",
    "available_estimate_source", "free_source", "headroom_metric", "page_bytes",
    "free_count_including_speculative", "speculative_count", "inactive_count", "free_bytes",
    "available_estimate_bytes", "physical_total_bytes", "swap_used_bytes", "swapout_pages",
    "swapout_bytes", "pageout_bytes_diagnostic", "pressure"}


# Trusted process-local admission lock, not an OS-hard deadline or a certificate
# against arbitrary native-lock failure. A quarantined owner blocks new suites;
# there is deliberately no implicit reset, recovery service or tombstone list.
_CONTROLLED_ENTRY_LOCK = threading.Lock()
_CONTROLLED_ENTRY = None
_CONTROLLED_ROOT_KEY = "_pllm_controlled_physical_root"


def _format_policy_message(record):
    return str(record.format_input)[:512]


_FLOOR_DIAGNOSTIC_FALLBACK = (
    "resource policy available floor violated; diagnostic formatting unavailable")


def _format_available_floor(row, phase, floor, identity):
    # Validated CURRENT row only. Darwin availability includes speculative pages
    # in free_count + inactive_count; free_bytes is NOT the admission metric.
    available = row["available_estimate_bytes"]
    return (f"resource policy available floor violated; phase={phase}; "
        f"available={available} bytes ({available / (1 << 30):.3f} GiB); "
        f"required={floor} bytes ({floor / (1 << 30):.3f} GiB); "
        f"availability_identity={identity}; reason=available_floor_violated")


class _ScopeRecord:
    """Pre-rooted operational acknowledgement and independent capture failures."""

    __slots__ = ("phase", "started", "action_ack", "raw_value", "raw_error",
                 "fulloutcome", "capture_error", "bookkeeping_error", "next",
                 "retirement_state", "action", "args", "kwargs", "raw_only", "format_record",
                 "format_input", "enforcement_error")

    def __init__(self, phase, *, formatting=False):
        self.phase = phase
        self.started = self.action_ack = False
        self.raw_value = self.raw_error = self.fulloutcome = None
        self.enforcement_error = None
        self.capture_error = self.bookkeeping_error = self.next = None
        self.retirement_state = "UNATTEMPTED"
        self.action = _format_policy_message if formatting else None
        self.args = (self,) if formatting else ()
        self.kwargs = {}
        self.raw_only = False
        self.format_input = None
        self.format_record = None if formatting else _ScopeRecord(phase + "_format", formatting=True)

    def bind(self, action, *args, **kwargs):
        if self.started:
            raise RuntimeError("controlled action already attempted")
        self.action, self.args, self.kwargs = action, args, kwargs
        return self


class _CompletionCorrectionRefused(RuntimeError):
    """Private fixed diagnostic: failure never authorizes destination mutation."""


class _ControlledEntry:
    __slots__ = ("scope", "state", "primaryraw", "phase", "parentfulloutcome",
                 "rawparenterror", "records", "head", "tail", "associationack",
                 "historycomplete", "detachedref", "record_lock", "incomplete",
                 "terminal_failure", "correction_refusal", "deadline", "original",
                 "outcome_type", "writers", "directories", "launches", "members",
                 "initialized", "failed", "output", "delivering_original",
                 "admission_refusal", "custody_error", "init_policy", "init_snapshot", "init_high_churn",
                 "init_clock", "init_process_factory", "setup_action", "render_required", "prompt_stream",
                 "isolated_launch_attempted", "exact_launch_attempted")

    def __init__(self):
        # Inert storage, errors and emergency phase callbacks exist BEFORE claim.
        # No policy readings, to_spec, scope construction or model/filesystem work.
        self.scope = None
        self.state = "PREPARED"
        self.primaryraw = self.phase = self.parentfulloutcome = self.rawparenterror = None
        self.records = {name: _ScopeRecord(name) for name in (
            "primary", "failure", "refusal", "abort", "retire", "monitor_stop",
            "finish", "association", "parent", "render", "start", "setup",
            "outer", "monitor_run", "terminal_budget", "init", "diagnostics", "input_adapter",
            "monitor_join", "monitor_exit", "result", "releaseprep", "start_check",
            "prompt_acquire", "prompt_body", "prompt_close")}
        self.head = self.tail = None
        self.associationack = self.historycomplete = False
        self.detachedref = None
        self.record_lock = threading.Lock()
        self.incomplete = self.initialized = self.failed = False
        self.delivering_original = False
        self.deadline = self.original = self.outcome_type = self.output = None
        self.init_policy = self.init_snapshot = self.init_clock = self.init_process_factory = None
        self.init_high_churn = False
        self.setup_action = None
        self.render_required = False
        self.prompt_stream = None
        self.isolated_launch_attempted = self.exact_launch_attempted = False
        self.writers = self.directories = self.launches = self.members = None
        self.terminal_failure = RuntimeError("resource-controlled benchmark incomplete")
        self.admission_refusal = RuntimeError("controlled benchmark custody unavailable")
        self.custody_error = RuntimeError("controlled benchmark custody changed")
        self.correction_refusal = _CompletionCorrectionRefused(
            "report correction refused: atomic destination custody unavailable")
        self.records["terminal_budget"].bind(self._budget)
        self.records["init"].bind(self._initialize_scope)
        self.records["setup"].bind(self._setup_scope)
        self.records["primary"].bind(self._primary_capture)
        self.records["diagnostics"].bind(self._diagnostics_scope)
        self.records["refusal"].bind(self._refuse)
        self.records["retire"].bind(self._retire)
        self.records["monitor_stop"].bind(self._stop)
        self.records["monitor_join"].bind(self._join)
        self.records["parent"].bind(self._parent)
        self.records["association"].bind(self._associate)
        self.records["releaseprep"].bind(self._release_prep)
        self.records["prompt_close"].bind(self._close_prompt)

    def _close_prompt(self):
        if not self.records["prompt_acquire"].started:
            return
        if self.prompt_stream is None:
            raise RuntimeError("controlled prompt acquisition uncertain")
        self.scope.remaining(self.scope.operation_deadline(30.0))
        return self.prompt_stream.close()

    def root(self, error, phase):
        if self.primaryraw is None:
            self.primaryraw, self.phase = error, phase

    def _initialize_scope(self):
        return self.scope._initialize(self.init_policy, snapshot=self.init_snapshot,
            high_churn=self.init_high_churn,
            clock=self.init_clock, process_factory=self.init_process_factory)

    def _setup_scope(self):
        return self.setup_action()

    def _primary_capture(self):
        self.capture(self.records["primary"])

    def _diagnostics_scope(self):
        if self.initialized:
            return self.scope._project_diagnostics(self.records["diagnostics"].format_record)

    def capture(self, record):
        if record.fulloutcome is not None or record.capture_error is not None:
            return
        try:
            if self.outcome_type is None:
                from .planned_client import _WorkerOutcome
                self.outcome_type = _WorkerOutcome
            record.fulloutcome = self.outcome_type(
                value=None if record.raw_error is not None else record.raw_value,
                error=record.raw_error)
        except BaseException as exc:
            record.capture_error = exc
            record.raw_only = self.incomplete = True
            self.root(exc, record.phase)

    def run(self, record):
        if record.started:
            if record.raw_error is not None:
                raise record.raw_error
            if not record.action_ack:
                raise self.terminal_failure
            if record.capture_error is not None:
                raise record.capture_error
            return record.raw_value
        record.started = True
        record.retirement_state = "UNKNOWN"
        try:
            record.raw_value = record.action(*record.args, **record.kwargs)
            record.action_ack = True  # BEFORE carrier allocation/settlement.
            record.retirement_state = "RETURNED"
        except BaseException as exc:
            if record.raw_error is None:
                record.raw_error = exc
            self.root(exc, record.phase)
            self.capture(record)
            raise
        self.capture(record)
        if record.capture_error is not None:
            raise record.capture_error
        return record.raw_value

    def attempt(self, record):
        if record.started:
            return  # Neither native replay nor re-raising a stored foreign error.
        try:
            self.run(record)
        except BaseException:
            pass  # Raw/capture fields already rooted; next independent phase runs.

    def records_iter(self):
        for record in self.records.values():
            yield record
            yield record.format_record
        record = self.head
        while record is not None:
            yield record
            yield record.format_record
            record = record.next
        for head in (self.writers, self.directories, self.launches, self.members):
            owner = head
            while owner is not None:
                for record in owner.records.values():
                    yield record
                    yield record.format_record
                owner = owner.previous

    def _budget(self):
        if self.deadline is None:
            scope = self.scope
            clock = time.monotonic if scope is None else getattr(scope, "clock", time.monotonic)
            self.deadline = clock() + _POLICY_CLEANUP_SECONDS
            if scope is not None:
                for name in ("command_deadline", "terminal_deadline", "cleanup_deadline", "local_deadline"):
                    value = getattr(scope, name, None)
                    if value is not None:
                        self.deadline = min(self.deadline, value)
                scope.terminal_deadline = self.deadline

    def _refuse(self):
        raise self.correction_refusal

    def _retire(self):
        try:
            if self.initialized:
                self.scope._retire(_check=False)
        except BaseException as exc:
            record = self.records["retire"]
            record.raw_error = exc
            self.root(exc, record.phase)
            self.capture(record)
            raise
        finally:
            # A deadline/diagnostic failure before the aggregate loop cannot
            # prevent independent prebound cleanup attempts on admitted owners.
            for head in (self.launches, self.members):
                owner = head
                while owner is not None:
                    owner.cleanup()
                    owner = owner.previous

    def _stop(self):
        if self.initialized:
            self.scope._stop_monitor_intent()

    def _join(self):
        if self.scope is not None:
            self.scope._join_monitor()

    def _parent(self):
        from .planned_client import _WorkerOutcome, _settle_owned
        secondary = []
        for record in self.records_iter():
            if record is self.records["parent"]:
                continue
            if record.started and (record.fulloutcome is None or record.raw_only
                    or record.capture_error is not None or record.bookkeeping_error is not None):
                self.incomplete = True
            if record.fulloutcome is not None:
                secondary.append(record.fulloutcome)
        fresh = _WorkerOutcome(error=RuntimeError("private resource-controlled terminal history"))
        self.parentfulloutcome = fresh
        self.parentfulloutcome = _settle_owned(fresh, secondary=secondary)
        self.historycomplete = not self.incomplete

    def _associate(self):
        from .planned_client import _owned_instance_dict
        native, entries = _owned_instance_dict(self.original)
        if any(key == _CONTROLLED_ROOT_KEY for key, value in entries):
            raise RuntimeError("physical custody attribute occupied")
        dict.__setitem__(native, _CONTROLLED_ROOT_KEY, self)
        if dict.__getitem__(native, _CONTROLLED_ROOT_KEY) is not self:
            raise RuntimeError("physical custody association uncertain")
        self.associationack = True

    def _release_prep(self):
        if not self.historycomplete or self.incomplete:
            raise self.terminal_failure
        if self.failed and (not self.associationack or not self.delivering_original):
            raise self.terminal_failure
        if not self.failed and not self.acceptance_complete():
            raise self.terminal_failure
        if not _physical_custody_complete(self):
            raise self.terminal_failure
        if not self.failed and self.scope is not None:
            self.scope.remaining(self.scope.terminal_deadline)

    def acceptance_complete(self):
        if self.scope is None or not getattr(self.scope, "finished", False):
            return False
        for name in ("result", "finish"):
            record = self.records[name]
            if (not record.action_ack or record.raw_error is not None
                    or record.fulloutcome is None or record.capture_error is not None):
                return False
        if self.render_required and not self.records["render"].action_ack:
            return False
        if self.output is not None:
            stage = self.writers
            if (stage is None or stage.document is None or stage.document["complete"] is not True
                    or not stage.publish_record.action_ack or stage.file_state != "PUBLISHED"):
                return False
        return True

    def fail(self, original, *, delivering_original=True, outward=None):
        self.root(original, "terminal")
        if self.records["parent"].started:
            # A late failure cannot reuse an earlier successful aggregate as
            # proof of the now-expanded history. Keep this exact entry rooted.
            self.historycomplete = False
            self.incomplete = True
        self.failed = True
        self.state = "TERMINATING"
        if self.initialized:
            self.scope.state = "TERMINATING"
        self.original = original
        self.delivering_original = delivering_original
        primary = self.records["primary"]
        if not primary.started:
            primary.started = True
            primary.raw_error = self.primaryraw
            self.capture(primary)
        outer = self.records["outer"]
        secondary = original if outward is None else outward
        if secondary is not self.primaryraw and not outer.started:
            outer.started = True
            outer.raw_error = secondary
            self.capture(outer)
        self.attempt(self.records["terminal_budget"])
        self.attempt(self.records["refusal"])
        self.attempt(self.records["retire"])
        # Keep monitor active through every available private writer/directory.
        for head in (self.writers, self.directories):
            owner = head
            while owner is not None:
                owner.cleanup()
                owner = owner.previous
        self.attempt(self.records["prompt_close"])
        self.attempt(self.records["monitor_stop"])
        self.attempt(self.records["monitor_join"])
        # Every admitted owner has prebound independent cleanup. No allocation
        # or adoption list is needed after an earlier capture/bookkeeping error.
        # Include members admitted by the still-live monitor during retirement.
        # Previously acknowledged native actions are never replayed; late
        # admitted owners already have their own fixed cleanup reservations.
        for head in (self.launches, self.members, self.writers, self.directories):
            owner = head
            while owner is not None:
                owner.cleanup()
                owner = owner.previous
        self.state = "QUARANTINED"
        self.attempt(self.records["parent"])
        self.rawparenterror = self.records["parent"].raw_error
        self.attempt(self.records["association"])
        self.attempt(self.records["releaseprep"])
        if self.records["releaseprep"].action_ack and not self.incomplete:
            _release_controlled_entry(self, "RELEASED")

    def _failure_custody(self, *, cleanup_returned):
        """Bounded projection of recorded evidence only; no locks or actions."""
        def phase(record):
            return {"started": record.started, "ack": record.action_ack, "error": any(
                error is not None for error in (record.raw_error, record.capture_error,
                                               record.bookkeeping_error, record.enforcement_error))}

        def pid_field(pid):
            return pid if type(pid) is int and 0 < pid < 1 << 31 else None

        def birth_field(owner, pid):
            birth = owner.birth
            if (pid is not None and owner.initialized and type(birth) is tuple
                    and len(birth) == 2 and type(birth[0]) is int and birth[0] == pid
                    and type(birth[1]) in (int, float) and 0 < birth[1] < 1 << 63):
                return birth
            return None

        def wait_status(record):
            status = record.raw_value
            return status if record.action_ack and type(status) is int and -255 <= status <= 255 else None

        def acknowledged(evidence):
            return evidence["started"] and evidence["ack"] and not evidence["error"]

        scope = self.scope
        controller = scope.controller if scope is not None else None
        controller_pid = pid_field(controller[0]) if controller is not None else None
        started = getattr(scope, "monitor_start_attempted", False)
        joined = getattr(scope, "monitor_joined", False)
        exited = getattr(scope, "monitor_exited", False)
        state = self.state if cleanup_returned and self.state in ("RELEASED", "QUARANTINED") else "UNKNOWN"
        unknown = (state == "UNKNOWN" or controller_pid is None or self.incomplete
                   or not self.historycomplete or getattr(scope, "discovery_unknown", False)
                   or (started and not (joined and exited)))
        cleanup = {name: phase(self.records[name])
                   for name in ("retire", "monitor_stop", "monitor_join", "monitor_exit", "releaseprep")}
        launches = []
        owner = self.launches
        # The Q54 build has at most five stages and Mode 8 has two children.
        # Bound traversal even for other or mixed command sequences.
        for _ in range(5):
            if owner is None:
                break
            if owner.isolated_group:
                pgid = pid_field(owner.group_pid)
                birth = birth_field(owner, pgid)
                wait = owner.records["wait"]
                status = wait_status(wait)
                absent = owner.records["group_absent"]
                unknown = unknown or birth is None or status is None or not absent.action_ack
                launches.append({"pgid": pgid, "birth": birth, "wait_status": status,
                                  "wait": phase(wait), "group_absent": phase(absent),
                                  "group_kill": phase(owner.records["group_kill"])})
            elif owner.exact_exit_deadline is not None:
                pid = pid_field(owner.exact_pid)
                birth = birth_field(owner, pid)
                status = wait_status(owner.records["wait"])
                wait = phase(owner.records["wait"])
                acquisition = {name: phase(owner.records[name])
                               for name in ("create", "pipes", "adapters", "adopt")}
                retirement = {name: phase(owner.records[name])
                              for name in ("discovery_before", "term", "kill", "discovery_after", "drain")}
                stdio_complete = (all(pipe in ("ABSENT", "CLOSED") for pipe in owner.pipe_states)
                                  and all(acknowledged(phase(owner.records[name]))
                                          for name in ("stdin", "stdout", "stderr")))
                # Report the recorded scope state separately from evidence sufficiency.
                # A physical join can succeed after a failed monitor exit record.
                unknown = (unknown or state != "RELEASED" or not started or not acknowledged(wait)
                           or getattr(scope, "discovery_in_progress", False)
                           or getattr(scope, "custody_incomplete", False)
                           or birth is None or status is None or not stdio_complete
                           or not all(acknowledged(row) for row in
                                      (*cleanup.values(), *acquisition.values(), *retirement.values())))
                launches.append({"pid": pid, "birth": birth, "wait_status": status,
                                 **acquisition, "wait": wait, "cleanup": retirement,
                                 "stdio_complete": stdio_complete})
            else:
                unknown = True
            owner = owner.previous
        return state, {
            "history_complete": self.historycomplete, "incomplete": self.incomplete,
            "controller_pid": controller_pid, "unknown": unknown or owner is not None or not launches,
            "launch_overflow": owner is not None, "launches": launches,
            "cleanup": cleanup,
            "monitor": {"start_attempted": started, "joined": joined, "exited": exited},
        }


def _claim_controlled_entry(entry):
    global _CONTROLLED_ENTRY
    admitted = False
    with _CONTROLLED_ENTRY_LOCK:
        if _CONTROLLED_ENTRY is entry and entry.state in ("ACTIVE", "TERMINATING"):
            admitted = True
        elif _CONTROLLED_ENTRY is None and entry.state == "PREPARED":
            _CONTROLLED_ENTRY = entry
            entry.state = "ACTIVE"
            admitted = True
    if not admitted:
        raise entry.admission_refusal


def _physical_custody_complete(entry):
    """Single affirmative physical gate; exception reachability is NOT retirement.

    Future SourceB storage/readers are not implemented or certified here. Trusted
    native locks and cooperative calls cannot certify arbitrary primitive faults.
    """
    scope = entry.scope
    acquire = entry.records["prompt_acquire"]
    if acquire.started and (not acquire.action_ack or entry.prompt_stream is None
            or not entry.records["prompt_close"].action_ack):
        return False
    if scope is not None and getattr(scope, "monitor_start_attempted", False):
        if not getattr(scope, "monitor_joined", False):
            return False
    if scope is not None and getattr(scope, "discovery_unknown", False):
        return False
    for head in (entry.launches, entry.members, entry.writers, entry.directories):
        owner = head
        while owner is not None:
            if not owner.physical_complete():
                return False
            owner = owner.previous
    return True


def _release_controlled_entry(entry, state):
    global _CONTROLLED_ENTRY
    if (not _physical_custody_complete(entry) or not entry.historycomplete
            or entry.incomplete or entry.records["releaseprep"].capture_error is not None
            or not entry.records["releaseprep"].action_ack
            or entry.records["releaseprep"].fulloutcome is None
            or not entry.failed and not entry.acceptance_complete()
            or entry.failed and (not entry.associationack or not entry.delivering_original)):
        entry.state = "QUARANTINED"
        return False
    detached = None
    matched = False
    with _CONTROLLED_ENTRY_LOCK:
        if _CONTROLLED_ENTRY is entry:
            detached = _CONTROLLED_ENTRY
            entry.state = state
            _CONTROLLED_ENTRY = None
            matched = True
    if not matched:
        raise entry.custody_error
    detached = None  # Never destroy final custody/callback references under lock.
    return True


class _OwnedPipe:
    """Finite Popen forwarding surface; close authority stays with raw owner."""

    def __init__(self, owner, index, stream):
        self.owner, self.index, self.stream = owner, index, stream

    def close(self):
        record = self.owner.records[("stdin", "stdout", "stderr")[self.index]]
        if record.action_ack:
            return record.raw_value
        if record.started:
            # Canonical foreign M remains retained once, never re-emitted/retried.
            raise ResourcePolicyViolation("owned pipe close pending") from None
        return self.owner.entry.run(record)

    def __enter__(self):
        return self

    def __exit__(self, *ignored):
        self.close()

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.stream)

    def read(self, *args):
        return self.stream.read(*args)

    def read1(self, *args):
        return self.stream.read1(*args)

    def readinto(self, *args):
        return self.stream.readinto(*args)

    def readline(self, *args):
        return self.stream.readline(*args)

    def readlines(self, *args):
        return self.stream.readlines(*args)

    def write(self, *args):
        return self.stream.write(*args)

    def writelines(self, *args):
        return self.stream.writelines(*args)

    def flush(self):
        return self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    @property
    def closed(self):
        # Popen's own operational branch only; NEVER retirement evidence.
        return self.stream.closed

    @property
    def encoding(self):
        return self.stream.encoding

    @property
    def errors(self):
        return self.stream.errors


class _LaunchEpisode:
    """One admitted process acquisition, with non-replayed required cleanup."""

    def __init__(self, scope, factory, initializer, args, kwargs, result_limit, stderr_limit,
                 isolated_group, exact_exit_deadline=None):
        self.scope = scope
        self.entry = scope._scopefull
        self.previous = self.entry.launches
        self.process = self.birth = None
        self.result_limit = result_limit
        self.stderr_limit = stderr_limit
        self.isolated_group = isolated_group
        self.exact_exit_deadline = exact_exit_deadline
        self.group_pid = self.exact_pid = None
        self.result_started = False
        self.initialized = False
        self.pipes = [None, None, None]
        self.adapters = [None, None, None]
        self.pipe_states = ["UNKNOWN", "UNKNOWN", "UNKNOWN"]
        self.records = {name: _ScopeRecord("process_" + name) for name in
                        ("create", "pipes", "adapters", "adopt", "discovery_before", "discovery_after", "term", "kill",
                         "wait", "drain", "stdin", "stdout", "stderr")}
        self.factory, self.args, self.kwargs = factory, args, kwargs
        self.initializer = initializer
        self.records["create"].bind(self._create)
        self.records["pipes"].bind(self._root_pipes)
        self.records["adapters"].bind(self._install_adapters)
        self.records["adopt"].bind(self._adopt)
        self.records["discovery_before"].bind(self._discover, self.records["discovery_before"])
        self.records["discovery_after"].bind(self._discover, self.records["discovery_after"])
        self.records["term"].bind(self._signal, signal.SIGTERM)
        self.records["kill"].bind(self._signal, signal.SIGKILL)
        self.records["wait"].bind(self._wait)
        self.records["drain"].bind(self._drain)
        for index, name in enumerate(("stdin", "stdout", "stderr")):
            self.records[name].bind(self._close_pipe, index)
        if isolated_group:
            for name, action in (("group_kill", self._kill_group), ("group_absent", self._group_absent)):
                self.records[name] = _ScopeRecord("process_" + name)
                self.records[name].bind(action)
            self.entry.isolated_launch_attempted = True
        elif exact_exit_deadline is not None:
            self.entry.exact_launch_attempted = True
        self.entry.launches = self  # BEFORE factory/OS work.

    def _create(self):
        shell = object.__new__(self.factory)
        self.process = shell  # SAME raw owner, BEFORE the single initializer call.
        self.initializer(shell, *self.args, **self.kwargs)
        if self.isolated_group:
            self.group_pid = shell.pid
        elif self.exact_exit_deadline is not None:
            self.exact_pid = shell.pid
        self.initialized = True
        return shell

    def _root_pipes(self):
        if self.process is None:
            raise ResourcePolicyViolation("process shell unavailable")
        native = object.__getattribute__(self.process, "__dict__")
        for index, name in enumerate(("stdin", "stdout", "stderr")):
            self.pipes[index] = dict.get(native, name)
            if self.pipes[index] is not None:
                self.pipe_states[index] = "OPEN"
            elif self.initialized:
                self.pipe_states[index] = "ABSENT"

    def _install_adapters(self):
        if not self.initialized or not self.records["pipes"].action_ack:
            raise ResourcePolicyViolation("pipe adapters require trusted initialization and rooted pipes")
        for index, name in enumerate(("stdin", "stdout", "stderr")):
            stream = self.pipes[index]
            if stream is not None:
                self.adapters[index] = _OwnedPipe(self, index, stream)
                setattr(self.process, name, self.adapters[index])
        self.records["adapters"].action_ack = True  # ALL pipes adapted/absent, before capture.

    def _signal(self, sig):
        self.scope.remaining(self.scope.operation_deadline(30.0))
        if self.birth is None:
            raise ResourcePolicyViolation("launched child birth unavailable")
        try:
            process = self.scope._fresh(self.birth)
            self.scope.remaining(self.scope.operation_deadline(30.0))
            process.send_signal(sig)
        except psutil.NoSuchProcess:
            pass

    def _adopt(self):
        scope, process = self.scope, self.process
        scope.roots[id(process)] = (process, None)
        self.birth = scope._identity(process.pid)
        scope.roots[id(process)] = (process, self.birth)
        if self.exact_exit_deadline is None:
            scope._remember(self.birth)
        else:
            scope._remember(self.birth, direct_owner=self)
        return process

    def _discover(self, record):
        try:
            with self.scope._owned(self.scope.operation_deadline(30.0)):
                self.scope._process_sample(self.scope.clock(), enforce=False, failure_record=record)
        except BaseException:
            self.scope.discovery_unknown = True
            raise

    def _wait(self, deadline=None):
        if self.process is None:
            raise ResourcePolicyViolation("process acquisition uncertain")
        if self.isolated_group:
            return self._wait_group(deadline)
        if self.exact_exit_deadline is not None:
            return self._wait_child(self._exact_child_pid(), deadline)
        return _TRUSTED_POPEN_WAIT(self.process,
            timeout=self.scope.remaining(self.scope.operation_deadline(30.0)))

    def _group_leader(self):
        # Only a returned trusted Popen with start_new_session=True establishes
        # that the direct child started as session and group leader. Darwin
        # getpgid/getsid can fail for a zombie, even while it is still waitable.
        if not self.initialized or type(self.group_pid) is not int or self.group_pid <= 1:
            raise ResourcePolicyViolation("isolated group leader acquisition uncertain")
        return self.group_pid

    def _exact_child_pid(self):
        self.scope._require_exact_child_exit()
        if not self.initialized or self.birth is None or self.process.pid != self.birth[0]:
            raise ResourcePolicyViolation("exact child birth identity unavailable")
        self.scope._fresh(self.birth)
        return self.birth[0]

    @contextmanager
    def _child_wait_lock(self, deadline):
        # The caller never polls or waits this handle directly. Serialize with
        # Popen's own wait/poll as well; no other child reaper is allowed.
        lock = self.process._waitpid_lock
        if not lock.acquire(timeout=self.scope.remaining(deadline)):
            raise ResourcePolicyViolation("owned child wait lock uncertain")
        try:
            if self.process.returncode is not None:
                raise ResourcePolicyViolation("owned child already reaped")
            yield
        finally:
            lock.release()

    def _child_status(self, pid):
        status = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if status is not None and status.si_pid != pid:
            raise ResourcePolicyViolation("owned child wait identity uncertain")
        return status

    def _kill_group(self):
        # Once wait is attempted its side effects may be unknown. Never signal
        # a group then, even if the stored Popen returncode is still None.
        if self.records["wait"].started:
            return
        pid = self._group_leader()
        deadline = self.scope.operation_deadline(_POLICY_CLEANUP_SECONDS)
        with self._child_wait_lock(deadline):
            while True:
                self.scope.remaining(deadline)
                self._child_status(pid)  # ECHILD refuses; WNOWAIT keeps the PID anchored.
                self.scope.remaining(deadline)
                try:
                    os.killpg(pid, signal.SIGKILL)
                    return
                except ProcessLookupError:
                    return  # The actual wait and subsequent ESRCH are still required.
                except PermissionError:
                    raise  # Never infer absence from EPERM.
                except OSError:
                    # Retrying a signal is safe only while the leader is anchored.
                    time.sleep(min(self.scope.policy.interval_seconds, self.scope.remaining(deadline)))

    def _wait_group(self, deadline=None):
        return self._wait_child(self._group_leader(), deadline)

    def _wait_child(self, pid, deadline):
        bound = self.scope.operation_deadline(_POLICY_CLEANUP_SECONDS)
        if deadline is not None:
            bound = min(bound, deadline)
        with self._child_wait_lock(bound):
            while True:
                status = self._reap_child(pid, bound)
                if status is not None:
                    return status
                time.sleep(min(self.scope.policy.interval_seconds, self.scope.remaining(bound)))

    def _reap_child(self, pid, deadline=None, *, expected=None):
        if deadline is None:
            deadline = self.scope.operation_deadline(_POLICY_CLEANUP_SECONDS)
        self.scope.remaining(deadline)
        waited, status = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            self.process.returncode = os.waitstatus_to_exitcode(status)
            if expected is not None and self.process.returncode != expected:
                raise ResourcePolicyViolation("owned child exit changed at reap")
            return self.process.returncode
        if waited != 0 or expected is not None:
            raise ResourcePolicyViolation("owned child reap status unavailable")
        return None

    def _group_absent(self, deadline=None):
        if not self.records["wait"].action_ack:
            raise ResourcePolicyViolation("isolated group leader reap unacknowledged")
        pid = self._group_leader()
        bound = self.scope.operation_deadline(_POLICY_CLEANUP_SECONDS)
        if deadline is not None:
            bound = min(bound, deadline)
        while True:
            self.scope.remaining(bound)
            try:
                os.killpg(pid, 0)  # Observation only, never signal a reused ID.
            except ProcessLookupError:
                self.scope.remaining(bound)
                return
            except PermissionError:
                # Darwin can return EPERM while a just-exited member is still
                # visible. Only a subsequent ESRCH resolves that uncertainty.
                pass
            time.sleep(min(self.scope.policy.interval_seconds, self.scope.remaining(bound)))

    def _drain(self):
        if self.exact_exit_deadline is not None:
            return  # Caller owns stdio; communicate could independently reap.
        if self.result_limit is not None:
            # No pending input. Close owned result pipes without reading,
            # including after partial capture or launch.
            return
        if not self.records["adapters"].action_ack:
            # Partial ctor/adapter installation never authorizes Popen-internal
            # closes. Cleanup still attempts trusted wait and each raw close.
            raise ResourcePolicyViolation("process pipe adapters incomplete")
        return self.process.communicate(timeout=self.scope.remaining(self.scope.operation_deadline(30.0)))

    def _close_pipe(self, index):
        if self.pipe_states[index] == "ABSENT":
            return
        stream = self.pipes[index]
        if stream is None:
            raise ResourcePolicyViolation("process pipe ownership uncertain")
        self.pipe_states[index] = "UNKNOWN"
        self.scope.remaining(self.scope.operation_deadline(30.0))
        result = stream.close()
        record = self.records[("stdin", "stdout", "stderr")[index]]
        record.raw_value, record.action_ack = result, True
        self.pipe_states[index] = "CLOSED"
        return result

    def cleanup(self):
        if not self.records["create"].started:
            return
        self.entry.attempt(self.records["pipes"])
        if self.isolated_group:
            for name in ("group_kill", "wait", "group_absent"):
                self.entry.attempt(self.records[name])
            return  # Inherited/DEVNULL stdio; no direct member signals or Popen drain.
        for name in ("discovery_before", "term", "kill", "discovery_after", "wait",
                     "drain", "stdin", "stdout", "stderr"):
            self.entry.attempt(self.records[name])

    def physical_complete(self):
        if not self.records["create"].started:
            return True
        return (self.initialized and self.process is not None and self.birth is not None
                and self.records["wait"].action_ack
                and (not self.isolated_group or self.records["group_absent"].action_ack)
                and all(state in ("ABSENT", "CLOSED") for state in self.pipe_states))


class _MemberEpisode:
    def __init__(self, scope, identity, *, direct_owner=None):
        self.scope, self.identity = scope, identity
        self.entry = scope._scopefull
        self.launch_owner = scope.active_group if direct_owner is None else direct_owner
        self.previous = self.entry.members
        self.process = None
        self.absent = False
        self.records = {name: _ScopeRecord("member_" + name) for name in
                        ("acquire", "term", "kill", "wait")}
        self.records["acquire"].bind(self._acquire)
        self.records["term"].bind(self._signal, signal.SIGTERM)
        self.records["kill"].bind(self._signal, signal.SIGKILL)
        self.records["wait"].bind(self._wait)
        self.entry.members = self

    def _acquire(self):
        try:
            self.process = self.scope._fresh(self.identity)
        except psutil.NoSuchProcess as exc:
            self.records["acquire"].raw_error = exc
            self.absent = True  # Definite absence, not an uncertain acquisition.
        return self.process

    def _signal(self, sig):
        self.scope.remaining(self.scope.operation_deadline(30.0))
        try:
            process = self.scope._fresh(self.identity)
            self.scope.remaining(self.scope.operation_deadline(30.0))
            process.send_signal(sig)
        except psutil.NoSuchProcess:
            pass

    def _wait(self):
        self.scope.remaining(self.scope.operation_deadline(30.0))
        try:
            process = self.scope._fresh(self.identity)
        except psutil.NoSuchProcess:
            return  # Definite absence after native birth check.
        return process.wait(timeout=self.scope.remaining(self.scope.operation_deadline(30.0)))

    def cleanup(self):
        if self.launch_owner is not None:
            return  # The launch owner alone can signal or reap this member.
        for name in ("term", "kill", "wait"):
            self.entry.attempt(self.records[name])

    def physical_complete(self):
        if self.launch_owner is not None:
            return self.launch_owner.physical_complete()
        return self.absent or self.records["wait"].action_ack


def _policy_host_observation(row):
    from .host_swap import validate_observation

    validate_observation(row)
    if set(row) != _POLICY_HOST_FIELDS:
        raise RuntimeError("resource observation diagnostic fields differ")
    diagnostic = row["pageout_bytes_diagnostic"]
    if type(diagnostic) is not int or not 0 <= diagnostic < 1 << 80:
        raise RuntimeError("invalid diagnostic pageout product")
    return dict(row)


def _policy_failure(error, record, entry):
    # Reservation exists before str(S). M, carrier and capture failure remain
    # separate; fallback never replaces S or an existing successful carrier.
    entry.root(error, record.phase)
    fallback = (_FLOOR_DIAGNOSTIC_FALLBACK if record.action is _format_available_floor
                else "exception message unavailable")
    try:
        if record.started:
            message = (record.raw_value if record.action_ack
                and record.raw_error is None and record.fulloutcome is not None
                and record.capture_error is None and record.bookkeeping_error is None
                else fallback)
        else:
            record.format_input = error
            message = entry.run(record)
    except BaseException:
        message = fallback
    return {"error_class": type(error).__name__[:80] or "Error", "message": message}


def supervise_benchmark(measure, policy, *, quote, stage_report=None, deadline=None,
                        failure_schema="pllm.benchmark_failure_custody.v1"):
    """Publish a measurement only after owned processes and monitor retire."""
    resources = ExecutionResourceScope(policy)
    entry = resources._scopefull
    try:
        if deadline is not None:
            resources.command_deadline = deadline
        resources.start()
        report = measure(resources)
        resources.begin_terminal()
        entry.run(entry.records["retire"])
        report["resource_quote"] = quote
        report["resource_policy"] = resources.freeze_diagnostics()
        staged = resources._action(
            entry.records["result"], lambda: report if stage_report is None else stage_report(report),
        )
        resources.publication_eligible()
        resources.finish()
        resources._success_handoff()
    except BaseException as exc:
        cleanup_returned = False
        try:
            entry.fail(exc)
            cleanup_returned = True
        except BaseException:
            pass  # Preserve the original error even if cleanup is interrupted.
        if entry.isolated_launch_attempted or getattr(entry, "exact_launch_attempted", False):
            prefix = failure_schema + " "
            try:
                state, evidence = entry._failure_custody(cleanup_returned=cleanup_returned)
                line = prefix + json.dumps({"state": state, "cleanup_returned": cleanup_returned,
                                            "evidence": evidence}, separators=(",", ":"), allow_nan=False) + "\n"
                if len(line) > 4096:
                    raise ValueError("custody diagnostic exceeds its bound")
            except BaseException:
                line = prefix + '{"state":"UNKNOWN","cleanup_returned":' + (
                    "true" if cleanup_returned else "false") + ',"evidence":null}\n'
            try:
                sys.stderr.write(line)
            except BaseException:
                pass  # Never retry a failed or partial write.
        raise
    if deadline is not None:
        resources.remaining(deadline)
    return staged


class ResourcePolicyViolation(RuntimeError):
    """Sticky suite-wide refusal, including missing/uncertain observations."""


class ExecutionResourceScope:
    """Private suite owner; controller is accounted, never a cancellation root.

    Register only controller-created children. Discover below verified owned
    roots/members, retaining orphans; never enumerate controller children. Fresh
    sessions isolate launches, but signals target freshly verified members only:
    no cached/recycled PID or PGID is used as a group cancellation authority.
    Sequential periodic RSS can miss short children and inter-sample peaks.
    """

    def __new__(cls, *args, **kwargs):
        entry = _ControlledEntry()
        _claim_controlled_entry(entry)  # Busy refusal precedes scope construction.
        try:
            scope = object.__new__(cls)
            entry.scope = scope  # Root shell BEFORE any scope initialization.
            scope._scopefull = entry
            return scope
        except BaseException as exc:
            entry.root(exc, "scope_shell")
            entry.fail(exc)
            raise

    def __init__(self, policy, *, snapshot=None, clock=None, process_factory=None, high_churn=False):
        entry = self._scopefull
        record = entry.records["init"]
        try:
            entry.init_policy, entry.init_snapshot = policy, snapshot
            entry.init_clock, entry.init_process_factory = clock, process_factory
            entry.init_high_churn = high_churn
            entry.run(record)
            entry.initialized = True
        except BaseException as exc:
            entry.root(exc, "scope_init")
            entry.fail(exc)
            raise

    def _initialize(self, policy, *, snapshot=None, clock=None, process_factory=None, high_churn=False):
        from .benchmark_memory import ResourcePolicyReadings
        from .host_swap import host_snapshot
        from .planned_client import _WorkerOutcome
        from .client_process_usage import client_popen_factory

        self.client_constructor = client_popen_factory(_TRUSTED_POPEN)
        if self.client_constructor is not _TRUSTED_POPEN and self.client_constructor is not _TRUSTED_CLIENT_POPEN:
            raise RuntimeError("unsupported controlled client constructor")
        self.policy = policy
        if type(high_churn) is not bool:
            raise TypeError("high_churn must be boolean")
        self.max_identities = _POLICY_HIGH_CHURN_MAX_IDENTITIES if high_churn else _POLICY_MAX_IDENTITIES
        self.snapshot = snapshot or host_snapshot
        self.clock = clock or time.monotonic
        self.process_factory = process_factory or psutil.Process
        self.readings = ResourcePolicyReadings(policy)
        self.state_lock = threading.Lock()
        self.lock = threading.RLock()  # observation/ownership only, never held by state readers
        self.stop_event = threading.Event()
        self.wake_event = threading.Event()
        self.ack_event = threading.Event()
        self.thread = None
        self.members = {}
        self.roots = {}
        self.active_group = None
        self.first_failure = None
        self.primary_error = None
        self.terminal_error = None
        self.terminal_primary = None
        self.terminal_phase = None
        self.custody_incomplete = False
        self.correction_refusal = self._scopefull.correction_refusal
        self.terminal_failure = self._scopefull.terminal_failure
        self.terminal_failure.resource_scope = self
        self.failure_outcomes = []
        self._failure_outcome_type = _WorkerOutcome
        self.cleanup_errors = []
        self.latest = None
        self.last_observed = None
        self.peak_rss = 0
        self.command_deadline = None
        self.cleanup_deadline = None
        self.terminal_deadline = None
        self.local_deadline = None
        self.local_error = None
        self.local_first_failure = None
        self.state_lock_failed = False
        self.ownership_lock_failed = False
        self.state = "ACTIVE"
        self.stop_intent = False
        self.monitor_started = False
        self.monitor_start_attempted = False
        self.monitor_joined = False
        self.discovery_unknown = False
        self.discovery_in_progress = False
        self.directory = None
        self.monitor_exited = False
        self.sample_sequence = 0
        self.final_request = 0
        self.final_ack = 0
        self.publication = None
        self.unresolved_publications = []
        self.finished = False
        self.controller = None
        self._scopefull.records["monitor_exit"].bind(self._publish_monitor_exit)
        self._summary = {"policy": policy.to_spec(), "first_failure": None,
            "cleanup_errors": [], "last_observation": None,
            "sampled_peak_aggregate_rss_bytes": 0, "minimum_available_bytes": None,
            "maximum_swap_used_growth_bytes": 0, "maximum_swapout_growth_bytes": 0,
            "scope": _POLICY_SCOPE, "limitations": _POLICY_LIMITATIONS,
            "snapshot_window": _POLICY_WINDOW}

    def _claim_entry(self):
        """One controlled lifecycle per process; exact repeated claim is harmless.

        Separate concurrent/reentrant scopes refuse before owned work. Failed
        physical association/history leaves this slot quarantined indefinitely.
        None-policy callers and diagnostic projections do not enter this slot.
        """
        _claim_controlled_entry(self._scopefull)

    def _new_record(self, phase, *, raw_error=None):
        # Optional repeated work must obtain and LINK its record before action.
        try:
            record = _ScopeRecord(phase)
            root = self._scopefull
            with root.record_lock:
                if root.tail is None:
                    root.head = record
                else:
                    root.tail.next = record
                root.tail = record
            return record
        except BaseException as exc:
            self.custody_incomplete = True
            self._scopefull.incomplete = True
            # Optional admission is vetoed. REQUIRED cleanup never comes here:
            # it uses the record already reserved by its admitted owner episode.
            raise

    def _root_primary(self, error, phase):
        self._scopefull.root(error, phase)
        if self.terminal_primary is None:
            self.terminal_primary = error
            self.terminal_phase = phase

    def _capture_record(self, record):
        # Original return/error already physically rooted. Full carrier is stored
        # before any list adoption or parent settlement can allocate/fail.
        self._scopefull.capture(record)
        if record.capture_error is not None:
            self.custody_incomplete = True

    def _fail_safely(self, error, record=None):
        """Root original before independently attempting failure bookkeeping."""
        self._root_primary(error, "failure")
        if record is not None and record.bookkeeping_error is not None:
            return
        try:
            self._fail(error, record=record)
        except BaseException as exc:
            if record is None:
                raise
            record.bookkeeping_error = exc
            record.raw_only = self.custody_incomplete = self._scopefull.incomplete = True

    def _action(self, record, action):
        """Execute once: acknowledgement precedes all fallible capture work."""
        if not record.started:
            record.bind(action)
        return self._scopefull.run(record)

    def _failure_handoff(self, original, presentation):
        # Physical retirement is mandatory even when original association works.
        entry = self._scopefull
        delivery = entry.primaryraw if presentation is self.terminal_failure else original
        entry.fail(delivery, delivering_original=(
            presentation is original or presentation is self.terminal_failure), outward=original)

    def _history_records(self):
        yield from self._scopefull.records_iter()

    def _detach_entry(self, state):
        root = self._scopefull
        if not _physical_custody_complete(root):
            root.state = "QUARANTINED"
            raise self.terminal_failure
        if not _release_controlled_entry(root, state):
            raise self.terminal_failure

    def operation_deadline(self, seconds=_POLICY_OBSERVATION_SECONDS):
        return min([self.clock() + seconds] + [v for v in
            (self.command_deadline, self.cleanup_deadline, self.terminal_deadline, self.local_deadline) if v is not None])

    def remaining(self, deadline):
        end = min([deadline] + [v for v in
            (self.command_deadline, self.cleanup_deadline, self.terminal_deadline, self.local_deadline) if v is not None])
        left = end - self.clock()
        if left <= 0:
            raise ResourcePolicyViolation("resource operation/shared terminal deadline expired")
        return left

    def _timeout(self, what):
        # Retain a LOCAL error without trying the failed lock again. Even if the
        # short state lock itself is wedged, this vetoes decision/publication.
        if self.local_error is None:
            self.local_error = ResourcePolicyViolation(what + " uncertain")
            self.local_deadline = self.clock() + _POLICY_CLEANUP_SECONDS
        return self.local_error

    @contextmanager
    def _state(self, deadline=None, *, nonblocking=False):
        if self.state_lock_failed:
            raise self.local_error
        end = self.operation_deadline() if deadline is None else deadline
        left = self.remaining(end)
        timeout = 0 if nonblocking else left
        if not self.state_lock.acquire(timeout=timeout):
            self.state_lock_failed = True
            raise self._timeout("resource state lock")
        try:
            # Only bounded Python-owned state copies/flags inside this lock.
            # No OS reads, callbacks, events, joins or ownership-lock acquisition.
            yield
        finally:
            self.state_lock.release()

    @contextmanager
    def _owned(self, deadline):
        if self.ownership_lock_failed:
            raise self.local_error
        if not self.lock.acquire(timeout=self.remaining(deadline)):
            self.ownership_lock_failed = True
            raise self._timeout("resource observation/ownership lock")
        try:
            yield
        finally:
            self.lock.release()

    def begin_terminal(self, error=None, *, _format=None):
        if error is not None:
            self._root_primary(error, "terminal")
        candidate = self.operation_deadline(_POLICY_CLEANUP_SECONDS)
        # Preserve the first absolute terminal budget even when diagnostic
        # construction or lock publication fails. Never restart it for abort.
        if self.terminal_deadline is None:
            self.terminal_deadline = candidate
        candidate = min(candidate, self.terminal_deadline)
        failure = None if error is None else _policy_failure(error,
            self._scopefull.records["failure"].format_record if _format is None else _format,
            self._scopefull)
        with self._state(min(candidate, self.operation_deadline())):
            if self.state == "DECIDED":
                return  # failures after the finite decision boundary are outside scope
            if self.terminal_deadline is None:
                self.terminal_deadline = candidate
            self.state = "TERMINATING"
            if failure is not None and self.first_failure is None:
                self.first_failure = failure
                self._summary["first_failure"] = dict(failure)

    def _fail(self, error, *, record=None):
        # Keep the full semantic carrier before any fallible diagnostic work.
        self._root_primary(error, "failure")
        if self.primary_error is None:
            self.primary_error = error
        if record is None:
            record = self._new_record("failure", raw_error=error)
        if record.bookkeeping_error is not None:
            return  # Never replay diagnostic work just to recover its ledger.
        try:
            if not record.action_ack and record.raw_error is None:
                record.started = True
                record.raw_error = error
            self._capture_record(record)
            self.begin_terminal(error, _format=record.format_record)
        except BaseException as exc:
            record.bookkeeping_error = exc
            record.raw_only = self.custody_incomplete = self._scopefull.incomplete = True

    def _health(self, deadline=None):
        record = self._new_record("monitor_health")
        record.bind(self._monitor_health)
        if deadline is not None:
            record.kwargs["deadline"] = deadline
        try:
            self._scopefull.run(record)
        except BaseException as exc:
            self._fail_safely(exc, record)
            raise

    def _monitor_health(self, deadline=None):
        if self.local_error is not None:
            raise self.local_error
        with self._state(deadline):
            started, exited, expected = self.monitor_started, self.monitor_exited, self.stop_intent
        if started and not expected and (exited or self.thread is None or not self.thread.is_alive()):
            raise ResourcePolicyViolation("resource monitor exited unexpectedly")

    def check(self, *, deadline=None):
        if deadline is not None:
            deadline = min(deadline, self.operation_deadline())
        if self.custody_incomplete or self._scopefull.incomplete:
            raise self.terminal_failure
        if self.local_error is not None:
            raise self.local_error
        owner = self._scopefull.launches
        while owner is not None:
            for name in ("stdin", "stdout", "stderr"):
                record = owner.records[name]
                if record.started and (not record.action_ack or record.raw_error is not None
                        or record.capture_error is not None):
                    raise ResourcePolicyViolation("owned pipe close unresolved") from None
            owner = owner.previous
        self._health(deadline)
        with self._state(deadline):
            failed = self.first_failure is not None or bool(self.cleanup_errors)
            failure = None if self.first_failure is None else dict(self.first_failure)
            errors = list(self.cleanup_errors)
        if failed:
            raise ResourcePolicyViolation(str({"first_failure": failure, "cleanup_errors": errors})[:4096])

    def _identity(self, pid):
        born = self.process_factory(pid).create_time()
        if type(pid) is not int or pid <= 0 or type(born) not in {int, float} or not math.isfinite(born) or born <= 0:
            raise ResourcePolicyViolation("invalid process birth identity")
        return pid, born

    def _fresh(self, identity):
        pid, born = identity
        process = self.process_factory(pid)
        if process.create_time() != born or self._identity(pid) != identity:
            raise ResourcePolicyViolation("owned process PID reused")
        return process

    def _budget(self, started, deadline=None):
        now = self.clock()
        if now - started > _POLICY_OBSERVATION_SECONDS:
            raise ResourcePolicyViolation("resource observation/traversal stale")
        limit = started + _POLICY_OBSERVATION_SECONDS
        self.remaining(limit if deadline is None else min(limit, deadline))

    def _remember(self, identity, *, direct_owner=None):
        if identity == self.controller or any(pid == identity[0] and born != identity[1]
                for pid, born in self.members):
            raise ResourcePolicyViolation("owned process identity uncertain/reused")
        if identity not in self.members:
            if len(self.members) + 1 >= self.max_identities:
                raise ResourcePolicyViolation("owned process registry overflow")
            owner = _MemberEpisode(self, identity, direct_owner=direct_owner)
            self._scopefull.run(owner.records["acquire"])
            if owner.process is not None:
                self.members[identity] = owner.process

    def _process_sample(self, started, *, enforce=True, failure_record=None, deadline=None):
        # Breadth-first single-generation calls let us bound traversal between
        # OS reads. A blocking OS query itself is not an OS-hard deadline.
        self.discovery_in_progress = True
        queue, visited = list(self.members), set()
        total = 0
        controller = self._fresh(self.controller)
        rss = controller.memory_info().rss
        if self._identity(self.controller[0]) != self.controller:
            raise ResourcePolicyViolation("controller identity changed")
        if type(rss) is not int or rss < 0:
            raise ResourcePolicyViolation("invalid controller RSS")
        total += rss
        while queue:
            self._budget(started, deadline)
            identity = queue.pop(0)
            if identity in visited:
                continue
            visited.add(identity)
            try:
                process = self._fresh(identity)
                children = process.children(recursive=False)
                self._fresh(identity)
                self._budget(started, deadline)
                if len(children) > _POLICY_MAX_IDENTITIES:
                    raise ResourcePolicyViolation("owned traversal overflow")
                for child in children:
                    self._budget(started, deadline)
                    try:
                        child_id = self._identity(child.pid)
                        # Re-read parent linkage around registration. Never
                        # adopt a recycled handle returned by children().
                        if child.create_time() != child_id[1] or self._fresh(child_id).ppid() != identity[0]:
                            raise ResourcePolicyViolation("descendant identity/linkage uncertain")
                        self._remember(child_id)
                    except psutil.NoSuchProcess:
                        continue
                    self._fresh(identity)
                    if child_id not in visited:
                        queue.append(child_id)
                rss = self._fresh(identity).memory_info().rss
                self._fresh(identity)
                if type(rss) is not int or rss < 0:
                    raise ResourcePolicyViolation("invalid owned RSS")
                total += rss
            except psutil.NoSuchProcess:
                # Only definite disappearance is absence. AccessDenied, stale
                # identity and other psutil errors fail the entire observation.
                continue
        self._budget(started)
        self.discovery_in_progress = False
        self.peak_rss = max(self.peak_rss, total)
        if total > self.policy.aggregate_rss_bytes:
            error = ResourcePolicyViolation("aggregate controller/owned RSS ceiling violated")
            if failure_record is not None:
                failure_record.enforcement_error = error
            self._fail(error, record=failure_record)
            if enforce:
                raise error
        return total

    def _publish_observation(self, *, valid, request, deadline=None):
        # Build copies outside the short state lock, while ownership is held.
        summary = {"last_observation": None if self.latest is None else dict(self.latest),
            "sampled_peak_aggregate_rss_bytes": self.peak_rss,
            "minimum_available_bytes": self.readings.minimum_available,
            "maximum_swap_used_growth_bytes": self.readings.maximum_used_growth,
            "maximum_swapout_growth_bytes": self.readings.maximum_swapout_growth}
        with self._state(deadline):
            # Public diagnostics are explicitly pre-final-observation extrema,
            # never relabeled as shutdown extrema. Final samples still enforce
            # limits and acknowledge freshness, but cannot rewrite this window.
            if self.final_request == 0:
                self._summary.update(summary)
            if valid:
                self.sample_sequence += 1
                self.final_ack = max(self.final_ack, request)
        if valid and request:
            self.ack_event.set()

    def observe(self, *, launch=False, _record=None, _publication=None, _check=None, _deadline=None):
        self._claim_entry()
        record = self._new_record("observation") if _record is None else _record
        publication = self._new_record("observation_publication") if _publication is None else _publication
        check = self._new_record("observation_check") if _check is None else _check
        publication.bind(self._publish_observation, valid=False, request=0)
        check.bind(self.check)
        if _deadline is not None:
            publication.kwargs["deadline"] = _deadline
            check.kwargs["deadline"] = _deadline
        record.started = True
        floor_refusal = floor_format_prepared = False
        try:
            deadline = self.operation_deadline()
            if _deadline is not None:
                deadline = min(deadline, _deadline)
            with self._owned(deadline):
                with self._state(deadline):
                    request = self.final_request
                publication.kwargs["request"] = request
                started = self.clock()
                if self.controller is None:
                    self.controller = self._identity(os.getpid())
                if self.last_observed is not None and started - self.last_observed > max(
                        _POLICY_OBSERVATION_SECONDS, 3 * self.policy.interval_seconds):
                    raise ResourcePolicyViolation("resource monitor observation stale")
                valid = False
                try:
                    record.raw_value = self.snapshot()
                    row = _policy_host_observation(record.raw_value)
                    self.latest = dict(row)
                    try:
                        self.readings.observe(row, launch=launch)
                    except BaseException as exc:
                        if (type(exc) is _BenchmarkMemoryError
                                and exc.args == ("resource policy available floor violated",)):
                            record.raw_error = exc
                            self._root_primary(exc, "observation")
                            floor_refusal = True
                            formatting = record.format_record
                            try:
                                if formatting.started:
                                    raise RuntimeError("observation formatting already attempted")
                                formatting.action = _format_available_floor
                                formatting.bind(_format_available_floor, row,
                                    "launch" if launch else "ongoing",
                                    self.policy.launch_available_bytes if launch
                                        else self.policy.ongoing_available_bytes,
                                    self.policy.availability_identity)
                                floor_format_prepared = True
                            except BaseException as fault:
                                # Preparation M is independent of S. Never replace
                                # any prior full success or retry diagnostic work.
                                if not formatting.started:
                                    formatting.started = True
                                    formatting.raw_error = fault
                                    self._scopefull.capture(formatting)
                                else:
                                    formatting.bookkeeping_error = fault
                                    self._scopefull.incomplete = True
                        raise
                    self._budget(started, _deadline)
                    self._process_sample(started, failure_record=record, deadline=_deadline)
                    self.last_observed = self.clock()
                    self.remaining(deadline)
                    valid = True
                except BaseException as exc:
                    # A final diagnostic publication must not replace the raw
                    # observation cancellation/error it is trying to describe.
                    if record.raw_error is None:
                        record.raw_error = exc
                    if self.discovery_in_progress:
                        self.discovery_unknown = True
                    self._fail_safely(exc, record)
                    self._scopefull.attempt(publication)
                    raise
                else:
                    publication.kwargs["valid"] = valid
                    self._scopefull.run(publication)
        except BaseException as exc:
            if record.raw_error is None:
                record.raw_error = exc
            self._fail_safely(exc, record)
            if isinstance(exc, (KeyboardInterrupt, SystemExit, CancelledError)):
                raise
            if floor_refusal:
                formatting = record.format_record
                message = _FLOOR_DIAGNOSTIC_FALLBACK
                if (floor_format_prepared and formatting.action_ack
                        and formatting.raw_error is None and formatting.fulloutcome is not None
                        and formatting.capture_error is None and formatting.bookkeeping_error is None
                        and record.capture_error is None):
                    message = formatting.raw_value
                raise ResourcePolicyViolation(message) from exc
            if self.local_error is not None:
                if exc is self.local_error:
                    raise
                raise ResourcePolicyViolation("resource observation uncertain") from exc
            if exc is record.enforcement_error:
                # Only the exception owned by actual RSS enforcement passes
                # through; a probe can raise the same type and text independently.
                raise
            raise ResourcePolicyViolation("resource observation failed") from exc
        record.action_ack = True
        self._capture_record(record)
        self._scopefull.run(check)

    def _run(self):
        # The OUTER guard includes Event.wait/clear and final exit publication,
        # not merely the telemetry callback. Unexpected BaseException is fatal.
        wait_record = None
        observation_record = check_record = None
        try:
            while True:
                wait_record = None
                observation_record = check_record = None
                wait_record = self._new_record("monitor_wait")
                observation_record = self._new_record("observation")
                publication_record = self._new_record("observation_publication")
                check_record = self._new_record("observation_check")
                wait_record.bind(self._wait_monitor)
                stop = self._scopefull.run(wait_record)
                if stop:
                    break
                try:
                    self.observe(_record=observation_record,
                        _publication=publication_record, _check=check_record)
                except ResourcePolicyViolation:
                    if self.local_error is not None:
                        break
                    # First failure stays sticky; monitor continues through
                    # cancellation/retirement until explicitly stopped.
        except BaseException as exc:
            if wait_record is None:
                raise  # Outer monitor record owns optional-admission failure.
            failure_record = wait_record
            if wait_record.action_ack and observation_record is not None:
                failure_record = (check_record if observation_record.action_ack
                                  and check_record is not None else observation_record)
            self._fail_safely(exc, failure_record)
        finally:
            self._scopefull.attempt(self._scopefull.records["monitor_exit"])

    def _wait_monitor(self):
        wait = min(self.policy.interval_seconds,
                   self.remaining(self.operation_deadline(self.policy.interval_seconds)))
        self.wake_event.wait(timeout=wait)
        self.wake_event.clear()
        with self._state():
            return self.stop_intent

    def _publish_monitor_exit(self):
        with self._state():
            expected = self.stop_intent
            self.monitor_exited = True
        if not expected:
            raise ResourcePolicyViolation("resource monitor exited unexpectedly")

    def start(self):
        self._claim_entry()
        result = self._action(self._scopefull.records["start"], self._start)
        self._action(self._scopefull.records["start_check"], self.check)
        return result

    def _monitor_driver(self):
        try:
            self._action(self._scopefull.records["monitor_run"], self._run)
        except BaseException as exc:
            self._fail_safely(exc, self._scopefull.records["monitor_run"])

    def _start(self):
        self.observe(launch=True)
        self.thread = threading.Thread(target=self._monitor_driver, name="pllm-suite-resources", daemon=True)
        with self._state():
            self.monitor_started = True
        try:
            self.monitor_start_attempted = True
            result = self.thread.start()
            record = self._scopefull.records["start"]
            record.raw_value, record.action_ack = result, True
            return result
        except BaseException as exc:
            self._fail_safely(exc, self._scopefull.records["start"])
            if isinstance(exc, (KeyboardInterrupt, SystemExit, CancelledError)):
                raise
            raise ResourcePolicyViolation("resource monitor startup failed") from exc

    @staticmethod
    def _require_exact_child_exit():
        if (not hasattr(os, "waitid") or not hasattr(os, "WNOWAIT")
                or signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL):
            raise ResourcePolicyViolation("exact child exit requires waitid, default SIGCHLD and a sole reaper")

    def child_work_deadline(self, command_deadline):
        self._require_exact_child_exit()
        return self.work_deadline(command_deadline)

    def work_deadline(self, command_deadline):
        """Reserve one existing cleanup budget inside the supervisor deadline."""
        cutoff = command_deadline - _POLICY_CLEANUP_SECONDS
        if self.command_deadline is not None:
            cutoff = min(cutoff, self.command_deadline - _POLICY_CLEANUP_SECONDS)
        self.remaining(cutoff)
        return cutoff

    def launch(self, factory, *args, result_limit=None, stderr_limit=None,
               isolated_group=False, exact_exit_deadline=None, **kwargs):
        """Launch an owned process; stderr_limit opts into a second bounded pipe.

        isolated_group is for trusted non-detaching POSIX tools with no pipes.
        A caller-owned regular file descriptor may capture stdout until reap.
        The scope must be the only child reaper; use communicate/retire, never
        operate directly on the returned handle. Groups run alone in the scope.
        exact_exit_deadline is for direct children with caller-owned/no pipes;
        use acknowledge_child_exit/retire, without another child reaper.
        """
        self._claim_entry()
        if exact_exit_deadline is not None:
            self.check(deadline=exact_exit_deadline)
            if (factory is not _TRUSTED_POPEN or len(args) != 1 or kwargs.get("shell")
                    or kwargs.get("preexec_fn") is not None or kwargs.get("process_group", -1) != -1
                    or isolated_group or result_limit is not None
                    or any(kwargs.get(name) == subprocess.PIPE for name in ("stdin", "stdout", "stderr"))):
                raise ValueError("exact child exit requires direct Popen with caller-owned or absent pipes")
            self._require_exact_child_exit()
            self.remaining(exact_exit_deadline)
        else:
            self.check()
        if stderr_limit is not None and (result_limit is None or type(stderr_limit) is not int
                                        or not 1 <= stderr_limit <= _MAX_OWNED_RESULT_BYTES):
            raise ValueError("bounded stderr requires a bounded stdout result and valid byte limit")
        if result_limit is not None:
            if (type(result_limit) is not int or not 1 <= result_limit <= _MAX_OWNED_RESULT_BYTES
                    or factory is not _TRUSTED_POPEN
                    or kwargs.keys() & {"stdin", "stdout", "stderr", "bufsize", "text",
                                        "encoding", "errors", "universal_newlines"}
                    or kwargs.get("shell")):
                raise ValueError("bounded result requires direct binary child with scope-owned stdio")
            kwargs.update(stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL if stderr_limit is None else subprocess.PIPE,
                          bufsize=0)
        state_deadline = None
        if exact_exit_deadline is not None:
            state_deadline = min(exact_exit_deadline, self.operation_deadline())
        with self._state(state_deadline):
            active = self.state == "ACTIVE"
        if not active:
            raise ResourcePolicyViolation("launch after terminal entry")
        if exact_exit_deadline is None:
            self.observe(launch=True)
        else:
            self.observe(launch=True, _deadline=exact_exit_deadline)
        deadline = self.operation_deadline()
        if exact_exit_deadline is not None:
            deadline = min(deadline, exact_exit_deadline)
            self.remaining(deadline)
        kwargs["start_new_session"] = True
        if factory is _TRUSTED_POPEN and factory.__init__ is _TRUSTED_POPEN_INIT:
            initializer = _TRUSTED_POPEN_INIT
        elif (factory is _TRUSTED_CLIENT_POPEN and factory is self.client_constructor
                and factory.__init__ is _TRUSTED_CLIENT_POPEN_INIT):
            initializer = _TRUSTED_CLIENT_POPEN_INIT
        else:
            raise ResourcePolicyViolation("untrusted controlled process constructor")
        stdout = kwargs.get("stdout")
        if isolated_group and (factory is not _TRUSTED_POPEN or len(args) != 1 or kwargs.get("shell")
                or kwargs.get("preexec_fn") is not None or kwargs.get("process_group", -1) != -1
                or result_limit is not None or any(kwargs.get(name) not in (None, subprocess.DEVNULL)
                    for name in ("stdin", "stderr"))
                or (stdout not in (None, subprocess.DEVNULL) and not
                    (type(stdout) is int and stdout >= 0 and stat.S_ISREG(os.fstat(stdout).st_mode)))
                or not hasattr(os, "waitid") or signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL):
            raise ValueError("isolated group requires direct POSIX Popen with non-pipe stdio")
        owner = _LaunchEpisode(self, factory, initializer, args, kwargs, result_limit, stderr_limit,
                               isolated_group, exact_exit_deadline)
        try:
            with self._owned(deadline):
                if self.active_group is not None or (isolated_group and (self.roots or self.members)):
                    raise ResourcePolicyViolation("isolated group requires exclusive process ownership")
                if len(self.members) + 1 >= self.max_identities:
                    raise ResourcePolicyViolation("owned registry capacity before launch")
                if isolated_group:
                    self.active_group = owner
                if exact_exit_deadline is not None:
                    self._require_exact_child_exit()
                    self.remaining(deadline)
                process = self._scopefull.run(owner.records["create"])
                self._scopefull.run(owner.records["pipes"])
                self._scopefull.run(owner.records["adapters"])
                # Interpreter startup precedes birth capture/first RSS; this is
                # NOT a zero-allocation guarantee. Withhold stdin until return.
                self._scopefull.run(owner.records["adopt"])
                self.remaining(deadline)
            if exact_exit_deadline is not None:
                self.observe(_deadline=exact_exit_deadline)
                self.remaining(exact_exit_deadline)
            else:
                self.observe()
            return process
        except BaseException as exc:
            self._scopefull.root(exc, "process_launch")
            self._scopefull.attempt(owner.records["pipes"])
            record = owner.records["adopt"] if owner.records["adopt"].started else owner.records["create"]
            self._fail_safely(exc, record)
            if isinstance(exc, (KeyboardInterrupt, SystemExit, CancelledError)):
                raise
            raise ResourcePolicyViolation("owned process launch failed") from exc

    def _pipe_owner(self, process):
        owner = self._scopefull.launches
        while owner is not None and owner.process is not process:
            owner = owner.previous
        if (owner is None or not owner.initialized
                or not owner.records["adapters"].action_ack):
            raise ResourcePolicyViolation("pipe operation requires initialized owned process and pipe adapters")
        return owner

    def communicate(self, process, body=None, *, timeout):
        owner = self._pipe_owner(process)
        if owner.exact_exit_deadline is not None:
            raise ResourcePolicyViolation("exact child exit forbids Popen communicate")
        if owner.isolated_group:
            if body is not None:
                raise ValueError("isolated group does not accept piped input")
            return self._communicate_group(owner, timeout)
        if owner.result_limit is not None:
            raise ResourcePolicyViolation("bounded child requires collect_bounded_result")
        deadline = self.clock() + timeout
        first = True
        while True:
            self.check()
            remaining = min(deadline - self.clock(), self.remaining(self.operation_deadline(timeout)))
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            attempt = self._new_record("process_communicate")
            attempt.started = True
            try:
                result = process.communicate(body if first else None,
                    timeout=min(remaining, self.policy.interval_seconds))
            except subprocess.TimeoutExpired as exc:
                attempt.raw_error = exc
                self._capture_record(attempt)
                first = False
                self.observe()
                continue
            except BaseException as exc:
                attempt.raw_error = exc
                self._scopefull.root(exc, attempt.phase)
                self._capture_record(attempt)
                raise
            attempt.raw_value, attempt.action_ack = result, True
            # Native communicate return is not wait/close proof. Record only its
            # own ACK, then perform a distinct actual trusted wait call.
            drain = owner.records["drain"]
            drain.raw_value = result
            drain.started = drain.action_ack = True
            self._capture_record(attempt)
            self._scopefull.capture(drain)
            self._scopefull.run(owner.records["wait"])
            self.check()
            self.observe()
            return result

    def _communicate_group(self, owner, timeout):
        # Popen.communicate/poll may reap as a side effect; inspect exit without
        # reap so that failure still has an anchored abort path.
        deadline = self.operation_deadline(timeout)
        pid = owner._group_leader()
        while True:
            self.check()
            with owner._child_wait_lock(deadline):
                status = owner._child_status(pid)
            self.remaining(deadline)
            if status is not None:
                break
            time.sleep(min(self.policy.interval_seconds, self.remaining(deadline)))
            self.observe()
        if status.si_code != os.CLD_EXITED or status.si_status != 0:
            code = status.si_status if status.si_code == os.CLD_EXITED else -status.si_status
            raise subprocess.CalledProcessError(code, owner.process.args)
        wait = owner.records["wait"]
        wait.kwargs["deadline"] = deadline
        if self._scopefull.run(wait) != 0:
            raise ResourcePolicyViolation("isolated group leader exit changed at reap")
        absence = owner.records["group_absent"]
        absence.kwargs["deadline"] = deadline
        self._scopefull.run(absence)
        self.observe()
        self.remaining(deadline)
        return None, None

    def acknowledge_child_exit(self, process, *, deadline):
        """Probe one owned child in a checked work loop; record a matched reap."""
        owner = self._pipe_owner(process)
        wait = owner.records["wait"]
        if owner.exact_exit_deadline is None or wait.started or not owner.records["adopt"].action_ack:
            raise ResourcePolicyViolation("exact exit requires a fresh adopted child")
        deadline = min(deadline, owner.exact_exit_deadline)
        self.remaining(deadline)
        with owner._child_wait_lock(deadline):
            pid = owner._exact_child_pid()
            self.remaining(deadline)
            status = owner._child_status(pid)
            if status is None:
                self.remaining(deadline)
                return None
            code, value = status.si_code, status.si_status
            if type(value) is not int or value < 0:
                raise ResourcePolicyViolation("owned child exit status unavailable")
            if code == os.CLD_EXITED and value <= 255:
                expected = value
            elif code in (os.CLD_KILLED, os.CLD_DUMPED) and 0 < value < signal.NSIG:
                expected = -value
            else:
                raise ResourcePolicyViolation("owned child exit status unavailable")
            self._require_exact_child_exit()
            self.remaining(deadline)
            # Once claimed, this wait cannot be replayed. Use the cleanup
            # budget for the reap, even if the work cutoff passes on entry.
            wait.bind(owner._reap_child, pid, expected=expected)
            result = self._scopefull.run(wait)
        self.remaining(deadline)
        return result

    def collect_bounded_result(self, process, *, timeout, allowed_exit_codes=(0,)):
        """Collect once, retire owned processes, and return private staged bytes.

        By default return stdout bytes after exit 0, with stderr disabled.
        With stderr_limit at launch, return (waited status, stdout, stderr);
        allowed_exit_codes may then explicitly admit nonzero normal exits.
        Each pipe has one private overflow byte. The caller validates record
        framing and owns final finish/handoff before publishing anything.
        """
        owner = self._pipe_owner(process)
        if (owner.result_limit is None or owner.result_started
                or not owner.records["adopt"].action_ack):
            raise ResourcePolicyViolation("bounded result requires a fresh adopted child")
        if type(timeout) not in (float, int) or not 0 < timeout <= threading.TIMEOUT_MAX:
            raise ValueError("bounded result requires a finite positive timeout")
        if (type(allowed_exit_codes) is not tuple or not allowed_exit_codes
                or any(type(code) is not int or not 0 <= code <= 255 for code in allowed_exit_codes)
                or (owner.stderr_limit is None and allowed_exit_codes != (0,))):
            raise ValueError("invalid bounded result exit codes")
        owner.result_started = True
        deadline = self.operation_deadline(timeout)
        try:
            self.check()
            poll = select.poll()
            limits = (owner.result_limit,)
            if owner.stderr_limit is not None:
                limits += (owner.stderr_limit,)
            buffers = [bytearray(limit + 1) for limit in limits]
            counts = [0] * len(limits)
            pending = {}
            for index, pipe in enumerate(owner.pipes[1:1 + len(limits)]):
                fd = pipe.fileno()
                os.set_blocking(fd, False)
                poll.register(fd, select.POLLIN)
                pending[fd] = index
            next_check = self.clock() + self.policy.interval_seconds
            while pending:
                now = self.clock()
                if now >= next_check:
                    self.check()
                    next_check = now + self.policy.interval_seconds
                interval = min(self.remaining(deadline), next_check - now)
                for fd, _ in poll.poll(math.ceil(interval * 1000)):
                    self.remaining(deadline)
                    index = pending[fd]
                    with memoryview(buffers[index])[counts[index]:] as tail:
                        try:
                            size = os.readv(fd, [tail])
                        except BlockingIOError:
                            continue
                    if not size:
                        poll.unregister(fd)
                        del pending[fd]
                    counts[index] += size
                    if counts[index] > limits[index]:
                        raise ResourcePolicyViolation("owned child result exceeds byte limit")

            # EOF alone is insufficient. Poll until wait can acknowledge
            # without spending or replaying the terminal wait on a stall.
            while _TRUSTED_POPEN_POLL(process) is None:
                self.check()
                time.sleep(min(self.remaining(deadline), self.policy.interval_seconds))
            self.remaining(deadline)
            self.check()
            status = self._scopefull.run(owner.records["wait"])
            if type(status) is not int or status not in allowed_exit_codes:
                raise ResourcePolicyViolation("bounded result child failed")
            self.retire()
            self.observe()
            self.check()
            self.remaining(deadline)
            streams = tuple(bytes(memoryview(buffer)[:count]) for buffer, count in zip(buffers, counts))
            if owner.stderr_limit is None:
                return streams[0]
            return status, *streams
        except BaseException as exc:
            entry = self._scopefull
            self._fail_safely(exc, entry.records["failure"])
            entry.attempt(entry.records["retire"])
            raise

    def _cleanup_error(self, error):
        self._root_primary(error, "cleanup")
        try:
            record = self._new_record("cleanup", raw_error=error)
        except BaseException:
            return
        record.started = True
        record.raw_error = error
        self._capture_record(record)
        try:
            if record.fulloutcome is not None:
                self.failure_outcomes.append(record.fulloutcome)
            failure = _policy_failure(error, record.format_record, self._scopefull)
            text = f"{failure['error_class']}: {failure['message'][:256]}"[:338]
            self.begin_terminal()
            with self._state():
                if len(self.cleanup_errors) < 8:
                    self.cleanup_errors.append(text)
                    self._summary["cleanup_errors"] = list(self.cleanup_errors)
        except BaseException as exc:
            record.bookkeeping_error = exc
            self.custody_incomplete = True

    def retire(self, *, _check=True):
        return self._retire(_check=_check)

    def _retire(self, *, _check=True):
        """One 30s deadline for ALL members, waits, discovery and pipe drains.

        Monitor remains live. Handles stay retained if any ownership uncertainty
        remains; no persistent recovery owner/service is created.
        """
        # Episode begins BEFORE the first lock. A successful ordinary episode
        # resets only this deadline, never a terminal deadline established later.
        if self.cleanup_deadline is None:
            self.cleanup_deadline = self.clock() + _POLICY_CLEANUP_SECONDS
        deadline = self.operation_deadline(_POLICY_CLEANUP_SECONDS)
        entry = self._scopefull
        # Already-admitted owners each carry independent discovery/wait/pipe
        # cleanup records. Capture failure never skips the next available owner.
        owner = entry.launches
        while owner is not None:
            owner.cleanup()
            owner = owner.previous
        owner = entry.members
        while owner is not None:
            owner.cleanup()
            owner = owner.previous
        complete = True
        for head in (entry.launches, entry.members):
            owner = head
            while owner is not None:
                complete = complete and owner.physical_complete()
                owner = owner.previous
        if not complete or self.discovery_unknown:
            raise ResourcePolicyViolation("owned retirement uncertain")
        self.remaining(deadline)
        old_members, old_roots = self.members, self.roots
        with self._owned(deadline):
            self.members, self.roots = {}, {}
            self.active_group = None
        old_members = old_roots = None
        self.cleanup_deadline = None
        if _check:
            self.check()

    def _stop_monitor(self):
        entry = self._scopefull
        entry.run(entry.records["monitor_stop"])
        entry.run(entry.records["monitor_join"])

    def _stop_monitor_intent(self):
        self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))
        self.stop_intent = True
        stop = getattr(self, "stop_event", None)
        wake = getattr(self, "wake_event", None)
        if stop is not None:
            stop.set()
        if wake is not None:
            self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))
            wake.set()

    def _join_monitor(self):
        if getattr(self, "monitor_start_attempted", False):
            result = self.thread.join(timeout=self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS)))
            record = self._scopefull.records["monitor_join"]
            record.raw_value, record.action_ack = result, True
            if self.thread.is_alive():
                raise self._timeout("resource monitor shutdown")
            self.monitor_joined = True  # Physical join, independent of ledger.
            with self._state():
                exited = self.monitor_exited
            if not exited:
                raise self._timeout("resource monitor missing exit acknowledgement")

    def abort(self, error):
        """Bounded best effort; caller preserves its ORIGINAL cancellation."""
        self._root_primary(error, "abort")
        entry = self._scopefull
        for name in ("terminal_budget", "retire", "monitor_stop", "monitor_join"):
            entry.attempt(entry.records[name])
        # An abort attempt is not physical retirement or terminal success.

    def freeze_diagnostics(self):
        """Freeze genuine pre-final readings; later samples can only veto success."""
        self.observe()
        with self._owned(self.operation_deadline()):
            with self._state():
                self.final_request = max(1, self.final_request)
        return self.diagnostics()

    def publication_eligible(self, *, publication=None):
        """Fresh health authorizes publication, never terminal success."""
        self.begin_terminal()
        self._final_observation()
        if publication is not None and not publication.eligible:
            raise self._timeout("report staging eligibility")
        self.check()
        self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))

    def _final_observation(self):
        """Request a new monitor observation within the same terminal budget."""
        self.check()
        self.ack_event.clear()
        with self._state():
            self.final_request += 1
            request, before = self.final_request, self.sample_sequence
        self.wake_event.set()
        while True:
            self.check()
            with self._state():
                acknowledged = self.final_ack >= request and self.sample_sequence > before
            if acknowledged:
                break
            self.ack_event.wait(timeout=min(self.policy.interval_seconds,
                self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))))

    def finish(self, *, publication=None):
        """Retain any shutdown/ack failure without masking controller cancellation."""
        try:
            return self._action(self._scopefull.records["finish"],
                                lambda: self._finish(publication=publication))
        except BaseException as exc:
            self._fail_safely(exc, self._scopefull.records["finish"])
            raise

    def _finish(self, *, publication=None):
        """After publication, request NEW sample, stop/join, then decide."""
        if self.finished:
            self.check()
            return
        self.begin_terminal()
        self.check()
        if publication is not None and not publication.eligible:
            raise self._timeout("report staging eligibility")
        self._final_observation()
        self._stop_monitor()
        self.check()
        self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))
        eligible = publication is None or publication.eligible
        # Nonblocking short-state acquisition after the last budget read: no
        # blocking lock wait can slip between budget validation and decision.
        # Scheduling/kernel calls are not an OS-hard wall-clock guarantee.
        with self._state(nonblocking=True):
            if (self.local_error is not None or self.first_failure is not None or self.cleanup_errors
                    or not self.monitor_exited or not self.stop_intent
                    or not eligible or self.custody_incomplete):
                raise ResourcePolicyViolation("resource decision refused")
            self.state = "DECIDED"
            self.finished = True

    def _success_handoff(self):
        # Called after finish's own full capture, not from inside its action.
        if not self.finished or self.custody_incomplete:
            raise self.terminal_failure
        self.check()
        self.remaining(self.operation_deadline(_POLICY_CLEANUP_SECONDS))
        entry = self._scopefull
        if self.custody_incomplete:
            entry.incomplete = True
        entry.run(entry.records["parent"])
        entry.run(entry.records["releaseprep"])
        self._detach_entry("RELEASED")

    def diagnostics(self):
        record = self._new_record("diagnostic_projection")
        fallback = self._new_record("diagnostic_timeout")
        record.bind(self._project_diagnostics, record.format_record)
        fallback.bind(self._timeout, "diagnostic snapshot")
        try:
            return self._scopefull.run(record)
        except BaseException as exc:
            # run rooted raw M and its full/capture result BEFORE timeout or
            # fallback. Cancellation remains EXACT original, never a fallback.
            if isinstance(exc, (KeyboardInterrupt, SystemExit, CancelledError)):
                raise
            self.custody_incomplete = self._scopefull.incomplete = True
            self._scopefull.attempt(fallback)
            raise

    def _project_diagnostics(self, format_record):
        if self.local_error is None:
            with self._state():
                summary = dict(self._summary)
        else:
            # Never reacquire a lock which timed out just to print diagnostics.
            summary = dict(self._summary)
        summary["policy"] = dict(summary["policy"])
        summary["first_failure"] = (None if summary["first_failure"] is None
                                    else dict(summary["first_failure"]))
        summary["cleanup_errors"] = list(summary["cleanup_errors"])
        if summary["last_observation"] is not None:
            summary["last_observation"] = dict(summary["last_observation"])
        if self.local_error is not None:
            failure = _policy_failure(self.local_error,
                format_record, self._scopefull)
            if summary["first_failure"] is None:
                summary["first_failure"] = (dict(self.local_first_failure)
                    if self.local_first_failure is not None else failure)
            if len(summary["cleanup_errors"]) < 8:
                summary["cleanup_errors"].append(failure["message"][:338])
        return summary


class ProcessMemorySampler:
    def __init__(self, runtime, *, interval=0.05):
        from .client_memory_scope import ClientMemoryScope
        self.runtime = runtime
        declared = getattr(runtime, "_benchmark_client_memory_owner", None)
        if (type(declared) is ClientMemoryScope and declared.root_pid == os.getpid()
                and declared.claim_sampling()):
            self.client_memory_scope = declared
        else:
            self.client_memory_scope = ClientMemoryScope()
            self.client_memory_scope.claim_sampling()
        runtime._benchmark_client_memory_owner = self.client_memory_scope
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak = 0
        self.provider_peak = None
        self.samples = 0
        self.max_sample_seconds = 0.0
        self.error = False
        self.identities = {}
        self._sample_lock = threading.RLock()
        self._measurement = None
        self._snapshot_lock = threading.Lock()
        self._latest = None
        self._latest_at = None
        self._role_peaks = {}
        self.thread = threading.Thread(target=self._run, name="pllm-process-rss", daemon=True)

    def sample(self):
        with self._sample_lock:
            self._sample()

    def _sample(self):
        start = time.monotonic()
        self.client_memory_scope.begin_sample()
        topology = self.runtime._topology
        pids = {"client": os.getpid()}
        readings = {}
        if topology is not None:
            with topology._process_lock:
                processes = dict(topology._processes)
            for role, process in processes.items():
                pids[role] = process.pid
        native_roles = set(pids)
        pids.update(self.client_memory_scope.targets(
            {pid for role, pid in pids.items() if role != "client"}))
        try:
            total = 0
            observed = {}
            for role, pid in pids.items():
                try:
                    if pid is None:
                        raise ValueError("nonlocal resource domain")
                    process = psutil.Process(pid)
                    identity = (pid, process.create_time())
                    if role in native_roles and self.identities.setdefault(role, identity) != identity:
                        raise ValueError("role process replaced during measurement")
                    rss = process.memory_info().rss
                    if role not in native_roles and psutil.Process(pid).create_time() != identity[1]:
                        # Recheck registered helper birth with a fresh handle:
                        # Process.create_time() itself caches its first result.
                        raise ValueError("client helper identity changed during RSS read")
                    readings[role] = (*identity, rss)
                    if role in native_roles:
                        total += rss
                        observed[role] = rss
                except (psutil.Error, OSError, ValueError):
                    if role in native_roles:
                        self.error = True
            if set(observed) != native_roles:
                return
            self.peak = max(self.peak, total)
            if len(native_roles) > 1:
                provider_total = total - observed["client"]
                self.provider_peak = max(self.provider_peak or 0, provider_total)
            self.samples += 1
            from .benchmark_failure import ROLES
            with self._snapshot_lock:
                self._latest = {"latest_total_bytes": total, "peak_total_bytes": self.peak,
                    "roles": {role: {"latest_bytes": rss,
                        "peak_bytes": max(rss, self._role_peaks.get(role, 0))}
                        for role, rss in observed.items() if role in ROLES}}
                for role, value in self._latest["roles"].items():
                    self._role_peaks[role] = value["peak_bytes"]
                self._latest_at = time.monotonic()
        except (psutil.Error, OSError, ValueError):
            self.error = True
        finally:
            span = time.monotonic() - start
            self.client_memory_scope.observe(readings, span_seconds=span)
            self.max_sample_seconds = max(self.max_sample_seconds, span)

    def failure_snapshot(self):
        """Last complete sample only; no psutil calls on the abort path."""
        from copy import deepcopy
        if not self._snapshot_lock.acquire(blocking=False):
            return None
        try:
            if self._latest is None:
                return None
            value = deepcopy(self._latest)
            value["sample_age_seconds"] = max(0, time.monotonic() - self._latest_at)
            value["sampling_incomplete"] = self.error
            return value
        finally:
            self._snapshot_lock.release()

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def start(self):
        self.sample()
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.sample()
        return self._measurement if self._measurement is not None else self._report()

    def finish_measurement(self):
        """Freeze the report before providers exit; keep sampling for cleanup diagnostics."""
        with self._sample_lock:
            self.sample()
            self._measurement = self._report()

    def _report(self):
        return {
            "schema": "pllm.native_process_memory.v1",
            "sampled_total_peak_rss_bytes": None if self.error or not self.samples else self.peak,
            "sampled_provider_peak_rss_bytes": None if self.error else self.provider_peak,
            "samples": self.samples, "sample_interval_seconds": self.interval,
            "maximum_sample_span_seconds": self.max_sample_seconds,
            "complete": not self.error,
            "scope": "same-window sum of client/dashboard and live provider RSS, startup through responses; includes native relay and sampler",
            "limitations": "sampling can miss short peaks; shared pages may count in more than one process; excludes OS file cache and GPU allocations not charged to process RSS",
        }
