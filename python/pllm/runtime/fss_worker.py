"""Authenticated, one-attempt FuseFSS roles with strictly offline material tapes.

The client must await dealer prepare (both seal acknowledgements) before sending
either input, and upload both inputs before starting either holder. Each holder
independently enforces its local seal/input barrier. No dealer participates in
online execution. Native admission precedes tape creation; disk pricing is not
RSS, native-cap expansion, authentication of source publishers, or qualification.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from functools import wraps
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import resource
import secrets
import threading
import tempfile
import time

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from pllm import _native
from pllm.configuration import Experiment
from pllm.deployment.network import NetworkError
from pllm.deployment.resources import _MemoryReservation, reserve_incremental_memory, reserve_incremental_disk
from .delegated_transport import _connections
from .delegated_worker import _Reservation, _PayloadResponse, _body
from .replicated_worker import native_call
from pllm.protocols import FuseFssSourceDecoder
from .fss_source import resolve_client_source, load_role_source, _policy, _check_contract_policy
from .fss_child_status import (StatusWriter, source_status_scope, ExecutionProgress,
                               PROGRESS_SAMPLES, _UPDATE, _END, _FAIL)
from .fss_tape import MaterialTape, MATERIAL_RECEIVE_BYTES, MATERIAL_RECEIVE_RECORDS, MATERIAL_RECEIVE_PYTHON_BYTES
from .fss_transport import price_transport, timeout_limit, transport_capacity, transport_material_delivery
from .benchmark_delegated import FSS_PHASE_COUNTERS
from .source_io import _DECODER_SOURCE_BYTES
from . import fss_protocol as p


_NATIVE_COUNT_MAX = (1 << 64) - 1  # native usize counts / u64 callback encodings
_RETIREMENT_LIMIT = 1024
_RETIREMENT_CONTROL_MEMORY = 64 << 10
_METRICS_MEMORY_ERRORS = frozenset({
    "CLIENT_MEMORY_OBSERVATION_UNAVAILABLE", "CLIENT_MEMORY_PRESSURE",
    "CLIENT_MEMORY_CAPACITY_CHANGED",
})


def _key(value):
    if (type(value) is not str or not 16 <= len(value) <= 512
            or any(not 33 <= ord(c) <= 126 for c in value)):
        raise ValueError("FuseFSS requires bounded distinct ASCII credentials")
    return value


def _hex(value):
    return p.digest(value)


def _integer(value, maximum, *, minimum=0):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("FuseFSS integer exceeds admission")
    return value


def _retirement_identity(request, holder, epochs, challenge):
    return {"request": request, "sender": "dealer", "holder": holder,
            "dealer_epoch": epochs["dealer"], "holder_epoch": epochs[holder],
            "challenge": challenge}


def _retirement_ack(key, identity):
    return {"proof": hmac.digest(key.encode("ascii"), b"pllm.fss.abort-retirement.v1\0"
                                + p.pack(identity, limit=_RETIREMENT_LIMIT), "sha256")}


def _channels(role, api_key, connections, credentials):
    if role not in p.ROLES:
        raise ValueError("FuseFSS role differs")
    _key(api_key)
    outgoing_roles = p.HOLDERS if role == "dealer" else tuple(r for r in p.HOLDERS if r != role)
    incoming_roles = () if role == "dealer" else ("dealer", *outgoing_roles)
    outgoing = dict(zip(outgoing_roles, _connections(connections, outgoing_roles)))
    if type(credentials) is not dict or set(credentials) != set(incoming_roles):
        raise ValueError("FuseFSS incoming credential directions differ")
    incoming = {r: _key(credentials[r]) for r in incoming_roles}
    keys = [api_key, *incoming.values(), *(key for _, key in outgoing.values())]
    if len(set(keys)) != len(keys):
        raise ValueError("FuseFSS client and directed peer credentials must differ")
    return outgoing, incoming


async def _sample_progress(attempt):
    """At most ten best-effort opportunities within the original deadline.

    Reuse the expiry task, not callback traffic. Skip missed/unrepresentable
    opportunities rather than bursting stale samples. Clock/recording faults
    disable sampling only; the caller still owns the original expiry wait.
    Decoder admission clamps this attempt deadline to the caller's remaining
    lifetime. Other capacities have only the local attempt TTL; neither grants
    a synchronized end-to-end client deadline or a sampling-delivery guarantee.
    """
    try:
        origin = previous = time.monotonic()
        expires = attempt.expires
        if not math.isfinite(origin) or not math.isfinite(expires) or expires <= origin:
            return
        duration = expires - origin
        sampling_end = duration - min(10, duration / 16)
        for index in range(1, PROGRESS_SAMPLES + 1):
            now = time.monotonic()
            if (not math.isfinite(now) or now < previous or now >= expires
                    or attempt.retiring or attempt.stop.is_set()):
                return
            previous = now
            due = origin + sampling_end * index / PROGRESS_SAMPLES
            if not now < due < expires:
                continue
            await asyncio.sleep(due - now)
            now = time.monotonic()
            if (not math.isfinite(now) or now < previous or now >= expires
                    or attempt.retiring or attempt.stop.is_set()):
                return
            previous = now
            attempt.progress_sample()
    except asyncio.CancelledError:
        raise
    except BaseException:
        pass  # Diagnostics do not replace real errors or invent a deadline.


class _RetirementFailed(RuntimeError):
    """Attempt cleanup did not establish settlement."""


class _RoleDrain:
    """Loop-owned evidence for every attempt and reservation in this process."""

    def __init__(self):
        self.attempts = self.drained = self.roots = self.released = 0
        self.failed = self.stop_requested = self.lifespan_complete = False

    def observe(self, reservation):
        self.roots += 1
        reservation.release_observation._outcome.add_done_callback(self._settled)

    def _settled(self, outcome):
        if not outcome.cancelled() and outcome.result() is True:
            self.released += 1
        else:
            self.failed = True

    def finish(self):
        self.lifespan_complete = (self.stop_requested and not self.failed and self.attempts == self.drained
                                  and self.roots == self.released)


class _AttemptCustody:
    """Prearm the original memory token before importing any attempt resources.

    A failed drain is evidence of uncertainty, never permission to retry a
    physical close. Only the existing final reply/root release can authorize
    the memory backend, and only after successful serial attempt cleanup.
    """

    def __init__(self, manager, *, settle_disk=False):
        self.manager = manager
        self.settle_disk = settle_disk
        self.owners = (self,)
        self.disk_reservations = []
        self.tape = None
        self.clean = True  # No attempt yet; safe to release an unused root.
        self.releasing = None

    def __enter__(self):
        self.manager.__enter__()
        try:
            self.manager.retain_failed(self.owners)
            if not self.manager.pending_retirement:
                raise _RetirementFailed("FuseFSS attempt custody was not published")
        except BaseException:
            # No attempt owners exist yet. A publication that committed before
            # raising still needs the retained exit path. Keep the primary.
            try:
                if self.manager.pending_retirement and self.manager._failed is self.owners:
                    self.__exit__()
                else:
                    self.manager.close()
            except BaseException:
                pass
            raise

    def __exit__(self, *_):
        if self.clean:
            self.clean = False
            self.releasing = threading.get_ident()
            try:
                self.manager.drain_failed()
            finally:
                self.releasing = None
            # The original backend and every handler/reply lease have settled.
            # A refused memory exit must leave the disk contexts in custody.
            if self.settle_disk:
                while self.disk_reservations:
                    self.disk_reservations[-1].__exit__(None, None, None)
                    self.disk_reservations.pop()
            self.owners = ()
            self.tape = None

    def close(self):
        # Called by drain_failed, including administrative calls. Never run
        # tape.close here: a refused submission or lost result is sticky.
        if self.releasing != threading.get_ident():
            raise _RetirementFailed("FuseFSS retirement failed")


class _Attempt:
    """Single retirement owner; leases outlive handlers and exported HTTP bodies."""

    def __init__(self, reservation, ttl):
        self.reservation = reservation
        self.release_observation = getattr(reservation, "release_observation", None)
        manager = getattr(reservation, "_manager", None)
        self.custody = manager if isinstance(manager, _AttemptCustody) else None
        self.expires = time.monotonic() + ttl
        self.loop = asyncio.get_running_loop()
        self.request_id = self.epochs = self.contract = None
        self.loaded = self.native = self.tape = self.admission = None
        self.transport_resources = None
        # At most source, tape and native guard owners.
        self.disk_reservations = [] if self.custody is None else self.custody.disk_reservations
        self.source_disk_lease = None
        self.input = self.output = None
        self.phase = "admitting"
        self.stop = threading.Event()
        self.native_frame_cleanup_failed = threading.Event()
        self.callback_lock = threading.Lock()
        self.callback_pending = False
        self.callback_futures = set()
        self.callback_tasks = set()
        self.handlers = set()
        self.clients = {}
        self.job = self.timer = self.close_task = None
        self.control_busy = self.peer_busy = False
        self.retiring = False
        self.finished_callback = False
        self.mailbox = None
        self.mail_available = asyncio.Event()
        self.mail_empty = asyncio.Event()
        self.mail_empty.set()
        self.rpc_locks = {role: asyncio.Lock() for role in p.ROLES}
        self.sent = {r: 0 for r in p.ROLES}
        self.material_count = self.peer_received = self.peer_sent = 0
        self.peer_bytes = p.peer_bytes()
        self.native_run_ns = None
        self.delivery_callback_ns = self.seal_callback_ns = 0
        self.exchange_callback_ns = 0
        self.progress = None  # Allocated only on holder run, inside role lease.
        self.confirm_abort = None
        self.retirement_claimed = False

    def progress_enter(self, stage, meta=None):
        try:
            if self.progress is not None:
                self.progress.enter(stage, meta)
        except BaseException:
            pass  # Optional clocks/tags/diagnostics never replace real errors.

    def progress_sample(self, kind=_UPDATE):
        try:
            if self.progress is not None:
                self.progress.sample(self, kind)
        except BaseException:
            pass

    def progress_returned(self, count):
        try:
            if self.progress is not None:
                self.progress.returned += count
        except BaseException:
            pass

    def cancelled(self):
        return self.stop.is_set() or time.monotonic() >= self.expires

    def reserve_disk(self, amount, directory):
        if amount:
            manager = reserve_incremental_disk(amount, directory=directory)
            lease = manager.__enter__()
            self.disk_reservations.append(manager)
            return lease

    def signal(self):
        """Safe inside native cancel callbacks: never join or call native again."""
        if self.stop.is_set():
            return
        self.stop.set()
        with self.callback_lock:
            for future in tuple(self.callback_futures):
                future.cancel()
        self.loop.call_soon_threadsafe(self.mail_available.set)
        self.loop.call_soon_threadsafe(self.mail_empty.set)

    def clear_failure(self, error):
        if self.release_observation is None:
            p.clear_failure_frames(error)
        elif self.reservation is not None:
            self.reservation.clear_failure(error, p.clear_failure_frames)
        else:
            # A retirement task can report interruption after settlement.
            with suppress(BaseException):
                p.clear_failure_frames(error)

    async def call_native(self, function, *args, **kwargs):
        if self.release_observation is not None:
            kwargs["_clear_failure"] = self.clear_failure
        return await native_call(function, *args, **kwargs)

    async def close(self):
        if self.close_task is None:
            if self.phase == "complete":
                self.progress_enter("retiring")
                self.progress_sample()
            else:
                self.progress_sample(_FAIL)  # Before stop/drain, preserve wait.
            self.retiring = True
            self.signal()
            self.close_task = asyncio.create_task(self._close())
        interrupted = False
        try:
            while not self.close_task.done():
                try:
                    await asyncio.shield(self.close_task)
                except asyncio.CancelledError:
                    interrupted = True
            self.close_task.result()
        except BaseException:
            if self.release_observation is not None:
                self.release_observation._finish(False)
            raise
        if interrupted:
            raise asyncio.CancelledError

    async def _close(self):
        # Callers remove themselves from handlers before joining this owner.
        errors = []
        async def drain(function, *args):
            try:
                await self.call_native(function, *args)
            except BaseException as error:
                self.clear_failure(error)
                errors.append(True)
                return False
            return True

        async def join(*tasks):
            results = await asyncio.gather(*tasks, return_exceptions=True)
            if self.release_observation is not None:
                for result in results:
                    if isinstance(result, BaseException) and result.__traceback__ is not None:
                        self.clear_failure(result)

        if self.timer is not None:
            self.timer.cancel()
        tasks = set(self.handlers) | set(self.callback_tasks)
        for task in tasks:
            task.cancel()
        # Closing sockets unblocks outstanding callback RPCs before joining native.
        results = await asyncio.gather(*(c.aclose() for c in self.clients.values()), return_exceptions=True)
        for error in results:
            if isinstance(error, BaseException):
                self.clear_failure(error)
                errors.append(True)
        results = None
        # Mark the shielded job cancelled before native.cancel can unblock its
        # thread with a competing error. native_call still drains that thread.
        if self.job is not None:
            self.job.cancel()
        if self.native is not None:
            await drain(self.native.cancel)
        if self.job is not None:
            await join(self.job)
        await join(*tasks)
        # Flush thread-safe callback scheduling, including cancelled-before-start.
        await asyncio.sleep(0)
        while self.callback_tasks:
            pending = tuple(self.callback_tasks)
            for task in pending:
                task.cancel()
            await join(*pending)
        if self.timer is not None:
            await join(self.timer)
        if self.native is not None:
            await drain(self.native.close)
        if self.tape is not None:
            await drain(self.tape.close)
        if self.loaded is not None:
            def close_source():
                if self.source_disk_lease is not None:
                    # The native fstat getter can release the GIL while borrowing
                    # its program. Drain that borrow before mutable native close.
                    self.source_disk_lease.clear_backing()
                self.loaded.close()
            await drain(close_source)
        if self.confirm_abort is not None:
            # After joining material delivery, before refunding the dealer's
            # original roots. A missing ACK leaves those tokens in custody.
            try:
                await self.confirm_abort(self)
            except BaseException as error:
                self.clear_failure(error)
                errors.append(True)
            finally:
                self.confirm_abort = None
        # Source files, native exact-nonce index and tape may overlap. Shared
        # process-local leases outlive every owner/callback, including failure.
        # A failed owner cleanup must not refund potentially live disk either.
        if self.custody is None or not self.custody.settle_disk:
            while not errors and self.disk_reservations:
                await drain(self.disk_reservations[-1].__exit__, None, None, None)
                if not errors:
                    self.disk_reservations.pop()
        self.clients.clear()
        self.mailbox = self.input = self.output = self.contract = None
        self.native = self.loaded = self.job = self.timer = None
        self.transport_resources = None
        if not errors:
            self.source_disk_lease = None
        self.phase = "closed"
        if self.custody is not None:
            self.custody.tape = self.tape
        # A failed native cleanup must not silently refund potentially live owners.
        if errors:
            self.progress_sample(_FAIL)
            self.progress = None
            raise _RetirementFailed("FuseFSS retirement failed")
        self.tape = None
        if self.custody is not None:
            self.custody.clean = True
        try:
            # Seal the root only after serial cleanup. Its release observation
            # therefore includes that cleanup and the independent reply drain.
            self.reservation.close()
        except BaseException:
            self.progress_sample(_FAIL)
            self.progress = None
            raise
        self.reservation = None
        if self.custody is None or not self.custody.settle_disk:
            self.progress_sample(_END)
            self.progress = None


def create_fss_worker_app(experiment, role, api_key, *, peer_connections,
                           peer_credentials, source_pins=None, ttl=300,
                           tape_directory=None, source_status=None, _confirm_abort_retirement=False,
                           _role_drain=None):
    """One independent dealer or holder; no reusable requests/reconnects/retries.

    Source disk is reserved from the locally recomputed native source contract
    before import. Transport disk is priced after native role admission and held
    before tape/guard creation. Shared reservations recheck device free space;
    they are process-local logical charges, not cross-process filesystem quotas.
    Decoder admission requires the client's remaining_seconds; ttl is its local
    maximum. The admission-time clamp cannot be refreshed by subsequent traffic.
    """
    policy = _policy(experiment)
    configured_capacity = policy.capacity
    configured_delivery = policy.material_delivery
    if (type(ttl) not in (int, float) or not math.isfinite(ttl)
            or not 0 < ttl <= timeout_limit(configured_capacity)):
        raise ValueError("FuseFSS lifetime differs")
    if tape_directory is not None and not isinstance(tape_directory, Path):
        raise ValueError("FuseFSS tape directory differs")
    native_directory = Path(tempfile.gettempdir())  # native tempfile owners use the OS temporary directory
    tape_directory = tape_directory if tape_directory is not None else native_directory
    outgoing, incoming = _channels(role, api_key, peer_connections, peer_credentials)
    if not callable(getattr(_native, "FssRoleRequest", None)):
        raise ValueError("installed native core lacks FssRoleRequest; rebuild required")
    with source_status_scope(source_status) as status:
        source = resolve_client_source(experiment, expected_pins=source_pins, **status.callbacks)
    capacity = transport_capacity(source.contract)
    delivery = transport_material_delivery(source.contract)
    _check_contract_policy(source.contract, policy)
    if capacity != configured_capacity or delivery != configured_delivery:
        raise ValueError("FuseFSS native source policy differs from configuration")
    if _confirm_abort_retirement and delivery != "batch-v1":
        raise ValueError("FuseFSS abort retirement control requires batch-v1")
    # One shared/refcounted owner covers admission, native callbacks, incoming
    # bodies and exported ACKs. Batch Python overlap is additional to both the
    # legacy role owner and native's separately checked queue reservation.
    role_memory = p.ROLE_MEMORY + (p.MATERIAL_BATCH_PYTHON_BYTES if delivery == "batch-v1" else 0)
    # This online owner is a checked subdivision of the existing ROLE_MEMORY,
    # not an increase or reuse of the offline batch allowance. Benchmark pricing
    # enumerates it alongside native/source/HTTP/AEAD owners under the same cap.
    receive_python = (MATERIAL_RECEIVE_PYTHON_BYTES
                      if policy.online_schedule in FuseFssSourceDecoder.WAVEFRONT_SCHEDULES else 0)
    configuration = experiment.configuration_digest()
    epoch = secrets.token_hex(32)
    active = None
    closing = False
    seen, seen_frames = {}, set()
    # These are epoch-local *session* ledgers, not primitive/frame ledgers:
    # at most min(64, budget.requests) IDs and one bind hash per burned ID.
    # Per-attempt replay/order uses exact sequences and native-bound metadata,
    # with only one incoming mailbox and one live outgoing callback.
    handlers, retirements = set(), set()
    admission_lock = asyncio.Lock()
    retired_sessions = 0
    phase_timing = dict.fromkeys(FSS_PHASE_COUNTERS, 0)

    def authorized(request, key):
        values = request.headers.getlist("authorization")
        return (len(values) == 1 and values[0].isascii()
                and hmac.compare_digest(values[0], f"Bearer {key}"))

    def reply(value, reservation, limit=p.CONTROL_LIMIT):
        payload = p.pack(value, limit=limit)
        return _PayloadResponse(payload, reservation, limit=limit, media_type="application/octet-stream")

    def reserve(manager, *, observed=False):
        try:
            reservation = _Reservation(manager, observe_release=observed or _role_drain is not None)
            if _role_drain is not None:
                _role_drain.observe(reservation)
            return reservation
        except BaseException:
            if _role_drain is not None:
                _role_drain.failed = True
            raise

    async def retire(attempt):
        nonlocal active, retired_sessions
        try:
            await attempt.close()
        except BaseException:
            if _role_drain is not None:
                _role_drain.failed = True
            raise
        else:
            if _role_drain is not None and not attempt.graceful_drained:
                attempt.graceful_drained = True
                _role_drain.drained += 1
        finally:
            if not _confirm_abort_retirement and active is attempt and attempt.reservation is None:
                active = None
                retired_sessions += 1

    def track_settlement(attempt):
        def settled(outcome):
            nonlocal active, retired_sessions
            released = outcome.result()
            attempt.progress_sample(_END if released else _FAIL)
            attempt.progress = None
            if active is attempt and released:
                if attempt.request_id is not None:
                    seen[attempt.request_id] = True
                active = None
                retired_sessions += 1

        attempt.release_observation._outcome.add_done_callback(settled)

    def schedule_retire(attempt):
        attempt.retiring = True
        attempt.signal()
        task = asyncio.create_task(retire(attempt))
        retirements.add(task)
        def done(task):
            retirements.discard(task)
            if not task.cancelled():
                error = task.exception()
                if error is not None:
                    attempt.clear_failure(error)
        task.add_done_callback(done)

    async def callback_job(attempt, function, args):
        task = asyncio.current_task()
        attempt.callback_tasks.add(task)
        try:
            if attempt.cancelled():
                raise ValueError("FuseFSS callback retired")
            async with asyncio.timeout(max(0, attempt.expires - time.monotonic())):
                return await function(attempt, *args)
        except BaseException as error:
            attempt.clear_failure(error)
            raise
        finally:
            args = function = None
            attempt.callback_tasks.discard(task)
            with attempt.callback_lock:
                attempt.callback_pending = False

    def bridge(attempt, function, *args):
        with attempt.callback_lock:
            if attempt.cancelled() or attempt.callback_pending or attempt.callback_futures:
                raise ValueError("FuseFSS callback retired")
            # A cancelled concurrent Future may finish before its coroutine has
            # drained. Keep the single payload slot until callback_job retires;
            # otherwise a caught callback failure could enqueue retained bodies.
            attempt.callback_pending = True
            job = callback_job(attempt, function, args)
            try:
                future = asyncio.run_coroutine_threadsafe(job, attempt.loop)
            except BaseException:
                job.close()
                attempt.callback_pending = False
                raise
            attempt.callback_futures.add(future)
        try:
            return future.result(timeout=max(.001, attempt.expires - time.monotonic()))
        finally:
            args = function = None
            future.cancel()
            with attempt.callback_lock:
                attempt.callback_futures.discard(future)

    def callback_meta(attempt, raw, kind, expected_role):
        if type(raw) is not bytes or len(raw) > attempt.admission["callback_metadata_bytes_bound"]:
            raise ValueError("FuseFSS callback metadata exceeds admission")
        meta = p.metadata(raw)
        fields = {"schema", "kind", "kernel", "role"} | (
            {"pc", "packet_bytes_bound"} if kind == "material" else {"frame", "frame_bytes"})
        if (set(meta) != fields or meta["schema"] != "pllm.fss.callback.v1"
                or meta["kind"] != kind or type(meta["role"]) is not int or meta["role"] != expected_role):
            raise ValueError("FuseFSS callback identity differs")
        kernel = meta["kernel"]
        if type(kernel) is not dict or set(kernel) != {"context", "plan_digest", "ordinal"}:
            raise ValueError("FuseFSS kernel differs")
        _hex(kernel["plan_digest"])
        _integer(kernel["ordinal"], attempt.admission["kernels"] - 1)
        context = kernel["context"]
        if type(context) is not dict or set(context) != {"plan", "session", "operation", "first_tensor_index"}:
            raise ValueError("FuseFSS callback context differs")
        for name in ("plan", "session", "operation"):
            _hex(context[name])
        _integer(context["first_tensor_index"], (1 << 64)-1)
        if (context["session"] != attempt.request_id
                or context["plan"] != attempt.admission["context"]["plan"]):
            raise ValueError("FuseFSS callback session/program differs")
        if kind == "material":
            _integer(meta["pc"], (1 << 64)-1)
            _integer(meta["packet_bytes_bound"], attempt.admission["largest_packet_bytes"], minimum=1)
        else:
            # Frame is kernel-local, but can never reach the admitted whole-run
            # count. Its exact expected index/context is matched to native below.
            _integer(meta["frame"], attempt.admission["frames_per_party"] - 1)
            _integer(meta["frame_bytes"], attempt.admission["peer_frame_bytes_bound"])
        return meta

    def peer_client(attempt):
        return httpx.AsyncClient(trust_env=False, follow_redirects=False,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            timeout=httpx.Timeout(max(.001, attempt.expires-time.monotonic()), connect=10, pool=10))

    async def peer_reply(client, url, key, raw, counts, phase, limit):
        counts[f"{phase}_upload_bytes"] += len(raw)
        result_bytes = bytearray()
        async with client.stream("POST", url, content=raw, headers={"authorization": f"Bearer {key}",
                "content-type": "application/octet-stream"}) as result:
            lengths = result.headers.get_list("content-length")
            if (len(lengths) != 1 or not lengths[0].isascii()
                    or not lengths[0].isdigit() or len(lengths[0]) > 5 or not 0 < int(lengths[0]) <= limit
                    or result.headers.get("content-encoding", "identity") != "identity"):
                raise ValueError("FuseFSS peer ACK declaration differs")
            async for block in result.aiter_raw(chunk_size=limit):
                counts[f"{phase}_download_bytes"] += len(block)
                if len(result_bytes)+len(block) > int(lengths[0]):
                    raise ValueError("FuseFSS peer ACK exceeds bound")
                result_bytes.extend(block)
            if result.status_code != 200 or len(result_bytes) != int(lengths[0]):
                raise ValueError("FuseFSS peer ACK differs")
        return bytes(result_bytes)

    async def rpc(attempt, peer, action, value, phase):
        # Material callbacks stay serial. Only the final seal barrier fans out
        # to both holders, with one request per connection and no retries.
        async with attempt.rpc_locks[peer]:
            if attempt.cancelled():
                raise ValueError("FuseFSS peer attempt retired")
            origin, key = outgoing[peer]
            if peer not in attempt.clients:
                attempt.clients[peer] = peer_client(attempt)
            raw = (p.pack_material_batch(value) if action == "material-batch"
                   else p.pack(value, limit=p.FRAME_LIMIT))
            result = None
            try:
                result = await peer_reply(attempt.clients[peer],
                    f"{origin}/v1/fss/{attempt.request_id}/{action}", key, raw,
                    attempt.peer_bytes[peer], phase, p.CONTROL_LIMIT)
                expected = {"accepted": True, "sequence": value["sequence"]}
                if action == "material-batch":
                    expected["count"] = value["count"]
                if p.pack(p.unpack(result, limit=p.CONTROL_LIMIT)) != p.pack(expected):
                    raise ValueError("FuseFSS peer ACK differs")
            finally:
                raw = value = result = None

    async def confirm_abort(attempt):
        # Native execution and callback tasks have joined before this phase.
        # Each holder independently retires; a failed first proof does not
        # prevent requesting the second within the same original deadline.
        proved = True
        for holder in p.HOLDERS:
            remaining = attempt.expires - time.monotonic()
            if remaining <= 0:
                raise _RetirementFailed("FuseFSS remote retirement deadline spent")
            origin, key = outgoing[holder]
            identity = _retirement_identity(attempt.request_id, holder, attempt.epochs, secrets.token_hex(32))
            try:
                async with asyncio.timeout(remaining):
                    async with peer_client(attempt) as client:
                        result = await peer_reply(client,
                            f"{origin}/v1/fss/{attempt.request_id}/retire-material", key,
                            p.pack(identity, limit=_RETIREMENT_LIMIT), attempt.peer_bytes[holder],
                            "setup", _RETIREMENT_LIMIT)
                    if (not hmac.compare_digest(result, p.pack(_retirement_ack(key, identity)))
                            or time.monotonic() >= attempt.expires):
                        raise ValueError("FuseFSS retirement ACK differs")
            except Exception as error:
                attempt.clear_failure(error)
                proved = False
        if not proved:
            raise _RetirementFailed("FuseFSS remote retirement unconfirmed")

    async def deliver(attempt, raw, packet):
        if role != "dealer" or attempt.phase != "preparing":
            raise ValueError("FuseFSS dealer is offline only")
        value = p.metadata(raw)
        recipient_index = _integer(value.get("role"), 1)
        meta = callback_meta(attempt, raw, "material", recipient_index)
        if type(packet) is not bytes or not 0 < len(packet) <= meta["packet_bytes_bound"]:
            raise ValueError("FuseFSS material size differs")
        peer = p.HOLDERS[recipient_index]
        sequence = attempt.sent[peer]
        if sequence >= attempt.admission["primitive_requests_per_party"]:
            raise ValueError("FuseFSS material count exceeds admission")
        await rpc(attempt, peer, "material", {"sender": role, "sender_epoch": epoch,
            "recipient_epoch": attempt.epochs[peer], "sequence": sequence,
            "metadata": raw, "packet": packet}, "setup")
        attempt.sent[peer] += 1


    def require_batch(attempt):
        if (delivery != "batch-v1" or attempt.transport_resources is None
                or attempt.transport_resources.material_delivery != "batch-v1"):
            raise ValueError("FuseFSS material batch was not admitted")

    async def deliver_batch(attempt, recipient, records):
        require_batch(attempt)
        if role != "dealer" or attempt.phase != "preparing":
            raise ValueError("FuseFSS dealer is offline only")
        recipient = _integer(recipient, 1)
        p.material_batch_size(records)
        peer, count = p.HOLDERS[recipient], len(records)
        sequence = attempt.sent[peer]
        if count > attempt.admission["primitive_requests_per_party"] - sequence:
            raise ValueError("FuseFSS material batch count exceeds admission")
        for raw, packet in records:
            meta = callback_meta(attempt, raw, "material", recipient)
            if len(packet) > meta["packet_bytes_bound"]:
                raise ValueError("FuseFSS material size differs")
        await rpc(attempt, peer, "material-batch", {"sender": role, "sender_epoch": epoch,
            "recipient_epoch": attempt.epochs[peer], "sequence": sequence, "count": count,
            "records": records}, "setup")
        if attempt.cancelled():
            raise ValueError("FuseFSS material batch retired")
        attempt.sent[peer] += count

    async def exchange(attempt, raw, frame):
        if role not in p.HOLDERS or attempt.phase != "running":
            raise ValueError("FuseFSS online role differs")
        meta = callback_meta(attempt, raw, "peer", p.HOLDERS.index(role))
        if type(frame) is not bytes or len(frame) != meta["frame_bytes"]:
            raise ValueError("FuseFSS peer frame size differs")
        if attempt.peer_sent >= attempt.admission["frames_per_party"]:
            raise ValueError("FuseFSS frame count exceeds admission")
        peer = next(r for r in p.HOLDERS if r != role)
        attempt.progress_enter("outbound_ack", meta)
        await rpc(attempt, peer, "peer", {"sender": role, "epochs": attempt.epochs,
            "sequence": attempt.peer_sent, "metadata": raw, "frame": frame}, "online")
        attempt.peer_sent += 1
        if attempt.mailbox is None:
            attempt.progress_enter("mailbox", meta)
        while attempt.mailbox is None:
            if attempt.cancelled():
                raise ValueError("FuseFSS mailbox retired")
            attempt.mail_available.clear()
            await attempt.mail_available.wait()
        incoming, payload = attempt.mailbox
        p.matching_peer_metadata(incoming, raw)
        attempt.mailbox = None
        attempt.mail_empty.set()
        return payload

    async def finish_callback(attempt):
        if attempt.finished_callback:
            raise ValueError("FuseFSS repeated native finish")
        if role == "dealer":
            if any(attempt.sent[peer] != attempt.admission["primitive_requests_per_party"]
                   for peer in p.HOLDERS):
                raise ValueError("FuseFSS incomplete dealer material")

            async def seal(peer):
                await rpc(attempt, peer, "seal", {"sender": role, "sender_epoch": epoch,
                    "recipient_epoch": attempt.epochs[peer], "sequence": attempt.sent[peer]}, "setup")

            if delivery == "batch-v1":
                require_batch(attempt)
                # The client still waits at the prepare/finish barrier. The
                # single callback owns two small seal envelopes and bounded ACK
                # readers, with no batch payload live. Join before releasing it.
                async with asyncio.TaskGroup() as seals:
                    pending = [seals.create_task(seal(peer)) for peer in p.HOLDERS]
                if any(task.cancelled() for task in pending):
                    raise ValueError("FuseFSS material seal retired")
            else:
                for peer in p.HOLDERS:
                    await seal(peer)
            if attempt.cancelled():
                raise ValueError("FuseFSS material seal retired")
            for peer in p.HOLDERS:
                attempt.sent[peer] += 1
        else:
            if (attempt.mailbox is not None or attempt.peer_sent != attempt.admission["frames_per_party"]
                    or attempt.peer_received != attempt.peer_sent):
                raise ValueError("FuseFSS unconsumed peer frames")
        attempt.finished_callback = True

    def clear_native_callback_failure(attempt, error):
        # PyO3 can translate a callback exception before run sees it. Record
        # only a bit here; the event-loop owner fences release after native join.
        try:
            p.clear_failure_frames(error)
        except BaseException:
            if attempt.release_observation is None:
                raise
            attempt.native_frame_cleanup_failed.set()

    def native_callback(function):
        if role not in p.HOLDERS and not _confirm_abort_retirement and _role_drain is None:
            return function

        @wraps(function)
        def callback(self, *args):
            try:
                return function(self, *args)
            except BaseException as error:
                clear_native_callback_failure(self.attempt, error)
                raise
            finally:
                args = None
        return callback

    class Callbacks:
        def __init__(self, attempt):
            self.attempt = attempt

        @native_callback
        def deliver(self, meta, packet):
            started = time.perf_counter_ns()
            try:
                return bridge(self.attempt, deliver, meta, packet)
            finally:
                self.attempt.delivery_callback_ns += time.perf_counter_ns() - started

        @native_callback
        def deliver_batch(self, role, records):
            started = time.perf_counter_ns()
            try:
                return bridge(self.attempt, deliver_batch, role, records)
            except BaseException as error:
                self.attempt.retiring = True
                self.attempt.signal()
                if self.attempt.release_observation is None:
                    p.clear_failure_frames(error)
                raise
            finally:
                self.attempt.delivery_callback_ns += time.perf_counter_ns() - started

        @native_callback
        def material(self, meta):
            attempt = self.attempt
            if role not in p.HOLDERS or attempt.cancelled() or attempt.phase != "running":
                raise ValueError("FuseFSS material is sealed offline only")
            public = callback_meta(attempt, meta, "material", p.HOLDERS.index(role))
            attempt.progress_enter("tape", public)
            del public  # Gauge retains scalars only, not parsed context/IDs.
            packet = attempt.tape.take(meta)  # native-owned thread; never a dealer RPC
            attempt.progress_returned(1)
            attempt.progress_enter("native")
            return packet

        @native_callback
        def material_window(self, metadata):
            attempt = self.attempt
            try:
                if (role not in p.HOLDERS or attempt.cancelled() or attempt.phase != "running"
                        or attempt.transport_resources.python_receive_reservation_bytes != MATERIAL_RECEIVE_PYTHON_BYTES
                        or type(metadata) is not tuple or not 1 <= len(metadata) <= MATERIAL_RECEIVE_RECORDS):
                    raise ValueError("FuseFSS material receive is not admitted")
                requests, first, pcs, total = [], None, [], 0
                for raw in metadata:
                    meta = callback_meta(attempt, raw, "material", p.HOLDERS.index(role))
                    if first is None:
                        first = meta["kernel"]
                    if meta["kernel"] != first or meta["pc"] in pcs:
                        raise ValueError("FuseFSS material receive group differs")
                    # Do not impose a new numeric-PC sort. Tape AAD/cursor and
                    # native import enforce the original frozen schedule order.
                    pcs.append(meta["pc"])
                    total += meta["packet_bytes_bound"]
                    if total > MATERIAL_RECEIVE_BYTES:
                        raise ValueError("FuseFSS material receive exceeds admission")
                    requests.append((raw, meta["packet_bytes_bound"]))
                attempt.progress_enter("tape", meta)
                packets = attempt.tape.take_window(tuple(requests), cancelled=attempt.cancelled)
                attempt.progress_returned(len(packets))
                attempt.progress_enter("native")
                return packets
            except BaseException as error:
                attempt.retiring = True
                attempt.signal()
                if attempt.release_observation is None:
                    p.clear_failure_frames(error)
                raise

        @native_callback
        def exchange(self, meta, frame):
            self.attempt.progress_enter("callback")
            started = time.perf_counter_ns()
            try:
                result = bridge(self.attempt, exchange, meta, frame)
            finally:
                self.attempt.exchange_callback_ns += time.perf_counter_ns() - started
            self.attempt.progress_enter("native")
            return result

        @native_callback
        def finish(self):
            if self.attempt.cancelled() or self.attempt.phase != ("preparing" if role == "dealer" else "running"):
                raise ValueError("FuseFSS callback retired")
            if role in p.HOLDERS:
                self.attempt.progress_enter("tape")
                self.attempt.tape.finish()  # native-owned thread; validates complete consumption
                self.attempt.progress_enter("callback")
                result = bridge(self.attempt, finish_callback)
                self.attempt.progress_enter("native")
                return result
            started = time.perf_counter_ns()
            try:
                return bridge(self.attempt, finish_callback)
            except BaseException as error:
                self.attempt.retiring = True
                self.attempt.signal()
                if self.attempt.release_observation is None:
                    p.clear_failure_frames(error)
                raise
            finally:
                self.attempt.seal_callback_ns += time.perf_counter_ns() - started

        def cancel(self):
            self.attempt.signal()

    async def run(attempt, input_frame):
        def measured_run():
            # Clock the actual native call on its owning thread, excluding the
            # executor queue and later retirement. Native planning, callbacks,
            # packet/frame encoding and Python/native bridge overhead remain in it.
            started = time.perf_counter_ns()
            if role in p.HOLDERS:
                try:
                    attempt.progress = ExecutionProgress(source_status)
                    attempt.progress_sample()
                except BaseException:
                    pass
            try:
                return attempt.native.run(input_frame, Callbacks(attempt))
            finally:
                attempt.native_run_ns = time.perf_counter_ns() - started
        try:
            result = await attempt.call_native(measured_run, _cancel=attempt.signal)
            if attempt.cancelled() or not attempt.finished_callback:
                raise ValueError("FuseFSS native run incomplete")
            if role == "dealer":
                if result is not None:
                    raise ValueError("FuseFSS dealer returned private output")
                attempt.output = b""
            else:
                if type(result) is not bytes or not 0 < len(result) <= attempt.admission["output_frame_bytes"]:
                    raise ValueError("FuseFSS native output exceeds admission")
                attempt.output = result
            attempt.phase = "complete"
            attempt.progress_enter("complete")
        except BaseException as error:
            attempt.progress_sample(_FAIL)  # Freeze original wait before cleanup.
            result = input_frame = None
            attempt.clear_failure(error)
            attempt.retiring = True
            attempt.signal()
            # prepare/finish await this job. Let their wrapper report the bounded
            # rejection and join retirement after removing its handler ownership.
            # A detached holder run still needs automatic retirement.
            if not attempt.control_busy and attempt.close_task is None:
                schedule_retire(attempt)
            raise
        finally:
            if attempt.native_frame_cleanup_failed.is_set():
                attempt.reservation.fail_release()
            # native_call drains cancellation before this point. Publish once on
            # the event-loop thread, retaining aggregate failed-call work after
            # the attempt/source/tape retire, without keeping request identifiers.
            if attempt.native_run_ns is not None:
                phase = "preparation" if role == "dealer" else "online"
                phase_timing[f"{phase}_calls"] += 1
                phase_timing[f"{phase}_ns"] += attempt.native_run_ns
                if role == "dealer":
                    phase_timing["delivery_callback_ns"] += attempt.delivery_callback_ns
                    phase_timing["seal_callback_ns"] += attempt.seal_callback_ns
                else:
                    phase_timing["peer_sends"] += attempt.peer_sent
                    phase_timing["exchange_callback_ns"] += attempt.exchange_callback_ns
            input_frame = None

    def validate_admission(attempt, raw):
        a = p.metadata(raw)
        if (a.get("schema") != "pllm.fss.role_admission.v1" or type(a.get("role")) is not int
                or a["role"] != p.ROLES.index(role) or a.get("capacity", "capsule") != capacity):
            raise ValueError("FuseFSS native role admission differs")
        context = a.get("context")
        if (type(context) is not dict or set(context) != {"plan", "session", "operation", "first_tensor_index"}
                or context["session"] != attempt.request_id):
            raise ValueError("FuseFSS native session differs")
        for name in ("plan", "session", "operation"):
            _hex(context[name])
        _integer(context["first_tensor_index"], (1 << 64)-1)
        for name in ("kernels", "primitive_requests_per_party", "frames_per_party", "guard_capacity"):
            _integer(a.get(name), _NATIVE_COUNT_MAX)
        _integer(a.get("combined_reservation_bytes"), 64 << 20)
        _integer(a.get("peer_frame_bytes_bound"), p.PACKET_LIMIT)
        _integer(a.get("callback_metadata_bytes_bound"), p.METADATA_LIMIT, minimum=1)
        for name in ("input_frame_bytes", "output_frame_bytes"):
            _integer(a.get(name), 272, minimum=1)
        # Native admits every primitive/guard/work requirement. Tape adds tighter
        # storage limits, never authorizes a request rejected by native admission.
        resources = price_transport(a, attempt.contract)
        manifest = p.metadata(attempt.loaded.manifest_bytes)
        if context["plan"] != manifest.get("program"):
            raise ValueError("FuseFSS admitted program differs from loaded source")
        return a, resources

    async def manifest(request, reservation):
        return reply({"schema": "pllm.fss.worker.v1", "role": role, "epoch": epoch,
            "configuration": configuration, "source_lock": source.source_lock_digest,
            "tokenizer": source.tokenizer_digest, "transport": p.TRANSPORT}, reservation)

    async def metrics(request, reservation):
        value = {"schema": "pllm.fss.worker.metrics.v1", "role": role,
            "cpu_ns": time.process_time_ns(), "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                * (1 if os.sys.platform == "darwin" else 1024),
             "active_sessions": int(active is not None), "seen_requests": len(seen),
            "retired_sessions": retired_sessions, "serving_qualified": False,
             "phase_timing": dict(phase_timing)}
        if active is not None and active.progress is not None and active.progress.cached is not None:
            value["execution_progress"] = dict(active.progress.cached)
        return _PayloadResponse(json.dumps(value).encode(), reservation,
                                limit=p.CONTROL_LIMIT, media_type="application/json")

    async def admit(request, reservation):
        nonlocal active
        started = time.monotonic()
        attempt = _Attempt(reservation, ttl)
        if _role_drain is not None:
            _role_drain.attempts += 1
            attempt.graceful_drained = False
        if attempt.custody is not None:
            attempt.custody.clean = False
        active = attempt
        if _confirm_abort_retirement:
            track_settlement(attempt)
        request.state.attempt = attempt
        attempt.handlers.add(asyncio.current_task())
        value = p.unpack(await _body(request, p.ADMISSION_LIMIT), limit=p.ADMISSION_LIMIT)
        fields = {"request", "epoch", "epochs", "rows", "outputs", "contract"}
        if capacity == "decoder":
            fields.add("remaining_seconds")
        if set(value) != fields:
            raise ValueError("FuseFSS admission fields differ")
        request_id = _hex(value["request"])
        if request_id in seen or request_id == "0"*64:
            raise ValueError("FuseFSS session replay")
        seen[request_id] = False  # Burn before source/native work, including failed admission.
        attempt.request_id = request_id
        if capacity == "decoder":
            remaining = value["remaining_seconds"]
            if (type(remaining) not in (int, float) or not 0 < remaining <= timeout_limit(capacity)
                    or not math.isfinite(remaining)):
                raise ValueError("FuseFSS remaining request lifetime differs")
            # The only clamp: charge body reading/validation from admission
            # entry, before any source/native work. Expiry stays fixed thereafter.
            attempt.expires = min(attempt.expires, started + remaining)
        epochs = value["epochs"]
        if (value["epoch"] != epoch or type(epochs) is not dict or set(epochs) != set(p.ROLES)
                or any(_hex(e) == "0"*64 for e in epochs.values())
                or epochs[role] != epoch or len(set(epochs.values())) != 3):
            raise ValueError("FuseFSS role epochs differ")
        rows = _integer(value["rows"], experiment.budget.max_input_tokens, minimum=1)
        outputs = _integer(value["outputs"], min(4, experiment.budget.max_new_tokens), minimum=1)
        if rows+outputs-1 > 16 or type(value["contract"]) is not bytes:
            raise ValueError("FuseFSS request geometry/contract differs")
        attempt.epochs, attempt.contract = epochs, value["contract"]
        def load():
            with source_status_scope(source_status, signal=attempt.signal) as status:
                source_lease = None
                if attempt.cancelled():
                    raise ValueError("FuseFSS source admission retired")
                status.phase("source_contract")
                local_contract = source.runtime_contract(experiment, rows, outputs)
                _check_contract_policy(json.loads(local_contract), policy)
                if (local_contract != attempt.contract or transport_capacity(local_contract) != capacity
                        or transport_material_delivery(local_contract) != delivery):
                    raise ValueError("FuseFSS source runtime contract differs")
                if capacity == "decoder":
                    source_disk = _integer(json.loads(local_contract).get("source_disk_bytes"), 2 * _DECODER_SOURCE_BYTES)
                    source_lease = attempt.reserve_disk(source_disk, native_directory)
                    attempt.source_disk_lease = source_lease
                if attempt.cancelled():
                    raise ValueError("FuseFSS source admission retired")
                attempt.loaded = load_role_source(experiment, expected_pins=source.snapshot_pins,
                    input_rows=rows, outputs=outputs, cancelled=attempt.cancelled, source=source,
                    **status.callbacks)
                if attempt.loaded.contract_bytes != attempt.contract:
                    raise ValueError("FuseFSS loaded source contract differs")
                if source_lease is not None and hasattr(attempt.loaded.native_program, "disk_backing"):
                    # Only the locally imported native owner can establish backing.
                    # Older cores without this API retain the full pending charge.
                    source_lease.bind_backing(attempt.loaded.native_program.disk_backing)
        # Admission's outer timeout bounds the unread body by the configured
        # maximum. Its authenticated, possibly shorter budget must also cover
        # import; the idle expiry timer is installed only after this job drains.
        async with asyncio.timeout(max(0, attempt.expires-time.monotonic())):
            attempt.job = asyncio.create_task(attempt.call_native(load, _cancel=attempt.signal))
            await asyncio.shield(attempt.job)
        attempt.job = None
        if attempt.cancelled():
            raise ValueError("FuseFSS source admission retired")
        attempt.phase = "admitted"
        async def expire():
            # Same fixed deadline, task and lifecycle samples; no renewal or RPC.
            await _sample_progress(attempt)
            await asyncio.sleep(max(0, attempt.expires-time.monotonic()))
            attempt.timer = None
            schedule_retire(attempt)
        attempt.timer = asyncio.create_task(expire())
        return reply({"manifest": attempt.loaded.manifest_bytes}, reservation)

    async def operation(request, reservation):
        attempt = request.state.attempt
        action = request.path_params["action"]
        if action == "cancel":
            if await _body(request, 0):
                raise ValueError("FuseFSS cancel must be empty")
            attempt.retiring = True
            attempt.signal()
            return reply({"retired": True}, reservation)
        if attempt.control_busy:
            raise ValueError("FuseFSS overlapping client control")
        attempt.control_busy = True
        try:
            if attempt.cancelled():
                raise ValueError("FuseFSS attempt expired")
            if action == "bind":
                if attempt.phase != "admitted":
                    raise ValueError("FuseFSS bind is one-use")
                value = p.unpack(await _body(request, p.CONTROL_LIMIT), limit=p.CONTROL_LIMIT)
                if set(value) != {"request_frame"} or type(value["request_frame"]) is not bytes:
                    raise ValueError("FuseFSS native request differs")
                identity = hashlib.sha256(value["request_frame"]).digest()
                if identity in seen_frames:
                    raise ValueError("FuseFSS native request replay")
                seen_frames.add(identity)
                def bind():
                    attempt.native = _native.FssRoleRequest(attempt.loaded.native_program,
                        attempt.contract, value["request_frame"], p.ROLES.index(role),
                        **({"material_window": True} if receive_python else {}))
                    attempt.admission, resources = validate_admission(attempt, attempt.native.metadata())
                    if resources.python_batch_reservation_bytes != role_memory - p.ROLE_MEMORY:
                        raise ValueError("FuseFSS Python batch reservation differs")
                    if resources.python_receive_reservation_bytes != receive_python:
                        raise ValueError("FuseFSS Python receive reservation differs")
                    attempt.transport_resources = resources
                    if role in p.HOLDERS:
                        price = resources.tape
                        # Native role construction is metadata-only; the native
                        # file guard is allocated by run, after these leases.
                        attempt.reserve_disk(resources.guard_disk_bytes, native_directory)
                        attempt.reserve_disk(price.max_file_bytes, tape_directory)
                        attempt.tape = MaterialTape(attempt.request_id, role, records=price.records,
                            packet_bytes=price.packet_bytes, total_packet_bytes=price.total_packet_bytes,
                             capacity=price.capacity, metadata_bytes_per_record=price.metadata_bytes_per_record,
                             metadata_storage=price.metadata_storage,
                             directory=tape_directory,
                             _retain_failed=lambda tape: setattr(attempt, "tape", tape))
                attempt.job = asyncio.create_task(attempt.call_native(bind, _cancel=attempt.signal))
                await asyncio.shield(attempt.job)
                attempt.job = None
                if attempt.cancelled():
                    raise ValueError("FuseFSS bind retired")
                attempt.phase = "bound"
                return reply({"accepted": True}, reservation)
            if action == "input":
                if role not in p.HOLDERS or attempt.phase != "sealed":
                    raise ValueError("FuseFSS input requires a sealed holder tape")
                frame = await _body(request, min(272, attempt.admission["input_frame_bytes"]))
                if not frame:
                    raise ValueError("FuseFSS input frame empty")
                attempt.input, attempt.phase = frame, "ready"
                return reply({"accepted": True}, reservation)
            if await _body(request, 0):
                raise ValueError("FuseFSS action must be empty")
            if action == "prepare":
                if role != "dealer" or attempt.phase != "bound":
                    raise ValueError("FuseFSS prepare is dealer-only and one-use")
                if _confirm_abort_retirement:
                    attempt.confirm_abort = confirm_abort
                attempt.phase = "preparing"
                attempt.job = asyncio.create_task(run(attempt, None))
                await asyncio.shield(attempt.job)
                return reply({"prepared": True}, reservation)
            if action == "start":
                if role not in p.HOLDERS or attempt.phase != "ready":
                    raise ValueError("FuseFSS start requires a sealed tape and input")
                frame, attempt.input = attempt.input, None
                attempt.phase = "running"
                attempt.job = asyncio.create_task(run(attempt, frame))
                return reply({"started": True}, reservation)
            if action == "finish":
                if attempt.job is None or attempt.phase not in {"preparing", "running", "complete"}:
                    raise ValueError("FuseFSS finish requires started execution")
                await asyncio.shield(attempt.job)
                if attempt.phase != "complete" or attempt.mailbox is not None:
                    raise ValueError("FuseFSS execution incomplete")
                storage = {} if attempt.tape is None else attempt.tape.receipt()
                response = reply({"frame": attempt.output, "peer_bytes": attempt.peer_bytes,
                                  "storage": storage}, reservation)
                # Normal offline handoff precedes holder input; holders must
                # stay live. This candidate applies only to abandoned prepare.
                attempt.confirm_abort = None
                attempt.retiring = True
                return response
            raise ValueError("FuseFSS action differs")
        finally:
            attempt.control_busy = False

    async def peer(request, reservation):
        attempt, sender = request.state.attempt, request.state.sender
        action = request.path_params["action"]
        if attempt.peer_busy:
            raise ValueError("FuseFSS overlapping incoming peer")
        attempt.peer_busy = True
        try:
            if attempt.cancelled():
                raise ValueError("FuseFSS peer retired")
            if action in {"material", "material-batch", "seal"}:
                if sender != "dealer" or role not in p.HOLDERS or attempt.phase != "bound":
                    raise ValueError("FuseFSS material is offline only")
                if action == "material-batch":
                    require_batch(attempt)
                limit = p.MATERIAL_BATCH_BYTES if action == "material-batch" else p.FRAME_LIMIT
                raw = await _body(request, limit)
                value = p.unpack(raw, limit=limit)
                body_bytes, raw = len(raw), None
                fields = {"sender", "sender_epoch", "recipient_epoch", "sequence"}
                if action == "material":
                    fields |= {"metadata", "packet"}
                elif action == "material-batch":
                    fields |= {"records", "count"}
                if (set(value) != fields or value["sender"] != sender
                        or value["sender_epoch"] != attempt.epochs[sender]
                        or value["recipient_epoch"] != epoch
                        or type(value["sequence"]) is not int or value["sequence"] != attempt.material_count):
                    raise ValueError("FuseFSS material epoch/sequence differs")
                if action == "material-batch":
                    count = _integer(value["count"], p.MATERIAL_BATCH_RECORDS, minimum=1)
                    if (count > attempt.admission["primitive_requests_per_party"] - attempt.material_count
                            or type(value["records"]) is not bytes
                            or body_bytes - len(value["records"]) > p.MATERIAL_BATCH_ENVELOPE_BYTES):
                        raise ValueError("FuseFSS material batch envelope differs")
                    # The decoded records own their bytes; the packed blob
                    # need not survive metadata validation or the append job.
                    records = p.decode_material_batch(value.pop("records"), count)
                    for metadata, packet in records:
                        meta = callback_meta(attempt, metadata, "material", p.HOLDERS.index(role))
                        if len(packet) > meta["packet_bytes_bound"]:
                            raise ValueError("FuseFSS material packet differs")
                    # No executor job per record, and no partial-batch ACK. A
                    # cancelled/failing append drains before the attempt retires.
                    await attempt.call_native(attempt.tape.append_batch, records, attempt.cancelled,
                                              _cancel=attempt.signal)
                    if attempt.cancelled():
                        raise ValueError("FuseFSS material batch retired")
                    attempt.material_count += count
                elif action == "material":
                    meta = callback_meta(attempt, value["metadata"], "material", p.HOLDERS.index(role))
                    if (attempt.material_count >= attempt.admission["primitive_requests_per_party"]
                            or type(value["packet"]) is not bytes
                            or not 0 < len(value["packet"]) <= meta["packet_bytes_bound"]):
                        raise ValueError("FuseFSS material packet differs")
                    await attempt.call_native(attempt.tape.append, value["metadata"], value["packet"],
                                              _cancel=attempt.signal)
                    attempt.material_count += 1
                else:
                    if attempt.material_count != attempt.admission["primitive_requests_per_party"]:
                        raise ValueError("FuseFSS seal before complete material")
                    await attempt.call_native(attempt.tape.seal, _cancel=attempt.signal)
                    attempt.phase = "sealed"
            else:
                if (sender not in p.HOLDERS or sender == role or role not in p.HOLDERS
                        or attempt.phase not in {"ready", "running"}):
                    raise ValueError("FuseFSS online peer requires sealed input-ready holder")
                # Backpressure BEFORE reading another private body. One waiting
                # headers-only handler is allowed, never a second payload queue.
                await attempt.mail_empty.wait()
                if attempt.cancelled():
                    raise ValueError("FuseFSS mailbox retired")
                value = p.unpack(await _body(request, p.FRAME_LIMIT), limit=p.FRAME_LIMIT)
                if (set(value) != {"sender", "epochs", "sequence", "metadata", "frame"}
                        or value["sender"] != sender or value["epochs"] != attempt.epochs
                        or type(value["sequence"]) is not int or value["sequence"] != attempt.peer_received
                        or attempt.peer_received >= attempt.admission["frames_per_party"]):
                    raise ValueError("FuseFSS peer epoch/sequence differs")
                meta = callback_meta(attempt, value["metadata"], "peer", p.HOLDERS.index(sender))
                if type(value["frame"]) is not bytes or len(value["frame"]) != meta["frame_bytes"]:
                    raise ValueError("FuseFSS peer payload differs")
                attempt.mailbox = value["metadata"], value["frame"]
                attempt.mail_empty.clear()
                attempt.mail_available.set()
                attempt.peer_received += 1
            ack = {"accepted": True, "sequence": value["sequence"]}
            if action == "material-batch":
                ack["count"] = value["count"]
            return reply(ack, reservation)
        finally:
            attempt.peer_busy = False

    async def cancel_observed(request):
        request_id = request.path_params["request_id"]
        if request_id not in seen:
            return Response(status_code=409)
        task = asyncio.current_task()
        handlers.add(task)
        control = None
        try:
            # Cancel must never hold an original handler/reply lease while
            # waiting for that very reservation to settle.
            control = reserve(reserve_incremental_memory(_RETIREMENT_CONTROL_MEMORY))
            try:
                async with asyncio.timeout(ttl):
                    await _body(request, 0)
            except Exception:
                return Response(status_code=400)
            candidate = active
            if candidate is not None and candidate.request_id == request_id:
                try:
                    await retire(candidate)
                    async with asyncio.timeout(max(0, candidate.expires - time.monotonic())):
                        if not await candidate.release_observation.wait():
                            return Response(status_code=500)
                except Exception as error:
                    candidate.clear_failure(error)
                    return Response(status_code=500)
            elif not seen[request_id]:
                return Response(status_code=409)
            return reply({"retired": True}, control)
        finally:
            handlers.discard(task)
            if control is not None:
                control.close()

    def wrapped(function):
        async def endpoint(request):
            nonlocal active
            if closing or (_role_drain is not None and _role_drain.stop_requested):
                return Response(status_code=503)
            action = request.path_params.get("action")
            is_peer = action in {"material", "material-batch", "seal", "peer"}
            sender = next((r for r, key in incoming.items() if authorized(request, key)), None) if is_peer else None
            if (is_peer and sender is None) or (not is_peer and not authorized(request, api_key)):
                return Response(status_code=401)
            if len(handlers) >= 8:
                return Response(status_code=429)
            if _confirm_abort_retirement and function is operation and action == "cancel":
                return await cancel_observed(request)
            attempt = None
            temporary = lease = reservation = None
            task = asyncio.current_task()
            handlers.add(task)
            admission_owned = False
            response = None
            operation_failed = False
            frame_cleanup_failed = False
            try:
                # Idempotent client retirement also joins cleanup already started
                # by a failing callback/TTL. Never register that joiner among the
                # handlers which cleanup must itself join.
                if function is operation and action == "cancel":
                    candidate = active
                    request_id = request.path_params["request_id"]
                    if candidate is None or candidate.request_id != request_id or candidate.retiring:
                        if request_id not in seen:
                            return Response(status_code=409)
                        if (candidate is not None and candidate.request_id == request_id
                                and candidate.reservation is not None and candidate.phase != "closed"):
                            reservation = candidate.reservation
                        else:
                            temporary = reservation = reserve(reserve_incremental_memory(role_memory))
                        lease = reservation.lease()
                        # Acquire the exported-body lease before cleanup can close
                        # its root; an existing handler lease cannot mint a new
                        # response lease after that root retires.
                        response = reply({"retired": True}, reservation)
                        await _body(request, 0)
                        if candidate is not None and candidate.request_id == request_id:
                            await retire(candidate)
                        return response
                if function is admit:
                    if admission_lock.locked() or active is not None or len(seen) >= min(64, experiment.budget.requests):
                        return Response(status_code=409)
                    await admission_lock.acquire()
                    admission_owned = True
                    manager = reserve_incremental_memory(role_memory)
                    observed = role in p.HOLDERS or _confirm_abort_retirement or _role_drain is not None
                    if observed and isinstance(manager, _MemoryReservation):
                        manager = _AttemptCustody(manager, settle_disk=_confirm_abort_retirement)
                    elif _confirm_abort_retirement or _role_drain is not None:
                        if _role_drain is not None:
                            _role_drain.failed = True
                        raise _RetirementFailed("FuseFSS abort retirement requires attempt custody")
                    reservation = reserve(manager, observed=observed)
                elif function in (manifest, metrics):
                    if active is not None and not active.retiring:
                        reservation = active.reservation
                    else:
                        temporary = reservation = reserve(reserve_incremental_memory(role_memory))
                else:
                    attempt = active
                    if (attempt is None or attempt.retiring
                            or attempt.request_id != request.path_params["request_id"]):
                        return Response(status_code=409)
                    request.state.attempt = attempt
                    request.state.sender = sender
                    reservation = attempt.reservation
                    attempt.handlers.add(task)
                lease = reservation.lease()
                remaining = ttl if attempt is None else max(0, attempt.expires-time.monotonic())
                async with asyncio.timeout(remaining):
                    response = await (peer(request, reservation) if is_peer else function(request, reservation))
                return response
            except BaseException as error:
                operation_failed = True
                attempt = getattr(request.state, "attempt", attempt)
                if attempt is not None:
                    attempt.retiring = True
                    attempt.signal()
                if reservation is not None and reservation.release_observation is not None:
                    frame_cleanup_failed = not reservation.clear_failure(error, p.clear_failure_frames)
                else:
                    p.clear_failure_frames(error)
                if response is not None and hasattr(response, "close"):
                    with suppress(BaseException):  # Preserve the operation failure.
                        response.close()
                if frame_cleanup_failed or not isinstance(error, Exception):
                    raise
                if function is metrics:
                    # Authenticated public diagnostics only. Keep the empty body,
                    # status and reservation/retirement guards; never export an
                    # arbitrary exception message or its private cause.
                    code = "FSS_METRICS_FAILED"
                    if (isinstance(error, NetworkError) and len(error.args) == 1
                            and type(error.args[0]) is str
                            and error.args[0] in _METRICS_MEMORY_ERRORS):
                        code = error.args[0]
                    return Response(status_code=400, headers={"x-pllm-error-code": code})
                return Response(status_code=400)
            finally:
                attempt = getattr(request.state, "attempt", attempt)
                handlers.discard(task)
                if attempt is not None:
                    attempt.handlers.discard(task)
                if admission_owned:
                    admission_lock.release()
                # Remove this handler before retirement joins handlers/native.
                # Keep its lease until retirement has cleared captured payloads.
                observed = reservation is not None and reservation.release_observation is not None
                try:
                    try:
                        if attempt is not None and attempt.retiring and attempt.close_task is None:
                            await retire(attempt)
                        elif function is admit and attempt is None and reservation is not None:
                            reservation.close()
                    except BaseException as error:
                        if observed:
                            reservation.clear_failure(error, p.clear_failure_frames)
                        if not (frame_cleanup_failed or (operation_failed and isinstance(error, _RetirementFailed))):
                            operation_failed = True
                            raise
                    finally:
                        try:
                            if lease is not None:
                                lease.close()
                            if temporary is not None:
                                temporary.close()
                        except BaseException as error:
                            if _role_drain is not None:
                                _role_drain.failed = True
                            if not operation_failed:
                                raise
                            if observed:
                                reservation.clear_failure(error, p.clear_failure_frames)
                            else:
                                p.clear_failure_frames(error)
                except BaseException:
                    if isinstance(response, _PayloadResponse):
                        with suppress(BaseException):
                            response.close()
                    raise
        return endpoint

    async def retire_material(request):
        # This control never borrows the original attempt lease: its response
        # must be created only after that lease can no longer be acquired.
        key = incoming["dealer"]
        if not authorized(request, key):
            return Response(status_code=401)
        if closing or (_role_drain is not None and _role_drain.stop_requested) or len(handlers) >= 8:
            return Response(status_code=503)
        candidate = active
        request_id = request.path_params["request_id"]
        if (candidate is None or candidate.request_id != request_id or candidate.epochs is None
                or candidate.phase not in {"bound", "sealed"}
                or candidate.retirement_claimed or time.monotonic() >= candidate.expires):
            return Response(status_code=409)
        expires = candidate.expires
        task = asyncio.current_task()
        handlers.add(task)
        control = None
        try:
            control = reserve(reserve_incremental_memory(_RETIREMENT_CONTROL_MEMORY))
            async with asyncio.timeout(max(0, expires - time.monotonic())):
                value = p.unpack(await _body(request, _RETIREMENT_LIMIT), limit=_RETIREMENT_LIMIT)
                identity = _retirement_identity(request_id, role, candidate.epochs, _hex(value["challenge"]))
                if (active is not candidate or candidate.phase not in {"bound", "sealed"}
                        or candidate.retirement_claimed or value != identity):
                    return Response(status_code=409)
                candidate.retirement_claimed = True
                observation = candidate.release_observation
                if candidate.close_task is None:
                    schedule_retire(candidate)
                candidate = None
                if not await observation.wait() or time.monotonic() >= expires:
                    return Response(status_code=409)
                return reply(_retirement_ack(key, identity), control, limit=_RETIREMENT_LIMIT)
        except Exception:
            return Response(status_code=400)
        finally:
            handlers.discard(task)
            if control is not None:
                control.close()

    @asynccontextmanager
    async def lifespan(app):
        nonlocal closing
        try:
            yield
        finally:
            closing = True
            try:
                if active is not None:
                    await retire(active)
            finally:
                # Observed payload failures are fenced inside each endpoint or
                # the attempt join; the app-level sets don't own their payloads.
                tasks = tuple(handlers)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.gather(*tuple(retirements), return_exceptions=True)
            if _role_drain is not None:
                # Allow release Future callbacks queued by the final lease to run.
                await asyncio.sleep(0)
                _role_drain.finish()

    async def healthz(request):
        return JSONResponse({"status": "healthy", "role": role})

    def retirement_observer(request_id):
        """Capture a local wait callable while the exact holder attempt is active.

        True proves local settlement; False means failed/unknown. Neither says
        whether a reply reached a peer. A caller timeout leaves observation intact.
        """
        candidate = active
        observation = candidate.release_observation if candidate is not None else None
        if (role in p.HOLDERS and observation is not None and observation._on_loop()
                and candidate.request_id is not None and candidate.request_id == request_id):
            return observation.wait
        return None

    routes = [
        Route("/healthz", healthz),
        Route("/v1/fss/manifest", wrapped(manifest), methods=["GET"]),
        Route("/v1/fss/metrics", wrapped(metrics), methods=["GET"]),
        Route("/v1/fss/admit", wrapped(admit), methods=["POST"]),
    ]
    if _confirm_abort_retirement and role in p.HOLDERS:
        routes.append(Route("/v1/fss/{request_id}/retire-material", retire_material, methods=["POST"]))
    routes.append(Route("/v1/fss/{request_id}/{action}", wrapped(operation), methods=["POST"]))
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.retirement_observer = retirement_observer
    return app


def _run_local_graceful(app, channel, drain, **options):
    import uvicorn

    class Server(uvicorn.Server):
        stopped_locally = False
        signalled = False

        def handle_exit(self, sig, frame):
            self.signalled = True
            super().handle_exit(sig, frame)

        async def serve(self, sockets=None):
            async def listen():
                try:
                    await channel.wait_for_stop(1.0)
                except (OSError, RuntimeError):
                    return  # Supervisor owns signal fallback.
                self.stopped_locally = True
                drain.stop_requested = True
                self.should_exit = True

            listener = asyncio.create_task(listen())
            try:
                await super().serve(sockets)
            finally:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)

    # Keep Uvicorn's task drain unbounded internally; the existing supervisor
    # deadline owns escalation, so a timed-out ASGI drain cannot report success.
    server = Server(uvicorn.Config(app, lifespan="on", timeout_graceful_shutdown=None, **options))
    server.run()
    if (server.stopped_locally and server.started and not server.signalled and not server.force_exit
            and drain.lifespan_complete and not drain.failed and server.lifespan.shutdown_event.is_set()
            and not server.lifespan.shutdown_failed and not server.lifespan.error_occurred):
        channel.acknowledge_drain(time.monotonic() + 1.0)


def main():
    """Credentials are environment-only; local IP binding, no proxy/header trust."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=p.ROLES, default=os.environ.get("PLLM_FSS_ROLE"))
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if args.role not in p.ROLES or not 1 <= args.port <= 65535:
        parser.error("valid role and port required")
    experiment = Experiment.from_spec(json.loads(os.environ["PLLM_ROLE_EXPERIMENT_JSON"]))
    capacity = _policy(experiment).capacity
    status = StatusWriter.from_environment()
    from ._local_role_stop import ENV, LocalRoleStopChild

    channel = drain = None
    try:
        control = os.environ.pop(ENV, None)
        if control is not None:
            if not 34 <= len(control) <= 43:
                raise ValueError("invalid local role stop launch metadata")
            fd, binding = control.split(":", 1)
            channel = LocalRoleStopChild.adopt(int(fd), bytes.fromhex(binding))
            drain = _RoleDrain()
        app = create_fss_worker_app(experiment, args.role, os.environ["PLLM_FSS_API_KEY"],
            peer_connections=json.loads(os.environ["PLLM_FSS_PEERS_JSON"]),
            peer_credentials=json.loads(os.environ["PLLM_FSS_PEER_CREDENTIALS_JSON"]),
            source_pins=json.loads(os.environ["PLLM_FSS_SOURCE_PINS_JSON"])
                if "PLLM_FSS_SOURCE_PINS_JSON" in os.environ else None,
            ttl=timeout_limit(capacity) if capacity == "decoder" else 300,
            source_status=status, **({"_role_drain": drain} if drain is not None else {}))
        options = dict(host="127.0.0.1", port=args.port, access_log=False, log_level="warning",
                       limit_concurrency=8, h11_max_incomplete_event_size=16 << 10,
                       timeout_keep_alive=5, proxy_headers=False)
        if channel is None:
            import uvicorn
            uvicorn.run(app, **options)
        else:
            _run_local_graceful(app, channel, drain, **options)
    finally:
        if channel is not None:
            channel.close()
        if status is not None:
            status.close()


if __name__ == "__main__":
    main()
