"""Client-owned two-party boundary sessions, logits and exact reconstruction."""

from __future__ import annotations

import hashlib
import ipaddress
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx
import numpy as np

from .http_response import owned_response
from .planned_client import (
    _WorkerOutcome, _capture_worker, _owned_outcome_snapshot, _resolve_owned,
    _settle_owned,
)
from .private_boundary_head_codec import HeadOutputCodec
from .private_boundary_protocol import (
    BoundaryAdmission, BoundaryDescriptor, BoundaryError, MAX_BODY_BYTES,
    MAX_CONTROL_BYTES, ROLES, SCHEMA, canonical, context_bytes,
    contextual_lookup_digest, integer, object_fields, pack_frame, parse_control,
    unpack_frame,
)
from .quantization import dequantize_matmul, quantize_activation_per_row


def _origin(value: str) -> tuple:
    url = urlsplit(value)
    try:
        loopback = ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        loopback = url.hostname == "localhost"
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment or url.path not in ("", "/")
            or (url.scheme == "http" and not loopback)):
        raise BoundaryError("boundary URL requires HTTPS outside loopback and a bare origin")
    return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)


class PrivateBoundaryTransport:
    """Explicitly opened response-owned boundary, separate from prepared body.

    HTTP clients passed by callers remain caller-owned. URL arguments allocate
    owned clients. No token IDs, activation scales, clear activations or full
    reconstructed logits appear in worker requests. Version one is bias-free.
    """

    def __init__(
        self, *, worker_a: httpx.Client | str, worker_b: httpx.Client | str,
        api_key_a: str, api_key_b: str, descriptor: BoundaryDescriptor,
        head_scales: np.ndarray, bias: np.ndarray | None = None, timeout: float = 30.0,
        head_certificate: dict | None = None,
    ):
        # Legacy construction cannot establish a durable caller root before a
        # failing constructor returns. New callers must root _allocate_owner()
        # before invoking _construct_owned(). No external/global root is assumed.
        self._init_inert()
        outcome = self._construct_owned(worker_a=worker_a, worker_b=worker_b,
            api_key_a=api_key_a, api_key_b=api_key_b, descriptor=descriptor,
            head_scales=head_scales, bias=bias, timeout=timeout,
            head_certificate=head_certificate)
        outcome.value = None
        _resolve_owned(outcome)

    @classmethod
    def _allocate_owner(cls):
        owner = cls.__new__(cls)
        owner._init_inert()
        return owner

    def _init_inert(self):
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._finish_lock = threading.Lock()
        self._clients = [None, None]
        self._owned = (False, False)
        self._head_codec = None
        self._state = "new"
        self._retired = self._completed = False
        self._attempted = set()
        self._session = self._admission = None
        self._epoch = 0
        self._construction_started = self._construction_ready = False
        self._active_call_depth = 0
        self._cleanup_active = False
        self._pending_action = None
        self._close_requested = False
        self._finish_roles = None
        self._terminal_ack = [False, False]
        self._terminal_action = [None, None]
        self._client_close_ack = [False, False]
        self._codec_release_ack = True  # No codec has been acquired yet.
        self._client_acquisition_unknown = [False, False]
        self._codec_acquisition_unknown = False
        self._native_acquisition_unknown = False
        self._cleanup_outcomes = []
        self._private_cleanup_pending = []

    @property
    def cleanup_outcomes(self):
        """Immutable shared views of private full carriers at snapshot time."""
        with self._state_lock:
            return tuple(_owned_outcome_snapshot(outcome) for outcome in self._cleanup_outcomes)

    def _cleanup_carriers(self):
        """Private full history for settlement; release lock before callbacks."""
        with self._state_lock:
            return tuple(self._cleanup_outcomes)

    def _remember(self, outcome):
        with self._state_lock:
            self._cleanup_outcomes.append(outcome)
        return outcome

    def _resolve_cleanup(self, outcome, *, secondary=()):
        settled = self._remember(_settle_owned(outcome, secondary=secondary))
        return _resolve_owned(settled)

    def _construct_owned(self, *, worker_a, worker_b, api_key_a, api_key_b,
                         descriptor, head_scales, bias=None, timeout=30.0,
                         head_certificate=None):
        """Return full carrier with value=self even on construction failure.

        Integration pending outside this file: durably root the inert owner
        before calling, retain the returned owner, then detach value before
        forwarding a failure carrier to generic carrier consumers. Constructors
        that acquire internally and raise before returning remain unqualified.
        """
        # Root the partial owner in the returned carrier BEFORE validation,
        # acquisition, or settlement. Caller rooting before this call is still
        # required; legacy __init__ does not provide that integration proof.
        outcome = _WorkerOutcome(value=self)
        with self._lock:
            if self._construction_started or self._state != "new":
                failed = _WorkerOutcome(error=BoundaryError("boundary construction is single-use"))
            else:
                self._construction_started = True
                with self._state_lock:
                    self._active_call_depth += 1
                try:
                    failed = _capture_worker(lambda: self._initialize(worker_a=worker_a,
                        worker_b=worker_b, api_key_a=api_key_a, api_key_b=api_key_b,
                        descriptor=descriptor, head_scales=head_scales, bias=bias,
                        timeout=timeout, head_certificate=head_certificate))
                finally:
                    with self._state_lock:
                        self._active_call_depth -= 1
                with self._state_lock:
                    cancelled = self._state != "new"
                if failed.error is None and cancelled:
                    failed = _WorkerOutcome(error=BoundaryError("boundary construction cancelled"))
                self._construction_ready = failed.error is None
                if failed.error is not None:
                    self._remember(failed)
                    cleanup = _capture_worker(lambda: self.close())
                    self._remember(cleanup)
                    failed = _settle_owned(failed, secondary=(cleanup,))
            outcome.error, outcome._ledger = failed.error, failed._ledger
        return outcome

    def _initialize(self, *, worker_a, worker_b, api_key_a, api_key_b,
                    descriptor, head_scales, bias, timeout, head_certificate):
        if type(descriptor) is not BoundaryDescriptor:
            raise BoundaryError("boundary requires an immutable descriptor")
        if any(type(k) is not str or not 16 <= len(k) <= 512 or not k.isascii()
               or any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in k)
               for k in (api_key_a, api_key_b)) or api_key_a == api_key_b:
            raise BoundaryError("boundary credentials must be distinct")
        if bias is not None:
            raise BoundaryError("boundary v1 requires a bias-free head")
        if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not np.isfinite(timeout) or timeout <= 0:
            raise BoundaryError("invalid boundary timeout")
        scales = np.asarray(head_scales)
        if scales.dtype != np.float32 or scales.shape != (descriptor.vocabulary,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise BoundaryError("invalid public head scales")
        raw_scales = scales.astype("<f4", copy=False).tobytes()
        if hashlib.sha256(raw_scales).hexdigest() != descriptor.head_scales_digest:
            raise BoundaryError("public head scales commitment differs")
        arguments = (worker_a, worker_b)
        if any(type(c) not in (httpx.Client, str) for c in arguments) or worker_a is worker_b:
            raise BoundaryError("boundary requires distinct clients/origins")
        origins = [_origin(str(c.base_url) if type(c) is httpx.Client else c) for c in arguments]
        if origins[0] == origins[1]:
            raise BoundaryError("boundary requires distinct origins")
        self.descriptor = descriptor
        if descriptor.head_output_encoding != "u32":
            self._codec_acquisition_unknown = True
            self._head_codec = HeadOutputCodec(descriptor, certificate=head_certificate)
            self._codec_acquisition_unknown = False
            self._codec_release_ack = False
        if descriptor.head_output_encoding == "u32" and head_certificate is not None:
            raise BoundaryError("unexpected head certificate")
        self._scales = np.frombuffer(raw_scales, "<f4")  # immutable private copy
        self._owned = tuple(type(c) is str for c in arguments)
        for index, argument in enumerate(arguments):
            # A constructor that acquires then raises before returning remains
            # unknown: this owner can retain only clients actually returned.
            if type(argument) is httpx.Client:
                self._clients[index] = argument
            else:
                self._client_acquisition_unknown[index] = True
                self._clients[index] = httpx.Client(base_url=argument, timeout=timeout)
                self._client_acquisition_unknown[index] = False
        self._keys = (api_key_a, api_key_b)
        self._credential_digests = {role: hashlib.sha256(key.encode()).hexdigest()
                                    for role, key in zip(ROLES, self._keys, strict=True)}
        self._timeout = timeout
        self._sequence = 0
        self._lookup_rows = self._heads = 0
        self._lookup_digest = None
        self._bodies = {role: {f"{phase}_{direction}_bytes": 0
                              for phase in ("setup", "online", "teardown")
                              for direction in ("upload", "download")} for role in ROLES}
        self._coverage_complete = True
        self._diagnostics = {op: {"calls": 0, "rows": 0, "upload_bytes": 0, "download_bytes": 0}
                             for op in ("lookup", "head")}
        self._head_frame_counts = {role: {key: 0 for key in (
            "replies", "outer_body_bytes", "subframe_bytes", "header_bytes", "payload_bytes")}
            for role in ROLES}
        self._head_layout = None

    @contextmanager
    def _operation(self):
        with self._lock:
            with self._state_lock:
                self._active_call_depth += 1
            primary = _WorkerOutcome()
            try:
                yield
            except BaseException as error:
                primary = self._remember(_WorkerOutcome(error=error))
            finally:
                with self._state_lock:
                    self._active_call_depth -= 1
                    drain = self._active_call_depth == 0 and self._pending_action is not None
                cleanup = _capture_worker(lambda: self._drain_finish()) if drain else _WorkerOutcome()
                if primary.error is not None or cleanup.error is not None:
                    self._resolve_cleanup(primary, secondary=(*self._cleanup_carriers(), cleanup))

    @property
    def session_id(self) -> str | None:
        """Shared opaque client session, assigned only by explicit open()."""
        with self._state_lock:
            return self._session

    @property
    def admission(self) -> BoundaryAdmission | None:
        with self._state_lock:
            return self._admission

    @property
    def role_link_bodies(self) -> dict[str, dict[str, int]]:
        with self._state_lock:
            return {role: dict(values) for role, values in self._bodies.items()}

    @property
    def body_coverage_complete(self) -> bool:
        with self._state_lock:
            return self._coverage_complete

    @property
    def operation_counters(self) -> dict[str, dict[str, int]]:
        with self._state_lock:
            return {op: dict(values) for op, values in self._diagnostics.items()}

    @property
    def head_output_accounting(self):
        """Snapshot public source/layout and actually received head-frame lengths.

        Layout construction is lazy: the response evidence audit pays for it.
        Counters include accepted outer envelopes; codec validation and complete
        state parity are separate acceptance gates. No share bytes are retained.
        """
        from copy import deepcopy
        with self._lock, self._state_lock:
            if self._head_layout is None:
                if self._head_codec is not None:
                    self._head_layout = self._head_codec.public_layout()
                elif self.descriptor.head_output_encoding == "u32":
                    vocabulary = self.descriptor.vocabulary
                    self._head_layout = {
                        "widths_digest": hashlib.sha256(bytes([32]) * vocabulary).hexdigest(),
                        "width_counts": {"32": vocabulary}, "total_bits": 32 * vocabulary,
                        "payload_bytes_per_role": 4 * vocabulary, "subframe_header_bytes": 0,
                        "certificate": None,
                    }
                else:
                    raise BoundaryError("head evidence requires a live layout owner")
            return {"schema": "pllm.private_boundary_head_accounting.v1",
                "descriptor": self.descriptor.to_dict(), "descriptor_digest": self.descriptor.digest,
                "layout": deepcopy(self._head_layout),
                "roles": {role: dict(values) for role, values in self._head_frame_counts.items()}}

    @contextmanager
    def _response_scope(self, manager):
        # Do not let one context's failing exit replace the body failure or
        # prevent the other context from receiving its own exit attempt.
        entered = _capture_worker(lambda: manager.__enter__())
        if entered.error is not None:
            self._remember(entered)
            self._resolve_cleanup(entered)
        response = entered.value
        acquired_owner = _capture_worker(lambda: owned_response(response))
        owner = acquired_owner.value
        acquired = (acquired_owner if acquired_owner.error is not None else
                    _capture_worker(lambda: owner.__enter__()))
        primary = acquired
        if acquired.error is None:
            primary = _WorkerOutcome()
            try:
                yield response
            except BaseException as error:
                primary = _WorkerOutcome(error=error)
        # Persist the original full carrier before either exit LOOKUP, not just
        # before invocation. One failing lookup must not skip its sibling exit.
        self._remember(primary)
        error = primary.error
        args = (type(error), error, error.__traceback__) if error is not None else (None, None, None)
        outcomes = []
        if acquired.error is None:
            outcomes.append(self._remember(_capture_worker(lambda: owner.__exit__(*args))))
        outcomes.append(self._remember(_capture_worker(lambda: manager.__exit__(*args))))
        if primary.error is not None or any(outcome.error is not None for outcome in outcomes):
            self._resolve_cleanup(primary, secondary=outcomes)

    def _post(self, index, path, payload, phase, *, limit, operation=None, accept=None):
        role = ROLES[index]
        with self._state_lock:
            self._bodies[role][phase + "_upload_bytes"] += len(payload)
            if operation is not None:
                self._diagnostics[operation]["upload_bytes"] += len(payload)
        size = 0
        chunks = []
        try:
            with self._response_scope(self._clients[index].stream("POST", path, content=payload, timeout=self._timeout,
                    follow_redirects=False,
                    headers={"authorization": "Bearer " + self._keys[index],
                             "accept-encoding": "identity", "content-type": "application/octet-stream"})) as response:
                if response.history or response.headers.get("content-encoding", "identity") != "identity":
                    raise BoundaryError("boundary redirects/compressed replies are not admitted")
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    with self._state_lock:
                        self._bodies[role][phase + "_download_bytes"] += len(chunk)
                        if operation is not None:
                            self._diagnostics[operation]["download_bytes"] += len(chunk)
                    if size > limit:
                        raise BoundaryError("boundary response exceeds limit")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                if accept is not None:
                    accept(response.status_code, raw)
                return response.status_code, raw
        except BaseException:
            # Attempted uploads and observed partial chunks stay charged. Delivery
            # and unobserved tails are unknown, never promoted to a complete ledger.
            with self._state_lock:
                self._coverage_complete = False
            raise

    def open(self, admission: BoundaryAdmission, *, epoch: int = 0) -> PrivateBoundaryTransport:
        """Open both sessions; rollback both attempted roles on any partial failure."""
        if type(admission) is not BoundaryAdmission:
            raise BoundaryError("boundary requires an immutable admission")
        integer(epoch, 0, (1 << 32) - 1, "epoch")
        if admission.descriptor_digest != self.descriptor.digest:
            raise BoundaryError("admission descriptor differs")
        with self._operation():
            with self._state_lock:
                if self._state != "new" or not self._construction_ready:
                    raise BoundaryError("boundary session cannot reopen")
                self._state = "opening"
                self._admission, self._epoch = admission, epoch
                self._session = secrets.token_hex(16)
            try:
                context = context_bytes(self.descriptor, admission, self._session, epoch)
                self._lookup_digest = contextual_lookup_digest(self.descriptor, context)
                for index, role in enumerate(ROLES):
                    with self._state_lock:
                        if self._state != "opening":
                            raise BoundaryError("boundary admission cancelled")
                        self._attempted.add(index)
                    status, raw = self._post(index, "/v1/private-boundary/sessions", canonical({
                        "schema": SCHEMA + ".open", "role": role, "session": self._session,
                        "epoch": epoch, "admission": admission.to_dict(),
                        "credential_digests": dict(self._credential_digests),
                    }), "setup", limit=MAX_CONTROL_BYTES)
                    expected = {"schema": SCHEMA + ".opened", "role": role, "session": self._session,
                                "epoch": epoch, "admission": admission.to_dict(),
                                "credential_digests": dict(self._credential_digests),
                                "lookup_digest": self._lookup_digest.hex()}
                    if status != 200 or canonical(parse_control(raw)) != canonical(expected):
                        raise BoundaryError("boundary worker admission differs")
                with self._state_lock:
                    if self._state != "opening":
                        raise BoundaryError("boundary admission cancelled")
                    self._state = "active"
                return self
            except BaseException as error:
                primary = self._remember(_WorkerOutcome(error=error))
                cleanup = self._remember(_capture_worker(lambda: self.abort()))
                self._resolve_cleanup(primary, secondary=(cleanup,))

    def _active(self):
        with self._state_lock:
            if self._state != "active":
                raise BoundaryError("boundary session is not active")

    def _exchange(self, operation, frames_a, frames_b):
        self._active()
        sequence = self._sequence
        self._sequence += 1
        with self._state_lock:
            self._diagnostics[operation]["calls"] += 1
            self._diagnostics[operation]["rows"] += len(frames_a)

        def exchange_one(index, frames):
            payload = pack_frame(role=ROLES[index], paired_session=self._session, epoch=self._epoch,
                                 sequence=sequence, operation=operation, frames=frames)
            status, raw = self._post(index, f"/v1/private-boundary/sessions/{self._session}/execute",
                                     payload, "online", limit=MAX_BODY_BYTES, operation=operation)
            if status != 200:
                raise BoundaryError("boundary worker refused operation")
            row = unpack_frame(raw, response=True)
            if (row["role"] != ROLES[index] or row["session"] != self._session
                    or row["epoch"] != self._epoch or row["sequence"] != sequence
                    or row["operation"] != operation or len(row["frames"]) != len(frames)):
                raise BoundaryError("boundary reply ownership differs")
            if operation == "head":
                from .private_boundary_head_codec import HEADER
                subframes = sum(len(frame) for frame in row["frames"])
                headers = 0 if self._head_codec is None else HEADER.size * len(row["frames"])
                if subframes < headers:
                    raise BoundaryError("boundary head reply is shorter than its codec header")
                with self._state_lock:
                    counts = self._head_frame_counts[ROLES[index]]
                    counts["replies"] += len(row["frames"])
                    counts["outer_body_bytes"] += len(raw)
                    counts["subframe_bytes"] += subframes
                    counts["header_bytes"] += headers
                    counts["payload_bytes"] += subframes - headers
            return row["frames"]

        if operation == "head" and self.descriptor.head_dispatch == "parallel":
            # One admitted current-step pair, never speculative work. The caller
            # holds _lock until both futures drain, including submission failure,
            # malformed replies and BaseException. Consequently abort/close cannot
            # retire sessions or close owned clients beneath a pending request.
            # Per-pair ownership also leaves no idle executor after an exchange.
            owner = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pllm-boundary-head")
            pending, outcomes, replies = [], [], []
            try:
                for index, frames in enumerate((frames_a, frames_b)):
                    submitted = _capture_worker(lambda: owner.submit(_capture_worker, exchange_one, index, frames))
                    if submitted.error is not None:
                        outcomes.append(self._remember(submitted))
                        break
                    pending.append(submitted.value)
                for future in pending:
                    captured = _capture_worker(lambda: future.result())
                    outcome = captured if captured.error is not None else captured.value
                    outcomes.append(self._remember(outcome) if outcome.error is not None else outcome)
                    replies.append(outcome.value)
            finally:
                outcomes.append(self._remember(_capture_worker(lambda: owner.shutdown(wait=True))))
            failed = next((outcome for outcome in outcomes if outcome.error is not None), None)
            if failed is not None:
                self._resolve_cleanup(failed, secondary=outcomes)
        else:
            replies = []
            for index, frames in enumerate((frames_a, frames_b)):
                self._active()
                replies.append(exchange_one(index, frames))
        self._active()  # Cancellation during a blocking exchange cannot deliver.
        return replies

    def token_lookup(self, ids) -> np.ndarray:
        from pllm import _native

        with self._operation():
            try:
                self._active()
                indices = np.asarray(ids)
                if indices.ndim != 1 or indices.dtype.kind not in ("i", "u") or not len(indices):
                    raise BoundaryError("invalid token lookup indices")
                if np.any(indices < 0) or np.any(indices >= self.descriptor.vocabulary):
                    raise BoundaryError("token ID outside vocabulary")
                if self._lookup_rows + len(indices) > self._admission.lookup_rows:
                    raise BoundaryError("boundary lookup budget exhausted")
                self._lookup_rows += len(indices)
                result = np.empty((len(indices), self.descriptor.hidden), np.float32)
                for start in range(0, len(indices), 64):
                    queries = []
                    try:
                        for index in indices[start:start + 64]:
                            self._native_acquisition_unknown = True
                            queries.append(_native.private_page_issue(self._lookup_digest,
                                self.descriptor.vocabulary, self.descriptor.record_bytes, int(index), leaf_bits=128))
                            self._native_acquisition_unknown = False
                        replies = self._exchange("lookup", [q[0] for q in queries], [q[1] for q in queries])
                        for offset, query in enumerate(queries):
                            raw = query[2].decode(replies[0][offset], replies[1][offset])
                            if len(raw) != self.descriptor.record_bytes:
                                raise BoundaryError("lookup record width differs")
                            scale = np.frombuffer(raw, "<f4", count=1, offset=self.descriptor.hidden)[0]
                            if not np.isfinite(scale) or scale <= 0 or scale.tobytes() != self._scales[int(indices[start + offset])].tobytes():
                                raise BoundaryError("lookup record scale differs")
                            # Preserve tied local_token_lookup float32 operation ordering.
                            result[start + offset] = np.frombuffer(raw, np.int8, count=self.descriptor.hidden).astype(np.float32) * scale
                    finally:
                        self._cleanup_calls([lambda query=query: query[2].cancel()
                                             for query in queries])
                self._active()
                return result
            except BaseException as error:
                primary = self._remember(_WorkerOutcome(error=error))
                cleanup = self._remember(_capture_worker(lambda: self.abort()))
                self._resolve_cleanup(primary, secondary=(cleanup,))

    def linear(self, stage_id: str, x: np.ndarray) -> np.ndarray:
        with self._operation():
            left = right = None
            try:
                self._active()
                value = np.asarray(x)
                if (stage_id != self.descriptor.head_stage_id or value.dtype != np.float32
                        or value.ndim not in (1, 2, 3) or value.shape[-1] != self.descriptor.hidden
                        or value.size != self.descriptor.hidden or not np.all(np.isfinite(value))):
                    raise BoundaryError("boundary head requires one finite float32 row")
                if self._heads >= self._admission.head_calls:
                    raise BoundaryError("boundary head budget exhausted")
                self._heads += 1
                quantized = quantize_activation_per_row(value, bits=self.descriptor.activation_bits)
                clear = quantized.values.astype(np.int64) % (1 << 32)
                right = np.frombuffer(bytearray(secrets.token_bytes(self.descriptor.hidden * 4)), "<u4").reshape(1, -1)
                left = np.asarray((clear - right.astype(np.int64)) % (1 << 32), dtype="<u4")
                sequence = self._sequence
                replies = self._exchange("head", [left.tobytes()], [right.tobytes()])
                if self._head_codec is not None:
                    centered = self._head_codec.decode(replies[0][0], replies[1][0],
                        admission=self._admission, paired_session=self._session,
                        epoch=self._epoch, sequence=sequence)
                else:
                    if any(len(r[0]) != self.descriptor.vocabulary * 4 for r in replies):
                        raise BoundaryError("boundary head reply width differs")
                    a, b = (np.frombuffer(r[0], "<u4").astype(np.int64).reshape(1, -1) for r in replies)
                    combined = (a + b) % (1 << 32)
                    centered = np.where(combined >= 1 << 31, combined - (1 << 32), combined)
                if np.any(np.abs(centered) > self.descriptor.signed_output_bound):
                    raise BoundaryError("boundary head exceeds signed output bound")
                result = dequantize_matmul(centered, quantized.scales, self._scales,
                                          output_shape=quantized.original_shape[:-1] + (self.descriptor.vocabulary,))
                if not np.all(np.isfinite(result)):
                    raise BoundaryError("boundary head produced nonfinite logits")
                self._active()
                return np.ascontiguousarray(result, dtype=np.float32)
            except BaseException as error:
                primary = self._remember(_WorkerOutcome(error=error))
                cleanup = self._remember(_capture_worker(lambda: self.abort()))
                self._resolve_cleanup(primary, secondary=(cleanup,))
            finally:
                self._cleanup_calls([lambda share=share: share.fill(0)
                                     for share in (left, right) if share is not None])

    def _cleanup_calls(self, callbacks):
        # Called from finally: retain the operation's primary as well as every
        # independent private cleanup failure, including control-flow exceptions.
        import sys
        primary = self._remember(_WorkerOutcome(error=sys.exception()))
        outcomes = []
        # Each closure roots its resource AND operation before attribute lookup.
        # Root every independent stage before invoking the first one.
        self._private_cleanup_pending.extend(callbacks)
        for callback in callbacks:
            # Only failed stages remain eligible for retry.
            outcome = self._remember(_capture_worker(callback))
            outcomes.append(outcome)
            if outcome.error is None:
                self._private_cleanup_pending.remove(callback)
        if any(outcome.error is not None for outcome in outcomes):
            # Pending intent only while this private scope is active. Capture
            # abort lookup too, without replacing the already durable primary.
            outcomes.append(self._remember(_capture_worker(lambda: self.abort())))
            self._resolve_cleanup(primary, secondary=outcomes)

    def _finish(self, action):
        with self._state_lock:
            if action == "complete":
                if self._completed:
                    return
                if self._state != "active" or self._active_call_depth or self._cleanup_active:
                    raise BoundaryError("boundary completion requires an active session")
            self._state = "closed"  # Signal cancellation before draining active call.
            self._pending_action = action
            # The lock owner may be awaiting this foreign-thread HTTP cleanup
            # callback. Record intent and return BEFORE touching the RLock.
            # Only the enclosing active/private scope can establish its exit.
            if self._active_call_depth or self._cleanup_active:
                return
        with self._lock:
            # RLock acquisition is not quiescence: abort/close can be called by
            # the operation itself (or a response cleanup callback).
            with self._state_lock:
                if self._active_call_depth or self._cleanup_active:
                    return
            self._drain_finish()

    def _terminal(self, index, action):
        role = ROLES[index]
        payload = canonical({"schema": SCHEMA + "." + action, "role": role,
                             "session": self._session, "epoch": self._epoch})

        def accept(status, raw):
            expected = {"schema": SCHEMA + ".finished", "role": role,
                        "session": self._session, "epoch": self._epoch, "status": action}
            # Only the existing exact HTTP 200 protocol is an ACK. In
            # particular, absent/expired sessions (404/410) are not receipts.
            try:
                valid = status == 200 and canonical(parse_control(raw)) == canonical(expected)
            except Exception:
                valid = False
            if not valid:
                raise BoundaryError("boundary terminal acknowledgement differs")
            with self._state_lock:
                self._terminal_action[index] = action
                self._terminal_ack[index] = True
            # Commit before response/context cleanup, which can still fail.

        self._post(index, f"/v1/private-boundary/sessions/{self._session}/{action}",
                   payload, "teardown", limit=MAX_CONTROL_BYTES, accept=accept)

    def _release_codec(self):
        self._head_codec = None
        self._codec_release_ack = True

    def _drain_finish(self):
        with self._state_lock:
            if self._active_call_depth or self._cleanup_active or self._pending_action is None:
                return
        with self._lock:
            with self._state_lock:
                if self._active_call_depth or self._cleanup_active or self._pending_action is None:
                    return
                self._cleanup_active = True
                if self._finish_roles is None:
                    # Admission is closed and every active operation (including
                    # private cleanup) has exited. The obligation set is frozen.
                    self._finish_roles = tuple(sorted(self._attempted))
                roles = self._finish_roles
            outcomes = []
            try:
                with self._finish_lock:
                    for callback in tuple(self._private_cleanup_pending):
                        outcome = self._remember(_capture_worker(callback))
                        outcomes.append(outcome)
                        if outcome.error is None:
                            self._private_cleanup_pending.remove(callback)
                    for index in roles:
                        with self._state_lock:
                            acknowledged = self._terminal_ack[index]
                            action = self._pending_action
                        if not acknowledged:
                            outcome = self._remember(_capture_worker(
                                lambda: self._terminal(index, action)))
                            outcomes.append(outcome)
                    # A complete ACK survives a later cancel: never resend an
                    # acknowledged role, and never call mixed disposition complete.
                    with self._state_lock:
                        self._completed = (bool(roles) and len(roles) == len(ROLES)
                            and all(self._terminal_ack[i] and self._terminal_action[i] == "complete"
                                    for i in roles))
                    if self._close_requested:
                        for index, client in enumerate(self._clients):
                            if (self._owned[index] and client is not None
                                    and not self._client_close_ack[index]
                                    and (index not in roles or self._terminal_ack[index])):
                                outcome = self._remember(_capture_worker(lambda: client.close()))
                                outcomes.append(outcome)
                                if outcome.error is None:
                                    self._client_close_ack[index] = True
                        if (all(self._terminal_ack[i] for i in roles)
                                and not self._private_cleanup_pending
                                and not self._codec_release_ack):
                            outcomes.append(self._remember(_capture_worker(lambda: self._release_codec())))
            finally:
                with self._state_lock:
                    self._cleanup_active = False
                    # Retirement is a resource fact, not a diagnostic verdict.
                    # A committed ACK plus failing response exit can leave all
                    # obligations discharged while this invocation still raises.
                    self._retired = (all(self._terminal_ack[i] for i in roles)
                        and not self._active_call_depth
                        and not self._private_cleanup_pending
                        and not any(self._client_acquisition_unknown)
                        and not self._codec_acquisition_unknown
                        and not self._native_acquisition_unknown
                        and all(not owned or client is None or self._client_close_ack[i]
                                for i, (client, owned) in enumerate(zip(self._clients, self._owned)))
                        and self._codec_release_ack)
            failed = next((outcome for outcome in outcomes if outcome.error is not None), None)
            if failed is not None:
                # Historical failures remain full carriers but do not revoke
                # later successful ACKs or force successful stages to replay.
                self._resolve_cleanup(failed, secondary=self._cleanup_carriers())

    def complete(self):
        # Completion cannot race an operation and turn its cancellation into a
        # successful acknowledgement. Abort deliberately signals before draining.
        if not self._lock.acquire(blocking=False):
            raise BoundaryError("boundary completion has pending work")
        try:
            self._finish("complete")
        finally:
            self._lock.release()

    def abort(self):
        self._finish("cancel")

    def close(self):
        with self._state_lock:
            self._close_requested = True
        self.abort()

    def __enter__(self):
        self._active()
        return self

    def __exit__(self, exc_type, exc, traceback):
        primary = self._remember(_WorkerOutcome(error=exc))
        cleanup = _capture_worker(lambda: self.close())
        if cleanup.error is not None:
            self._resolve_cleanup(primary, secondary=(*self._cleanup_carriers(), cleanup))
