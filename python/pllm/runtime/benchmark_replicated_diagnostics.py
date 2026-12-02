"""Private ordinary-local benchmark windows over existing authenticated counters.

No remote identity inference: launch-owned child objects and their actual launch
credentials remain private. Only complete, disjoint active-Root deltas escape.
These are control starts/waves, not timing, wire bytes or per-token attribution.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from .replicated_peer import TRANSPORT
from .replicated_protocol import ROLES


COUNTERS = (
    "outer_advances", "peer_waves", "completed_peer_waves",
    "local_controls", "remote_controls",
)
WIRE_TRANSPORTS = {"http": "http-v1", "streams": TRANSPORT}
SNAPSHOT_SECONDS = 0.5
MAX_METRICS_BYTES = 16 * 1024
_WINDOW_METADATA = {
    "schema": "pllm.replicated_barrier_benchmark.v1",
    "scope": "exclusive_local_response_control_starts_and_waves",
    "window": "active_root_before_request_through_request_task_retirement",
    "before_snapshot_in_full_response_time": True,
    "final_snapshot_after_response_timestamps": True,
    "before_snapshot_consumes_dispatch_deadline": True,
    "final_snapshot_after_response_acceptance": True,
}


def _counts(value):
    if (type(value) is not dict or set(value) != set(COUNTERS)
            or any(type(n) is not int or not 0 <= n < 1 << 63 for n in value.values())
            or value["completed_peer_waves"] > value["peer_waves"]):
        return None
    return {key: value[key] for key in COUNTERS}


def barrier_delta(before, after):
    """Absent/malformed/reset snapshots stay unknown; never clamp or fill zero."""
    before, after = _counts(before), _counts(after)
    if before is None or after is None:
        return None
    return _counts({key: after[key] - before[key] for key in COUNTERS})


def _sanitize_barrier_window(value):
    """Rebuild only the exact ordinary local window contract for suite reports."""
    if type(value) is not dict or set(value) != {*_WINDOW_METADATA, "by_role"}:
        return None
    if any(type(value[key]) is not type(expected) or value[key] != expected
           for key, expected in _WINDOW_METADATA.items()):
        return None
    roles = value["by_role"]
    if type(roles) is not dict or set(roles) != set(ROLES):
        return None
    counts = {role: _counts(roles[role]) for role in ROLES}
    if any(sample is None for sample in counts.values()):
        return None
    return {**_WINDOW_METADATA, "by_role": counts}


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _ChildBinding:
    process: object
    url: str
    key: str
    launch_transport: str

    def __repr__(self):
        return "<private replicated child binding>"


def _children(topology):
    """Caller holds topology's process lock; no PID/endpoint identity guesses."""
    from .process_usage import UsagePopen

    if (topology._privacy_mode != "replicated_public" or not topology._started
            or topology._closed or topology._stopping.is_set()
            or set(topology._role_ids) != set(ROLES)
            or set(topology._processes) != set(ROLES)
            or set(topology._replicated_metric_children) != set(ROLES)):
        return None
    children = tuple(topology._replicated_metric_children[role] for role in ROLES)
    for role, child in zip(ROLES, children):
        if (type(child) is not _ChildBinding or type(child.process) is not UsagePopen
                or topology._processes[role] is not child.process
                or topology._role_urls.get(role) != child.url
                or topology._role_credentials.get(role) != child.key
                or child.launch_transport not in WIRE_TRANSPORTS
                or not child.key or child.process.poll() is not None):
            return None
    if len({child.launch_transport for child in children}) != 1:
        return None
    return children


def _identity(topology):
    # Short identity checks only. Host-policy shutdown never waits behind HTTP.
    if not topology._close_lock.acquire(blocking=False):
        return None
    try:
        if not topology._process_lock.acquire(blocking=False):
            return None
        try:
            children = _children(topology)
            generation = topology._retirement_generation
            if children is None or generation is None:
                return None
            return generation, children
        finally:
            topology._process_lock.release()
    finally:
        topology._close_lock.release()


def _snapshot(topology, previous=None, *, deadline):
    if time.monotonic() >= deadline:
        return None
    # Intended for the request's owned worker and synchronous benchmark caller.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return None
    return asyncio.run(_snapshot_async(topology, previous, deadline=deadline))


async def _read_metrics(client, endpoint, key):
    async with client.stream("GET", endpoint, headers={
        "authorization": f"Bearer {key}", "accept-encoding": "identity",
    }) as response:
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            return None
        body = bytearray()
        async for chunk in response.aiter_raw():
            if len(chunk) > MAX_METRICS_BYTES - len(body):
                return None
            body.extend(chunk)
        return json.loads(body)


async def _snapshot_async(topology, previous, *, deadline):
    identity = _identity(topology)
    if identity is None or previous is not None and identity != previous[:2]:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        # One cancellation scope across all roles, headers, streamed bodies
        # and client teardown. No background thread owns an unfinished read.
        async with asyncio.timeout(remaining):
            async with httpx.AsyncClient(timeout=None, trust_env=False, follow_redirects=False) as client:
                result = await _read_snapshot(client, topology, identity, deadline)
        return result if time.monotonic() < deadline and _identity(topology) == identity else None
    except (TimeoutError, httpx.HTTPError, ValueError):
        return None


async def _read_snapshot(client, topology, identity, deadline):
    counts = {}
    for role, child in zip(ROLES, identity[1]):
        if time.monotonic() >= deadline or _identity(topology) != identity:
            return None
        base = child.url.rstrip("/")
        endpoint = f"{base}/replicated/metrics" if base.endswith("/v1") else f"{base}/v1/replicated/metrics"
        value = await _read_metrics(client, endpoint, child.key)
        if (time.monotonic() >= deadline or _identity(topology) != identity
                or type(value) is not dict
                or value.get("schema") != "pllm.replicated_worker_process_metrics.v1"
                or value.get("role") != role
                or value.get("peer_transport") != WIRE_TRANSPORTS[child.launch_transport]
                or type(value.get("active_sessions")) is not int
                or value["active_sessions"] != 0):
            return None
        counts[role] = _counts(value.get("barrier_diagnostics"))
        if counts[role] is None:
            return None
    return identity[0], identity[1], counts


class LocalBarrierWindow:
    """One local dispatch; any subsequently admitted Root invalidates the read."""

    def __init__(self, runtime, run_id, deadline):
        self.runtime, self.run_id = runtime, run_id
        self.deadline = deadline
        self.capture = self.topology = self.before = self.retired_capture = None
        self.started = self.collected = False

    def __repr__(self):
        return "<private local barrier window>"

    def _owns_root(self, capture):
        runtime = self.runtime
        with runtime._lock:
            return (runtime._active_run is capture
                and getattr(runtime, "_benchmark_barrier_window", None) is self
                and capture.run_id == self.run_id and not runtime._stopping.is_set()
                and time.monotonic() < self.deadline)

    def start(self, capture):
        if self.started or not self._owns_root(capture):
            return
        self.started = True
        self.capture, self.topology = capture, self.runtime._topology
        try:
            self.before = _snapshot(self.topology,
                deadline=min(self.deadline, time.monotonic() + SNAPSHOT_SECONDS))
        except Exception:
            self.before = None  # Diagnostic acquisition cannot replace request outcome.
        if not self._owns_root(capture):
            self.before = None

    def _owns_retired_window(self):
        runtime = self.runtime
        with runtime._lock:
            return (runtime._active_run is None and not runtime._stopping.is_set()
                and getattr(runtime, "_benchmark_barrier_window", None) is self
                and runtime._topology is self.topology and self.capture is not None
                and self.retired_capture is self.capture)

    def collect(self):
        """Caller only, after response acceptance. No lock spans network I/O."""
        if self.collected:
            return None
        self.collected = True
        if self.before is None or not self._owns_retired_window():
            return None
        after = _snapshot(self.topology, self.before,
            deadline=min(self.deadline, time.monotonic() + SNAPSHOT_SECONDS))
        if after is None:
            return None
        values = {role: barrier_delta(self.before[2][role], after[2][role]) for role in ROLES}
        if any(value is None for value in values.values()):
            return None
        result = {**_WINDOW_METADATA, "by_role": values}
        return result if self._owns_retired_window() else None

    def discard(self):
        # Refused/timed-out dispatch cannot authorize a later completion sample.
        with self.runtime._lock:
            if getattr(self.runtime, "_benchmark_barrier_window", None) is self:
                self.runtime._benchmark_barrier_window = None


def register_local_window(runtime, run_id, *, deadline):
    """Only ordinary benchmark caller registers; dashboard/public SDK do not."""
    if getattr(getattr(runtime, "_topology", None), "_privacy_mode", None) != "replicated_public":
        return None
    with runtime._lock:
        topology = runtime._topology
        if (getattr(topology, "_privacy_mode", None) != "replicated_public"
                or runtime._active_run is not None or runtime._stopping.is_set()
                or getattr(runtime, "_benchmark_barrier_window", None) is not None):
            return None
        window = LocalBarrierWindow(runtime, run_id, deadline)
        runtime._benchmark_barrier_window = window
        return window
