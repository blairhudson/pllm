"""Local two-role driver for OpenFHE refresh conformance."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import blake2b, sha256
import json
import math
import os
from pathlib import Path
import select
import shutil
import stat
from struct import Struct, iter_unpack
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock
import time


GiB = 1 << 30
# Round up the measured native packed attention/resident refresh peaks.
PACKED_REFRESH_RSS_BASIS = 6 * GiB
REFRESH_RSS_CAP = 8 * GiB
# Shared continuation allowance for alignment, encoding and up to four
# OpenFHE threads within one evaluator. No concurrent heads or stages.
CONTINUATION_ARITHMETIC_SCRATCH = 416 << 20
REFRESH_HOST_RESERVE = GiB
BLOCK_SCORE_TOWERS = 25
BLOCK_VALUE_TOWERS = 6
UNARY_INPUT_TOWERS = 11
COMPOSED_INPUT_TOWERS = 36
MAX_PACKED_VALUES = 24
# Native dense-plan admission allows 184 live towers, plus at most four
# two-tower replies held from prior phases. Dense rotations run after that plan.
UNARY_DENSE_WORKING_ALLOWANCE = (184 + 8) << 20
# The wide plan allows 240 live RNS towers versus 206 in the measured
# baseline block. Round the 34 MiB delta up for wider operation scratch.
BLOCK_WIDE_WORKING_ALLOWANCE = 64 << 20
# Eleven full-basis two-digit QP keys. Separate allowance for the two
# contexts, client key streaming, native operation scratch and the driver.
COMPOSED_RSS_BASIS = (11 * 216 + 1536) << 20
COMPOSED_NORMALIZATION_LIVE_TOWERS = 540
COMPOSED_GAIN_ARMS = ("baseline", "pre", "post", "pre64", "mixed-pre", "mixed-pre64")
_GENERATED_Q54_MODE = ("--packed-inputs", "--generated-q54-v1")
_GENERATED_Q54_FRESH_TAIL_MODE = ("--packed-inputs", "--generated-q54-fresh-tail-v1")
_GENERATED_Q54_DIAGNOSTIC_MODE = ("--packed-inputs", "--generated-q54-fresh-tail-diagnostics-v1")
_GENERATED_Q54_BALANCED_MLP_MODE = ("--packed-inputs", "--generated-q54-fresh-tail-balanced-mlp-v1")
_GENERATED_Q54_ROTATION_PARITY_MODE = ("--packed-inputs", "--generated-q54-rotation-parity-v1")
_GENERATED_Q54_FOURFOLD_MODE = ("--packed-inputs", "--generated-q54-fourfold-v1")
_GENERATED_Q54_EARLY_VALUE_MODE = ("--packed-inputs", "--generated-q54-early-value-v1")
_GENERATED_Q54_DELAYED_ATTENTION_MODE = ("--packed-inputs", "--generated-q54-delayed-attention-v1")
_GENERATED_Q54_K4_PRE64_MODE = ("--packed-inputs", "--generated-q54-k4-pre64-v1")
_GENERATED_Q54_K4_COMPACT48_MODE = ("--packed-inputs", "--generated-q54-k4-compact48-v1")
_TRAINED_Q54_K4_PRE64_MODE = ("--packed-inputs", "--trained-q54-k4-pre64-v1")
_TRAINED_Q54_LAUNCH_PIPE_BYTES = 2 * (512 << 10)
_Q54_RESULT_BYTES = 24_576 * 8
_Q54_RESIDUAL_BYTES = 3 * 4_096 * 8
_Q54_DIAGNOSTIC_RECORD = Struct("<diBBBB")
_Q54_DIAGNOSTIC_BYTES = 6 * _Q54_DIAGNOSTIC_RECORD.size
_Q54_IO_CHUNK = 64 << 10
_Q54_CLIENT_SLOT_WORKSPACE = 1 << 20


def _q54_result_layout(mode):
    """Return the diagnostic offset and the exact client stdout length."""
    if mode in (_GENERATED_Q54_DELAYED_ATTENTION_MODE, _GENERATED_Q54_K4_PRE64_MODE,
                _GENERATED_Q54_K4_COMPACT48_MODE, _TRAINED_Q54_K4_PRE64_MODE):
        diagnostic_offset = _Q54_RESULT_BYTES + _Q54_RESIDUAL_BYTES
        return diagnostic_offset, diagnostic_offset + _Q54_DIAGNOSTIC_BYTES
    if mode in (_GENERATED_Q54_DIAGNOSTIC_MODE, _GENERATED_Q54_BALANCED_MLP_MODE,
                _GENERATED_Q54_FOURFOLD_MODE, _GENERATED_Q54_EARLY_VALUE_MODE):
        return _Q54_RESULT_BYTES, _Q54_RESULT_BYTES + _Q54_DIAGNOSTIC_BYTES
    if mode in (_GENERATED_Q54_MODE, _GENERATED_Q54_FRESH_TAIL_MODE, _GENERATED_Q54_ROTATION_PARITY_MODE):
        return _Q54_RESULT_BYTES, _Q54_RESULT_BYTES
    raise ValueError("generated Q54 requires only --packed-inputs and an exact generated Q54 selector")


def _q54_reply_staging(result_bytes, assessment_bytes):
    return {
        "native_result": result_bytes,
        "parent_receive_with_overflow_byte": result_bytes + 1,
        "immutable_handoff": result_bytes,
        "native_slot_vector": 32 << 10,
        "assessment": assessment_bytes,
    }


class _Q54DelayedResult:
    """Private immutable stdout frame, available to one assessment attempt."""

    __slots__ = ("_lock", "_pending")

    def __init__(self, identity, frame):
        self._lock = Lock()
        self._pending = identity, frame

    def __reduce_ex__(self, protocol):
        raise TypeError("generated Q54 delayed result cannot be copied or serialized")

    def _take_frame(self, identity):
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            raise ValueError("generated Q54 delayed result already consumed")
        issued, frame = pending
        if identity is None or identity is not issued:
            raise ValueError("generated Q54 delayed result belongs to a different launch")
        return frame


def packed_refresh_memory_quote(fixture_bytes, plan_bytes, *, retained_bytes=0):
    """Estimate this profile's peak from the measured native role tree."""
    # Charge all three potential fixture copies (driver, pipe write buffer,
    # native input) and both plan copies (encoded and decoded).
    payload = 3 * fixture_bytes + 2 * plan_bytes + retained_bytes
    return refresh_memory_quote(PACKED_REFRESH_RSS_BASIS, payload)


def refresh_rss_margin(subtotal):
    return (subtotal + 3) // 4


def refresh_memory_quote(rss_basis, payload):
    subtotal = rss_basis + payload
    peak = subtotal + refresh_rss_margin(subtotal)
    if peak > REFRESH_RSS_CAP:
        raise ValueError("refresh memory estimate exceeds the 8 GiB sampled RSS cap")
    return {
        "rss_basis_bytes": rss_basis,
        "payload_allowance_bytes": payload,
        "estimated_peak_bytes": peak,
        "host_reserve_bytes": REFRESH_HOST_RESERVE,
        "launch_available_bytes": peak + REFRESH_HOST_RESERVE,
    }


class DarwinRefreshMemory:
    """Check the native run with the shared Darwin resource readings."""

    def __init__(self, *, quote=None):
        import psutil

        from pllm._benchmark_contract import BenchmarkResourcePolicy
        from pllm.runtime.benchmark_memory import ResourcePolicyReadings
        from pllm.runtime.host_swap import AVAILABLE_SOURCE

        self.quote = quote
        self.policy = BenchmarkResourcePolicy(
            launch_available_bytes=quote["launch_available_bytes"] if quote else 9 * GiB,
            ongoing_available_bytes=REFRESH_HOST_RESERVE,
            aggregate_rss_bytes=REFRESH_RSS_CAP, allowed_swap_growth_bytes=0,
            interval_seconds=0.05, availability_identity=AVAILABLE_SOURCE,
        )
        self.readings = ResourcePolicyReadings(self.policy)
        self.controller = psutil.Process()
        self.missing_since = {}
        self.peak_rss = 0
        self.role_peaks = [0, 0]
        self.failing_pressure = None
        self.cleanup_sample_errors = 0

    def observe(self, *children, launch=False):
        from pllm.runtime.host_swap import host_snapshot

        previous = self.readings.previous
        row = host_snapshot()
        try:
            self.readings.observe(row, launch=launch)
        except Exception:
            # Only report pressure from a sample accepted by the shared validator.
            accepted = self.readings.previous
            if (accepted is not previous and self.failing_pressure is None
                    and accepted["pressure"] != "normal"):
                self.failing_pressure = accepted["pressure"]
            try:
                self._observe_rss(children)
            except Exception:
                self.cleanup_sample_errors += 1
            raise
        self._observe_rss(children)

    def _observe_rss(self, children):
        import psutil

        rss = self.controller.memory_info().rss
        for index, child in enumerate(children):
            if child is None:
                continue
            if child.poll() is not None:
                self.missing_since.pop(child, None)
                continue
            try:
                child_rss = psutil.Process(child.pid).memory_info().rss
            except psutil.NoSuchProcess as error:
                # Keep sampling the other role while Darwin finishes task exit.
                # Never accept the run unless the missing child can be reaped.
                if child.poll() is not None:
                    self.missing_since.pop(child, None)
                    continue
                now = time.monotonic()
                if now - self.missing_since.setdefault(child, now) > 1:
                    raise RuntimeError("lost RSS for a live refresh role") from error
            else:
                if child in self.missing_since:
                    raise RuntimeError("refresh role RSS reappeared before retirement")
                rss += child_rss
                self.role_peaks[index] = max(self.role_peaks[index], child_rss)
        self.peak_rss = max(self.peak_rss, rss)
        if rss > self.policy.aggregate_rss_bytes:
            raise RuntimeError(f"refresh sampled RSS {rss / GiB:.2f} GiB exceeds 8 GiB")

    def report(self, *, scope="sampled driver and both roles; inter-sample peaks may be missed"):
        report = {
            "scope": scope,
            "policy": self.policy.to_spec(),
            "sampled_peak_aggregate_rss_bytes": self.peak_rss,
            "minimum_available_bytes": self.readings.minimum_available,
            "maximum_swap_used_growth_bytes": self.readings.maximum_used_growth,
            "maximum_swapout_growth_bytes": self.readings.maximum_swapout_growth,
            "sampled_peak_client_rss_bytes": self.role_peaks[0],
            "sampled_peak_evaluator_rss_bytes": self.role_peaks[1],
            "failing_pressure": self.failing_pressure,
            "failure_telemetry_sample_or_guard_errors": self.cleanup_sample_errors,
        }
        if self.quote is not None:
            report["admission_estimate"] = self.quote
        return report


def _require_linux_headroom():
    memory = Path("/proc/meminfo").read_text()
    available = next(
        int(line.split()[1]) * 1024 for line in memory.splitlines() if line.startswith("MemAvailable:")
    )
    if available < (9 << 30):
        raise ValueError(f"refresh host has {available / (1 << 30):.2f} GiB available; needs 9 GiB")
    mount = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    relative = next((line.removeprefix("0::").lstrip("/") for line in membership if line.startswith("0::")), "")
    cgroup = mount / relative
    for group in (cgroup, *cgroup.parents):
        if mount != group and mount not in group.parents:
            break
        limit = group / "memory.max"
        if not limit.exists():
            continue
        cap = limit.read_text().strip()
        if cap != "max":
            remaining = int(cap) - int((group / "memory.current").read_text())
            if remaining < (8 << 30) + (64 << 20):
                raise ValueError("refresh cgroup needs 8 GiB for both roles and 64 MiB for the driver")


def _limited_command(command, gib):
    limit = shutil.which("prlimit") if sys.platform == "linux" else None
    if limit is None:
        raise ValueError("full-size refresh requires Linux prlimit")
    size = gib << 30
    return [limit, f"--as={size}:{size}", "--", *command]


def _swapout_pages():
    return next(
        int(line.split()[1]) for line in Path("/proc/vmstat").read_text().splitlines()
        if line.startswith("pswpout ")
    )


def _collect(client, evaluator, fixture, deadline, monitor):
    if monitor is None:
        output, _ = client.communicate(fixture, timeout=max(0, deadline - time.monotonic()))
        evaluator.wait(timeout=max(0, deadline - time.monotonic()))
        return output

    interval = monitor.policy.interval_seconds
    pending = fixture
    while True:
        monitor.observe(client, evaluator)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("refresh roles exceeded the deadline")
        try:
            output, _ = client.communicate(pending, timeout=min(interval, remaining))
            break
        except subprocess.TimeoutExpired:
            # communicate() keeps its pending writes and buffered reads.
            pending = None

    while evaluator.poll() is None:
        monitor.observe(client, evaluator)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("refresh evaluator exceeded the deadline")
        try:
            evaluator.wait(timeout=min(interval, remaining))
        except subprocess.TimeoutExpired:
            continue
    return output


def _refresh_role_command(probe, role, descriptors, mode):
    return [str(probe), role, *map(str, descriptors), *mode]


def _check_q54_threads(evaluator_threads, *, k4):
    if type(evaluator_threads) is not int or evaluator_threads not in ((1, 4) if k4 else (1,)):
        raise ValueError("generated Q54 requires one evaluator thread or four for local K4 PRE64")


def _generated_q54_role_args(probe, *, mode, evaluator_threads, resources, deadline,
                             request_read, request_write, reply_read, reply_write, plan_fd, scratch_fd):
    """Plan argv/pass_fds only, leaving descriptor custody with the caller."""
    if not isinstance(mode, (list, tuple)):
        raise ValueError("generated Q54 requires only --packed-inputs and an exact generated Q54 selector")
    _q54_result_layout(tuple(mode))
    if tuple(mode) == _TRAINED_Q54_K4_PRE64_MODE:
        raise ValueError("trained Q54 requires separate launch pipes")
    _check_q54_threads(evaluator_threads, k4=tuple(mode) == _GENERATED_Q54_K4_PRE64_MODE)
    return _q54_role_args(probe, mode, evaluator_threads, resources, deadline,
                          (request_write, reply_read), (plan_fd, scratch_fd, request_read, reply_write))


def _q54_role_args(probe, mode, evaluator_threads, resources, deadline, client_fds, evaluator_fds):
    if (sys.platform != "darwin" or resources is None or type(deadline) not in (int, float)
            or not 0 < deadline < float("inf")):
        raise ValueError("generated Q54 requires Darwin and a shared resource deadline")

    inherited = client_fds + evaluator_fds
    if (any(type(fd) is not int or not 3 <= fd < 1 << 31 for fd in inherited)
            or len(set(inherited)) != len(inherited)):
        raise ValueError("generated Q54 requires distinct inherited descriptors >=3")

    resources.remaining(deadline)
    client = _refresh_role_command(probe, "refresh-client-v1", client_fds, mode)
    evaluator = _refresh_role_command(probe, "refresh-evaluator-v1", evaluator_fds,
                                      (*mode, f"--evaluator-threads={evaluator_threads}"))
    return (client, client_fds), (evaluator, evaluator_fds)


def _check_q54_plan_fd(fd, pin, resources, deadline):
    size, expected_sha, expected_blake = pin
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise ValueError("generated Q54 provider plan size or type differs")
    os.lseek(fd, 0, os.SEEK_SET)
    blake, sha = blake2b(digest_size=32), sha256()
    left = size
    while left:
        resources.check(deadline=deadline)
        resources.remaining(deadline)
        chunk = os.read(fd, min(left, _Q54_IO_CHUNK))
        if not chunk:
            raise ValueError("generated Q54 provider plan truncated")
        blake.update(chunk)
        sha.update(chunk)
        left -= len(chunk)
        del chunk
    if os.read(fd, 1) or (blake.hexdigest(), sha.hexdigest()) != (expected_blake, expected_sha):
        raise ValueError("generated Q54 provider plan pin differs")
    os.lseek(fd, 0, os.SEEK_SET)


class _Q54PipeRelay:
    """One opaque, bounded chunk between two leased pipe ends."""

    def __init__(self, source, sink, roles):
        from pllm.runtime.native_wan import READ_CHUNK_BYTES

        self.source, self.close_source = source
        self.sink, self.close_sink = sink
        self.roles = roles
        self.chunk_limit = READ_CHUNK_BYTES
        self.chunk = b""
        self.sent = 0
        self.retry_at = None
        self.finished = False

    def start(self, poll):
        for fd in (self.source, self.sink):
            os.set_blocking(fd, False)
        poll.register(self.source, select.POLLIN)

    def admit(self, poll, pacer):
        if self.retry_at is None:
            return math.inf
        remaining = self.retry_at - time.monotonic()
        if remaining > 0:
            return remaining
        wait = pacer.try_reserve(*self.roles, len(self.chunk))
        if wait:
            self.retry_at = time.monotonic() + wait
            return wait
        self.retry_at = None
        poll.register(self.sink, select.POLLOUT)
        return math.inf

    def ready(self, poll, fd, events):
        if events & select.POLLERR or (fd == self.sink and events & select.POLLHUP):
            raise OSError("generated Q54 WAN relay pipe failed")
        if fd == self.source:
            try:
                self.chunk = os.read(fd, self.chunk_limit)
            except BlockingIOError:
                return
            poll.unregister(fd)
            if self.chunk:
                # Stop polling this pipe until the chunk is admitted and drained.
                self.retry_at = time.monotonic()
            else:
                self.close_source()
                self.close_sink()
                self.finished = True
            return
        try:
            count = os.write(fd, memoryview(self.chunk)[self.sent:])
        except BlockingIOError:
            return
        if count <= 0:
            raise OSError("generated Q54 WAN relay write made no progress")
        self.sent += count
        if self.sent == len(self.chunk):
            self.chunk = b""
            self.sent = 0
            poll.unregister(fd)
            poll.register(self.source, select.POLLIN)


def _q54_duplex(fixture, source, sink, close_source, close_sink, children, resources, deadline,
                *, mode=_GENERATED_Q54_MODE, wan_pacer=None, relays=()):
    diagnostic_offset, result_bytes = _q54_result_layout(mode)
    poll = select.poll()
    for fd, event in ((source, select.POLLOUT), (sink, select.POLLIN)):
        os.set_blocking(fd, False)
        poll.register(fd, event)
    relay_fds = {fd: relay for relay in relays for fd in (relay.source, relay.sink)}
    for relay in relays:
        relay.start(poll)
    pending = list(children)
    sent = received = 0
    result = bytearray(result_bytes + 1)
    interval = resources.policy.interval_seconds
    with memoryview(fixture) as payload, memoryview(result) as output:
        while source is not None or sink is not None or pending or any(not relay.finished for relay in relays):
            resources.check(deadline=deadline)
            for role, process in pending[:]:
                status = resources.acknowledge_child_exit(process, deadline=deadline)
                if status is None:
                    continue
                if status != 0:
                    # Report the observed exit only: a peer failure may have caused it.
                    raise RuntimeError(f"generated Q54 observed {role} exit status {status:+d}")
                if source is not None:
                    raise RuntimeError("generated Q54 role exited before fixture EOF")
                pending.remove((role, process))
            if source is None and sink is None and not pending and all(relay.finished for relay in relays):
                break
            wait = min(resources.remaining(deadline), interval)
            for relay in relays:
                wait = min(wait, relay.admit(poll, wan_pacer))
            # A rounded-down sub-millisecond rate wait would repeatedly poll
            # without blocking. Recheck the work deadline before acting on events.
            timeout_ms = math.ceil(wait * 1000) if relays else int(wait * 1000)
            for fd, events in poll.poll(timeout_ms):
                resources.remaining(deadline)
                if events & select.POLLNVAL:
                    raise OSError("invalid generated Q54 transport descriptor")
                if fd == source:
                    try:
                        count = os.write(fd, payload[sent:sent + _Q54_IO_CHUNK])
                    except BlockingIOError:
                        continue
                    if count <= 0:
                        raise OSError("generated Q54 fixture write made no progress")
                    sent += count
                    if sent == len(payload):
                        poll.unregister(fd)
                        close_source()
                        source = None
                elif fd == sink:
                    try:
                        count = os.readv(fd, [output[received:]])
                    except BlockingIOError:
                        continue
                    received += count
                    if received > result_bytes:
                        raise ValueError("generated Q54 result exceeds byte limit")
                    if count == 0:
                        if source is not None or received != result_bytes:
                            raise ValueError("premature generated Q54 result EOF")
                        poll.unregister(fd)
                        close_sink()
                        sink = None
                elif fd in relay_fds:
                    relay_fds[fd].ready(poll, fd, events)
        resources.check(deadline=deadline)
        resources.remaining(deadline)
        if not all(math.isfinite(value) for value, in iter_unpack("<d", output[:diagnostic_offset])):
            raise ValueError("nonfinite generated Q54 result")
    resources.remaining(deadline)
    return result


@contextmanager
def _q54_fd_lease(fd, resources):
    """Close once, preserving a failure already leaving the descriptor scope."""
    closed = False

    def close():
        nonlocal closed
        if closed:
            return
        # Disarm before closing: the numeric fd may be reused even if close raises.
        closed = True
        try:
            os.close(fd)
        except BaseException:
            resources.custody_incomplete = resources._scopefull.incomplete = True
            raise

    try:
        yield close
    except BaseException:
        try:
            close()
        except BaseException:
            pass  # Custody is marked incomplete; keep the original exception.
        raise
    else:
        close()


@contextmanager
def _generated_q54_scratch(path, resources):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_DIRECTORY)
    with _q54_fd_lease(fd, resources):
        yield fd


def _check_generated_q54_disk(scratch_fd, floor):
    space = os.fstatvfs(scratch_fd)
    if space.f_frsize * space.f_bavail < floor:
        raise ValueError("insufficient temporary disk space for generated Q54 custody")


def _measure_generated_q54_roles(probe, fixture, plan_path, scratch_fd, plan_pin, scratch_floor, resources, deadline,
                                *, fresh_tail=False, diagnostics=False, balanced_mlp=False, rotation_parity=False,
                                fourfold=False, early_value=False, delayed_attention=False, wan_pacer=None,
                                k4=False, evaluator_threads=1, compact48=False):
    mode = _q54_selector(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold,
                         early_value, delayed_attention, k4=k4, compact48=compact48)
    if wan_pacer is not None:
        _validate_q54_wan_pacer(wan_pacer, mode)
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    resources.check(deadline=deadline)
    resources.remaining(deadline)
    plan = os.open(plan_path, open_flags)
    with _q54_fd_lease(plan, resources):
        return _measure_q54_roles(probe, fixture, plan, scratch_fd, plan_pin, scratch_floor, resources, deadline,
                                  mode=mode, evaluator_threads=evaluator_threads, wan_pacer=wan_pacer)


def _measure_q54_roles(probe, fixture, plan, scratch_fd, plan_pin, scratch_floor, resources, deadline,
                       *, mode, evaluator_threads=1, wan_pacer=None, launch_record=None):
    trained = mode == _TRAINED_Q54_K4_PRE64_MODE
    if trained:
        if (wan_pacer is not None or type(evaluator_threads) is not int or evaluator_threads != 1
                or type(launch_record) is not bytes or len(launch_record) != 128):
            raise ValueError("trained Q54 requires a local serial launch record")
    elif launch_record is not None:
        raise ValueError("unexpected trained Q54 launch record")
    # Close child-facing pipe ends immediately after inheritance. Retain the
    # plan for the post-run pin check; the caller retains the scratch anchor.
    with ExitStack() as owner:
        def pipe():
            read, write = os.pipe()
            return bind(read), bind(write)

        def bind(fd):
            return fd, owner.enter_context(_q54_fd_lease(fd, resources))

        resources.check(deadline=deadline)
        resources.remaining(deadline)
        _check_q54_plan_fd(plan, plan_pin, resources, deadline)
        (request_read, close_request_read), (request_write, close_request_write) = pipe()
        (reply_read, close_reply_read), (reply_write, close_reply_write) = pipe()
        relay_options = {}
        if wan_pacer is not None:
            request_sink = request_write, close_request_write
            reply_sink = reply_write, close_reply_write
            request_source, (request_write, close_request_write) = pipe()
            reply_source, (reply_write, close_reply_write) = pipe()
            relays = (_Q54PipeRelay(request_source, request_sink, ("client", "evaluator")),
                      _Q54PipeRelay(reply_source, reply_sink, ("evaluator", "client")))
            if any(min(relay.source, relay.sink) < 3 for relay in relays):
                raise ValueError("generated Q54 WAN relay pipes require descriptors >=3")
            relay_options = {"wan_pacer": wan_pacer, "relays": relays}
        (fixture_read, close_fixture_read), (fixture_write, close_fixture_write) = pipe()
        (result_read, close_result_read), (result_write, close_result_write) = pipe()
        if min(fixture_read, fixture_write, result_read, result_write) < 3:
            raise ValueError("generated Q54 fixture and result pipes require descriptors >=3")
        if trained:
            def launch_pipe():
                reader, (writer, close_writer) = pipe()
                if os.write(writer, launch_record) != len(launch_record):
                    raise OSError("short trained Q54 launch record")
                close_writer()
                return reader

            client_launch, close_client_launch = launch_pipe()
            eval_launch, close_eval_launch = launch_pipe()
            commands = _q54_role_args(
                probe, mode, evaluator_threads, resources, deadline,
                (request_write, reply_read, client_launch), (plan, scratch_fd, request_read, reply_write, eval_launch),
            )
        else:
            commands = _generated_q54_role_args(
                probe, mode=mode, evaluator_threads=evaluator_threads, resources=resources, deadline=deadline,
                request_read=request_read, request_write=request_write, reply_read=reply_read, reply_write=reply_write,
                plan_fd=plan, scratch_fd=scratch_fd,
            )
        (client_argv, client_fds), (eval_argv, eval_fds) = commands
        _check_generated_q54_disk(scratch_fd, scratch_floor)
        # OpenFHE caches the initial OpenMP maximum at process startup.
        # Keep the parent and client single-threaded in both arms.
        evaluator_options = {}
        if trained or mode in (_GENERATED_Q54_K4_PRE64_MODE, _GENERATED_Q54_K4_COMPACT48_MODE):
            evaluator_options["env"] = dict(os.environ, OMP_NUM_THREADS=str(evaluator_threads),
                                             OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
        if trained:
            for name in ("PLLM_K4_SNAPSHOT", "PLLM_K4_SOURCE_SHA256"):
                evaluator_options["env"].pop(name, None)
        evaluator = resources.launch(subprocess.Popen, eval_argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, pass_fds=eval_fds, exact_exit_deadline=deadline,
                                     **evaluator_options)
        if trained:
            close_eval_launch()
        for close in (close_request_read, close_reply_write):
            close()
        resources.remaining(deadline)
        client = resources.launch(subprocess.Popen, client_argv, stdin=fixture_read, stdout=result_write,
                                  stderr=subprocess.DEVNULL, pass_fds=client_fds, exact_exit_deadline=deadline,
                                  **(evaluator_options if trained else {}))
        if trained:
            close_client_launch()
        for close in (close_request_write, close_reply_read, close_fixture_read, close_result_write):
            close()
        staged = _q54_duplex(fixture, fixture_write, result_read, close_fixture_write, close_result_read,
                              (("evaluator", evaluator), ("client", client)), resources, deadline,
                              mode=mode, **relay_options)
        _check_q54_plan_fd(plan, plan_pin, resources, deadline)
        return staged


def _validate_q54_wan_pacer(pacer, mode):
    if mode in (_GENERATED_Q54_K4_PRE64_MODE, _GENERATED_Q54_K4_COMPACT48_MODE):
        raise ValueError("generated Q54 K4 PRE64 requires local roles")

    from pllm.deployment.wan import BENCHMARK_WAN
    from pllm.runtime.native_wan import SharedPacer

    if mode != _GENERATED_Q54_DELAYED_ATTENTION_MODE:
        raise ValueError("generated Q54 WAN requires delayed attention")
    roles = {"client": "client", "evaluator": "evaluator"}
    rates = {(party, direction): getattr(BENCHMARK_WAN, direction + "_mbps") * 1e6 / 8
             for party in roles for direction in ("upload", "download")}
    if (type(pacer) is not SharedPacer or pacer.conditions != BENCHMARK_WAN or pacer.assignments != roles
            or {key: bucket["rate"] for key, bucket in pacer.buckets.items()} != rates):
        raise ValueError("generated Q54 WAN requires the benchmark client/evaluator profile")
    if pacer.links or any(bucket["bytes"] for bucket in pacer.buckets.values()):
        raise ValueError("generated Q54 WAN requires an empty pacing ledger")


def _run_generated_q54_roles(probe, fixture, plan_path, scratch_fd, *, quote, resources, deadline,
                             assessment_bytes, fresh_tail=False, diagnostics=False, balanced_mlp=False,
                             rotation_parity=False, fourfold=False, early_value=False, delayed_attention=False,
                             _comparison=None, wan_pacer=None, k4=False, compact48=False):
    """Return private legacy slots or a one-shot delayed result to the scope owner."""
    import numpy as np

    from examples.benchmarks.openfhe_fixed_upstream import (
        _CLIENT_PIN, _FRESH_TAIL_FIXTURE_PIN, _FRESH_TAIL_PLAN_PIN, _PROVIDER_PIN,
        _COMPACT48_PROVIDER_PIN, _RESCALED_RMS_PROVIDER_PIN, _require_generated_payload,
    )

    selector = _q54_selector(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold,
                             early_value, delayed_attention, k4=k4, compact48=compact48)
    if wan_pacer is not None:
        _validate_q54_wan_pacer(wan_pacer, selector)
    launch = nullcontext()
    if delayed_attention:
        from examples.benchmarks.openfhe_six_row_comparison import SixRowComparison

        if type(_comparison) is not SixRowComparison:
            raise ValueError("generated Q54 delayed attention requires a private comparison")
        profile = {"k4": True} if k4 else {}
        if compact48:
            profile["compact48"] = True
        launch = _comparison._delayed_launch(fixture, **profile)
    elif _comparison is not None:
        raise ValueError("generated Q54 private comparison requires delayed attention")

    with launch as identity:
        if sys.platform != "darwin" or type(deadline) not in (int, float) or not 0 < deadline < float("inf"):
            raise ValueError("generated Q54 requires Darwin and a shared resource deadline")
        if type(fixture) is not bytes:
            raise ValueError("generated Q54 requires an immutable client fixture")
        fixture_pin, plan_pin = ((_FRESH_TAIL_FIXTURE_PIN, _FRESH_TAIL_PLAN_PIN) if fresh_tail else
                                 (_CLIENT_PIN, _PROVIDER_PIN))
        if k4:
            plan_pin = _COMPACT48_PROVIDER_PIN if compact48 else _RESCALED_RMS_PROVIDER_PIN
        _require_generated_payload(fixture, fixture_pin, "client fixture")
        if delayed_attention:
            from examples.benchmarks.openfhe_ckks_continuation import ckks_resource_policy

            admitted = _comparison._delayed_role_quote()
            if type(quote) is not dict or quote != admitted or type(assessment_bytes) is not int or assessment_bytes != 0:
                raise ValueError("generated Q54 delayed comparison differs from the quoted allowances")
            quote = admitted
            if resources.policy != ckks_resource_policy(quote["memory"]):
                raise ValueError("generated Q54 delayed role memory differs from the admitted resource policy")
            resources.observe(launch=True, _deadline=deadline)
            _check_generated_q54_disk(scratch_fd, quote["minimum_scratch_disk_bytes"])
        # Four Darwin pipe queues at a conservative 512 KiB each, plus
        # 64 KiB native stream/codec buffers and 8 KiB client stdout stream.
        # Slots cover native staging, parent receive plus overflow byte,
        # immutable handoff and one native 32 KiB slot vector.
        common = quote["common_bytes"]
        transport = 4 * (512 << 10) + _Q54_IO_CHUNK + (8 << 10)
        if wan_pacer is not None:
            from pllm.runtime.native_wan import READ_CHUNK_BYTES

            transport += 2 * ((512 << 10) + READ_CHUNK_BYTES)
        diagnostic_offset, result_bytes = _q54_result_layout(selector)
        staging = _q54_reply_staging(result_bytes, assessment_bytes)
        if (type(assessment_bytes) is not int or assessment_bytes < 0
                or transport > common["pipe_buffers"]
                or sum(staging.values()) > common["client_slot_workspace"]):
            raise ValueError("generated Q54 role buffers exceed the quoted allowances")
        mode = {key: True for key, enabled in (
            ("fresh_tail", fresh_tail), ("diagnostics", diagnostics), ("balanced_mlp", balanced_mlp),
            ("rotation_parity", rotation_parity), ("fourfold", fourfold), ("early_value", early_value),
            ("delayed_attention", delayed_attention), ("k4", k4), ("compact48", compact48),
        ) if enabled}
        if wan_pacer is not None:
            mode["wan_pacer"] = wan_pacer
        if k4:
            mode["evaluator_threads"] = quote["evaluator_threads"]
        staged = _measure_generated_q54_roles(
            probe, fixture, plan_path, scratch_fd, plan_pin, quote["minimum_scratch_disk_bytes"],
            resources, deadline, **mode,
        )
        if len(staged) != result_bytes + 1:
            raise ValueError("invalid staged generated Q54 result size")
        frame = memoryview(staged).toreadonly()
        if delayed_attention:
            return _Q54DelayedResult(identity, bytes(frame[:result_bytes]))
        slots = np.frombuffer(frame[:_Q54_RESULT_BYTES], dtype="<f8")
        return (slots, frame[diagnostic_offset:result_bytes]) if diagnostics else slots


def _q54_selector(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, delayed_attention,
                  *, k4=False, compact48=False):
    if type(k4) is not bool:
        raise ValueError("generated Q54 K4 selection requires a boolean")
    if type(compact48) is not bool or (compact48 and not k4):
        raise ValueError("compact48 requires generated K4")
    if k4 and not (delayed_attention is True and diagnostics is True and fourfold is True):
        raise ValueError("generated Q54 K4 PRE64 requires delayed attention, diagnostics and fourfold")
    _check_q54_mode(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, delayed_attention)
    if k4:
        return _GENERATED_Q54_K4_COMPACT48_MODE if compact48 else _GENERATED_Q54_K4_PRE64_MODE
    if delayed_attention:
        return _GENERATED_Q54_DELAYED_ATTENTION_MODE
    if early_value:
        return _GENERATED_Q54_EARLY_VALUE_MODE
    if fourfold:
        return _GENERATED_Q54_FOURFOLD_MODE
    if rotation_parity:
        return _GENERATED_Q54_ROTATION_PARITY_MODE
    if diagnostics:
        return _GENERATED_Q54_BALANCED_MLP_MODE if balanced_mlp else _GENERATED_Q54_DIAGNOSTIC_MODE
    return _GENERATED_Q54_FRESH_TAIL_MODE if fresh_tail else _GENERATED_Q54_MODE


def _check_q54_mode(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value=False,
                    delayed_attention=False):
    # Delayed reduction at SSA133 requires the canonical value suffix, before
    # mode 7 moves three doublings ahead of the first window sum.
    if delayed_attention and not (fourfold and diagnostics
                                  and not (fresh_tail or balanced_mlp or rotation_parity or early_value)):
        raise ValueError("generated Q54 delayed attention requires full fourfold with diagnostics alone")
    if early_value and not fourfold:
        raise ValueError("generated Q54 early value requires fourfold")
    if fourfold and (not diagnostics or fresh_tail or balanced_mlp or rotation_parity):
        raise ValueError("generated Q54 fourfold requires full fixture and diagnostics alone")
    if diagnostics and not (fresh_tail or fourfold):
        raise ValueError("generated Q54 diagnostics require fresh tail")
    if balanced_mlp and not diagnostics:
        raise ValueError("generated Q54 balanced MLP requires diagnostics")
    if rotation_parity and fresh_tail:
        raise ValueError("generated Q54 rotation parity requires full fixture")


def run_roles(probe, fixture, *, reduced=False, projection_rotation=None, packed_plan=None, resident_kv=False,
              two_decodes=False, attention_block=None, evaluator_centered=False, unary=False, unary_dense=False, timeout=90,
              composed_attention=False, continuation_quote=None, continuation_evaluator_threads=4,
              resource_report=None, resources=None, post_mlp_42=False, identity_floor_42=False, rms_stage_42=None,
              rms_scratch_fd=None, deadline=None, composed_gain_42=None):
    """Collect terminal tiles after both role exits; caller owns any supplied scope."""
    if deadline is not None and resources is None:
        raise ValueError("an absolute role deadline requires shared resource supervision")
    if (type(continuation_evaluator_threads) is not int or continuation_evaluator_threads not in (1, 4)
            or (continuation_evaluator_threads != 4 and continuation_quote is None
                 and not (post_mlp_42 or identity_floor_42 or rms_stage_42 is not None
                          or composed_gain_42 is not None))):
        raise ValueError("one evaluator thread requires the native continuation profile")
    mode = ["--reduced"] if reduced else []
    if projection_rotation is not None:
        mode.append(f"--projection-rotation={projection_rotation}")
    if packed_plan is not None:
        if reduced or projection_rotation is not None:
            raise ValueError("packed plans use the full-size refresh profile")
        mode.append("--packed-inputs")
    if resident_kv:
        if packed_plan is None:
            raise ValueError("resident KV requires an admitted packed plan")
        mode.append("--resident-kv")
    if two_decodes:
        if packed_plan is None:
            raise ValueError("two decodes require admitted packed plans")
        mode.append("--two-decodes")
    retained_bytes = 0
    if evaluator_centered and attention_block is None:
        raise ValueError("evaluator-centered scores require a packed attention block")
    if attention_block is not None:
        heads, groups = attention_block
        if not (resident_kv and two_decodes and 2 <= heads <= 14 and heads % 2 == 0
                and 1 <= groups <= 2 and heads % groups == 0):
            raise ValueError("invalid resident packed attention block")
        mode.append(f"--attention-block={heads}:{groups}")
        if evaluator_centered:
            mode.append("--evaluator-centered")
        # Each RNS tower is 1 MiB (two 65536-coefficient polynomials).
        # Price raw K/V and an update per group plus the baseline anchor.
        cache_towers = groups * (BLOCK_SCORE_TOWERS + BLOCK_VALUE_TOWERS if evaluator_centered else 3 * 16)
        cache_towers += BLOCK_SCORE_TOWERS if evaluator_centered else 16
        # The dense projection keeps seven baby rotations and a running
        # sum. Each tile holds an accumulation and both outputs per phase.
        retained_bytes = (cache_towers + heads // 2 * (3 * (4 + 3) + 2) + 8 * 3) << 20
        if evaluator_centered:
            retained_bytes += BLOCK_WIDE_WORKING_ALLOWANCE
    if unary or unary_dense:
        if packed_plan is None or resident_kv or attention_block is not None or (unary and unary_dense):
            raise ValueError("unary operator requires its own packed plan")
        mode.append("--unary-dense" if unary_dense else "--unary-packed")
        retained_bytes = (UNARY_DENSE_WORKING_ALLOWANCE if unary_dense
                          else MAX_PACKED_VALUES * UNARY_INPUT_TOWERS << 20)
    if rms_stage_42 is not None:
        arm, phase, record = rms_stage_42
        if (arm not in ("eval", "identity", "rotate", "double", "forward", "reverse",
                        "gain-baseline", "gain-pre", "gain-post")
                or type(phase) is not int or phase not in (0, 1)
                or type(record) is not int or record not in (5, 21, 113, 114)
                or (arm not in ("eval", "identity") and record != 21)):
            raise ValueError("invalid generated RMS terminal selection")
        if (sys.platform != "darwin" or packed_plan is None or resources is None
                or continuation_evaluator_threads != 1 or reduced or projection_rotation is not None
                or resident_kv or two_decodes or attention_block is not None or evaluator_centered
                or unary or unary_dense or composed_attention or continuation_quote is not None
                or post_mlp_42 or identity_floor_42 or composed_gain_42 is not None
                or type(rms_scratch_fd) is not int or rms_scratch_fd < 3):
            raise ValueError("generated RMS selector requires isolated Darwin resource-supervised packed roles")
        mode.append(f"--rms-stage-42={arm}:{phase}:{record}")
    elif rms_scratch_fd is not None and composed_gain_42 is None:
        raise ValueError("generated RMS scratch descriptor requires the generated RMS selector")
    elif identity_floor_42:
        if (sys.platform != "darwin" or resources is None or continuation_evaluator_threads != 1
                or packed_plan is not None or reduced or projection_rotation is not None or resident_kv
                or two_decodes or attention_block is not None or evaluator_centered or unary or unary_dense
                or composed_attention or continuation_quote is not None or post_mlp_42 or composed_gain_42 is not None):
            raise ValueError("identity floor requires isolated Darwin resource-supervised roles")
        mode.append("--identity-floor-42-v1")
    elif post_mlp_42 or composed_gain_42 is not None:
        if (sys.platform != "darwin" or packed_plan is None or resources is None or continuation_evaluator_threads != 1
                or reduced or projection_rotation is not None or resident_kv or two_decodes
                or attention_block is not None or evaluator_centered or unary or unary_dense
                or composed_attention or continuation_quote is not None
                or (composed_gain_42 is not None and (
                    post_mlp_42 or composed_gain_42 not in COMPOSED_GAIN_ARMS
                    or type(rms_scratch_fd) is not int or rms_scratch_fd < 3))):
            raise ValueError("post-MLP 42 requires its own Darwin resource-supervised packed plan")
        mode.append("--post-mlp-42-bound-v2" if post_mlp_42 else f"--post-mlp-gain-42={composed_gain_42}")
    elif continuation_quote is not None:
        if (sys.platform != "darwin" or attention_block != (2, 1) or not composed_attention
                or packed_plan is None or reduced):
            raise ValueError("continuation requires Darwin and the composed two-head profile")
    elif resources is not None:
        raise ValueError("shared resource supervision requires the native continuation profile")
    if composed_attention:
        if attention_block is None or not evaluator_centered or unary or unary_dense:
            raise ValueError("composition requires evaluator-centered packed attention")
        mode.append("--continuation-43" if continuation_quote is not None else "--composed-attention")
        # The 131072 ring charges 2 MiB per ciphertext tower. Normalization's
        # admitted live-tower cap exceeds the projection/repack working sets.
        retained_bytes = (COMPOSED_NORMALIZATION_LIVE_TOWERS + cache_towers + 3 * heads) << 21
    evaluator_cmd = _refresh_role_command(probe, "refresh-evaluator-v1", (), mode)
    swapouts = None
    monitor = None
    linux_limit = not reduced and sys.platform != "darwin"
    if linux_limit:
        evaluator_cmd = _limited_command(evaluator_cmd, 7)
        _require_linux_headroom()
        swapouts = _swapout_pages()
    elif not reduced and resources is None:
        if continuation_quote is not None:
            quote = continuation_quote
        elif composed_attention:
            quote = refresh_memory_quote(COMPOSED_RSS_BASIS, 3 * len(fixture) + 2 * len(packed_plan) + retained_bytes)
        else:
            quote = (packed_refresh_memory_quote(len(fixture), len(packed_plan), retained_bytes=retained_bytes)
                     if packed_plan is not None else None)
        monitor = DarwinRefreshMemory(quote=quote)
    if resources is None:
        deadline = time.monotonic() + timeout
        launch = subprocess.Popen
    else:
        if deadline is None:
            deadline = resources.operation_deadline(timeout)

        def launch(*args, **kwargs):
            resources.remaining(deadline)
            return resources.launch(subprocess.Popen, *args, **kwargs)

    with _report_role_resources(monitor, resource_report) as owned, ExitStack() as pipes, ExitStack() as children:
        if monitor is not None:
            monitor.observe(launch=True)
        request_read, request_write = os.pipe()
        pipes.callback(os.close, request_read)
        pipes.callback(os.close, request_write)
        reply_read, reply_write = os.pipe()
        pipes.callback(os.close, reply_read)
        pipes.callback(os.close, reply_write)
        client_cmd = _refresh_role_command(probe, "refresh-client-v1", (request_write, reply_read), mode)
        if linux_limit:
            client_cmd = _limited_command(client_cmd, 1)
        evaluator_fds = ()
        if packed_plan is not None:
            plan = pipes.enter_context(TemporaryFile())
            plan.write(packed_plan)
            plan.seek(0)
            evaluator_fds = (plan.fileno(),)
            if rms_stage_42 is not None or composed_gain_42 is not None:
                evaluator_fds += (rms_scratch_fd,)
            mode_start = len(evaluator_cmd) - len(mode)
            evaluator_cmd[mode_start:mode_start] = map(str, evaluator_fds)
        if continuation_evaluator_threads == 1:
            evaluator_cmd.append("--evaluator-threads=1")
        evaluator = launch(
            evaluator_cmd, stdin=request_read, stdout=reply_write, pass_fds=evaluator_fds,
        )
        owned[1] = evaluator
        if resources is None:
            children.callback(_retire, evaluator, monitor, owned)
        client = launch(
            client_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            pass_fds=(request_write, reply_read),
        )
        owned[0] = client
        if resources is None:
            children.callback(_retire, client, monitor, owned)
        pipes.close()
        if resources is None:
            output = _collect(client, evaluator, fixture, deadline, monitor)
        else:
            # The client reads its fixture before keygen. Both processes are
            # registered and sampled before it receives any fixture bytes.
            output, _ = resources.communicate(client, fixture, timeout=resources.remaining(deadline))
            resources.communicate(evaluator, timeout=resources.remaining(deadline))
        if evaluator.returncode != 0 or client.returncode != 0:
            raise RuntimeError(f"refresh roles failed: client={client.returncode}, evaluator={evaluator.returncode}")
    if swapouts is not None and _swapout_pages() != swapouts:
        raise RuntimeError("swapouts changed during refresh")
    return output


@contextmanager
def _report_role_resources(monitor, report):
    owned = [None, None]
    try:
        yield owned
        if monitor is not None:
            monitor.observe(*owned)
    except Exception as error:
        if monitor is not None:
            _sample_failure_cleanup(monitor, owned)
            telemetry = {
                **monitor.report(),
                "status": "failed",
                "client_exit_code": owned[0].returncode if owned[0] is not None else None,
                "evaluator_exit_code": owned[1].returncode if owned[1] is not None else None,
            }
            if report is not None:
                report.update(telemetry)
            error.add_note("OpenFHE resource failure: " + json.dumps(telemetry, sort_keys=True))
        raise
    else:
        if monitor is not None and report is not None:
            report.update(monitor.report())


def _sample_failure_cleanup(monitor, owned):
    try:
        monitor.observe(*owned)
    except Exception:
        monitor.cleanup_sample_errors += 1


def _retire(process, monitor=None, owned=()):
    with process:
        if process.poll() is None:
            if monitor is not None:
                _sample_failure_cleanup(monitor, owned)
            process.kill()
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--reduced", action="store_true")
    args = parser.parse_args()
    slots = 256 if args.reduced else 4096
    length = 2 * 2 * slots * 8
    fixture = sys.stdin.buffer.read(length + 1)
    if len(fixture) != length:
        parser.error("wrong refresh fixture length")
    output = run_roles(args.probe.resolve(), fixture, reduced=args.reduced)
    if len(output) != 2 * slots * 8:
        parser.error("wrong refresh output length")
    sys.stdout.buffer.write(output)


if __name__ == "__main__":
    main()
