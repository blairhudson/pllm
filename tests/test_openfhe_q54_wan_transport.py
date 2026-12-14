"""Exercise generated Mode 8 pipe custody and pacing without native roles."""
from contextlib import nullcontext
from fcntl import F_DUPFD_CLOEXEC, fcntl
from hashlib import blake2b, sha256
import os
import select
from types import SimpleNamespace

import pytest

from examples.benchmarks import openfhe_refresh_roles as roles
from pllm.deployment import WanConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime import native_wan
from pllm.runtime.native_wan import CHUNK_BYTES, READ_CHUNK_BYTES, SharedPacer


_MODE = roles._GENERATED_Q54_DELAYED_ATTENTION_MODE
_FLAGS = dict(diagnostics=True, fourfold=True, delayed_attention=True)
_PARTIES = ("client", "evaluator")


class _Peer:
    """Scripted role owning duplicates of only its inherited pipe ends."""

    def __init__(self, fd_floor, **fds):
        # A real child owns a separate fd table. Keep fake child copies out
        # of the parent's numeric range so lease retirement can be checked.
        self.fds = {key: fcntl(fd, F_DUPFD_CLOEXEC, fd_floor) for key, fd in fds.items()}
        for fd in self.fds.values():
            os.set_blocking(fd, False)
        self.inputs = {key: bytearray() for key in fds}
        self.sent = dict.fromkeys(fds, 0)

    def close(self, channel):
        if channel in self.fds:
            os.close(self.fds.pop(channel))

    def receive(self, channel):
        if channel not in self.fds:
            return
        try:
            data = os.read(self.fds[channel], 8192)
        except BlockingIOError:
            return
        if not data:
            self.close(channel)
        self.inputs[channel].extend(data)

    def send(self, channel, data, *, limit=None):
        if channel not in self.fds:
            return
        sent = self.sent[channel]
        end = len(data) if limit is None else limit
        if sent == end:
            return
        try:
            sent += os.write(self.fds[channel], data[sent:min(end, sent + 8192)])
        except BlockingIOError:
            return
        self.sent[channel] = sent
        if sent == len(data):
            self.close(channel)


class _PipeRun:
    """Use real pipe readiness with a deterministic clock and fake role launches."""

    policy = SimpleNamespace(interval_seconds=0.005)
    fixture = b"local fixture" * 1792
    request = bytes(range(256)) * 512
    reply = bytes(reversed(range(256))) * 448
    result = bytes(roles._q54_result_layout(_MODE)[1])
    offer_bytes = READ_CHUNK_BYTES * 3 + 17
    reply_before_ack_bytes = READ_CHUNK_BYTES * 4 + 31

    def __init__(self, monkeypatch, fault):
        self.fault = fault
        self.now = 0.0
        self.waits = []
        self.history = []
        self.peers = {}
        self.acknowledged = []
        self.parent_fds = []
        self.child_pipe_fds = set()
        self.nonblocking_fds = set()
        self.wan_sinks = {}
        self.wan_origins = set()
        self.hangups = set()
        self.read_after_hangup = set()
        self.forwarded = {}
        self.read_retries = set()
        self.write_retries = set()
        self.held_writer = None
        self.custody_incomplete = False
        self._scopefull = SimpleNamespace(incomplete=False)

        clock = SimpleNamespace(monotonic=lambda: self.now)
        monkeypatch.setattr(native_wan, "time", clock)
        monkeypatch.setattr(roles, "time", clock)
        monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))

        class ParentOS:
            def __getattr__(self, name):
                return getattr(os, name)

        parent_os = ParentOS()
        monkeypatch.setattr(roles, "os", parent_os)
        parent_os.pipe = self.pipe
        parent_os.write = self.write
        parent_os.read = self.read
        parent_os.set_blocking = self.set_blocking

        class Poll:
            def __init__(poll):
                poll.impl = select.poll()
                poll.register = poll.impl.register
                poll.unregister = poll.impl.unregister

            def poll(poll, timeout_ms):
                assert timeout_ms > 0
                ready = poll.impl.poll(0)
                self.hangups.update(fd for fd, events in ready if events & select.POLLHUP)
                if not ready:
                    self.waits.append(timeout_ms)
                    self.now += timeout_ms / 1000
                return ready

        select_api = {name: getattr(select, name) for name in dir(select) if name.startswith("POLL")}
        monkeypatch.setattr(roles, "select", SimpleNamespace(poll=Poll, **select_api))

        self.pacer = SharedPacer(BENCHMARK_WAN, _PARTIES)
        reserve = self.pacer.try_reserve

        def record(source, destination, size):
            wait = reserve(source, destination, size)
            if not wait:
                self.history.append((self.now, source, destination, size))
            return wait

        monkeypatch.setattr(self.pacer, "try_reserve", record)

    def pipe(self):
        read, write = os.pipe()
        self.parent_fds.extend((read, write))
        return read, write

    def set_blocking(self, fd, blocking):
        if not blocking:
            self.nonblocking_fds.add(fd)
        os.set_blocking(fd, blocking)

    def read(self, fd, size):
        if fd in self.wan_origins:
            assert size == READ_CHUNK_BYTES
            if fd not in self.read_retries:
                self.read_retries.add(fd)
                raise BlockingIOError()
        data = os.read(fd, size)
        if data and fd in self.hangups:
            self.read_after_hangup.add(fd)
        return data

    def write(self, fd, data):
        if fd not in self.wan_sinks:
            return os.write(fd, data)
        direction = self.wan_sinks[fd]
        # Force a retry on a charged chunk, then force partial writes.
        assert 0 < len(data) <= READ_CHUNK_BYTES
        before = self.forwarded.get(direction, 0)
        assert before + len(data) <= self.pacer.links[direction]
        if fd not in self.write_retries:
            self.write_retries.add(fd)
            raise BlockingIOError()
        written = os.write(fd, data[:997])
        self.forwarded[direction] = before + written
        return written

    def launch(self, popen, argv, *, stdin, stdout, stderr, pass_fds, exact_exit_deadline):
        self.remaining(exact_exit_deadline)
        pipe_fds = set(pass_fds).union((stdin, stdout)).intersection(self.parent_fds)
        assert all(os.get_blocking(fd) for fd in pipe_fds)
        self.child_pipe_fds.update(pipe_fds)
        fd_floor = max(self.parent_fds) + 1
        if argv[1] == "refresh-evaluator-v1":
            _, _, request, reply = pass_fds
            assert argv[2:6] == list(map(str, pass_fds))
            peer = self.peers["evaluator"] = _Peer(fd_floor, request=request, reply=reply)
            if self.fault == "broken_request":
                peer.close("request")
            elif self.fault == "hold_reply":
                # Simulate an extra live writer after both children retire.
                self.held_writer = fcntl(reply, F_DUPFD_CLOEXEC, fd_floor)
        else:
            if self.fault == "launch":
                raise RuntimeError("client launch failed")
            request, reply = pass_fds
            assert argv[2:4] == list(map(str, pass_fds))
            peer = self.peers["client"] = _Peer(fd_floor, fixture=stdin, result=stdout, request=request, reply=reply)
            # The split request and reply each own a distinct pair of parent ends.
            (_, request_sink, reply_read, reply_sink, request_origin, request_write,
             reply_origin, _, fixture_read, _, _, result_write) = self.parent_fds
            assert (request, reply, stdin, stdout) == (request_write, reply_read, fixture_read, result_write)
            self.wan_origins = {request_origin, reply_origin}
            self.wan_sinks = {request_sink: "client->evaluator", reply_sink: "evaluator->client"}
        return peer

    def remaining(self, deadline):
        if self.now >= deadline:
            raise TimeoutError("work deadline")
        return deadline - self.now

    def check(self, *, deadline):
        self.remaining(deadline)
        if len(self.peers) != 2:
            return
        client, evaluator = self.peers["client"], self.peers["evaluator"]
        client.receive("fixture")
        client.receive("reply")
        evaluator.receive("request")
        # The client can send an offer while it reads its local fixture.
        # It must see the reply prefix before sending the request tail and
        # ACK. The evaluator sends its final reply only after request EOF.
        if client.inputs["fixture"]:
            reply_ready = len(client.inputs["reply"]) >= self.reply_before_ack_bytes
            client.send("request", self.request, limit=None if reply_ready else self.offer_bytes)
        if len(evaluator.inputs["request"]) >= self.offer_bytes:
            request_eof = "request" not in evaluator.fds
            evaluator.send("reply", self.reply, limit=None if request_eof else self.reply_before_ack_bytes)
        if "reply" not in client.fds or (self.fault == "hold_reply" and client.inputs["reply"] == self.reply):
            client.close("reply")
            client.send("result", self.result)

    def acknowledge_child_exit(self, peer, *, deadline):
        self.remaining(deadline)
        if peer.fds:
            return None
        self.acknowledged.append(peer)
        return 3 if self.fault == "child_exit" else 0

    def run(self, tmp_path, *, deadline=1.0):
        plan = tmp_path / "plan"
        plan.write_bytes(b"unchanged provider plan")
        data = plan.read_bytes()
        pin = len(data), sha256(data).hexdigest(), blake2b(data, digest_size=32).hexdigest()
        with roles._generated_q54_scratch(tmp_path, self) as scratch:
            try:
                return roles._measure_generated_q54_roles(
                    "fake probe", self.fixture, plan, scratch, pin, 0, self, deadline,
                    wan_pacer=self.pacer, **_FLAGS,
                )
            finally:
                assert not self.custody_incomplete
                assert self.nonblocking_fds.isdisjoint(self.child_pipe_fds)
                for fd in self.parent_fds:
                    with pytest.raises(OSError):
                        os.fstat(fd)
                for peer in self.peers.values():
                    for channel in list(peer.fds):
                        peer.close(channel)
                if self.held_writer is not None:
                    os.close(self.held_writer)


def test_q54_relay_paces_both_directions_once_and_drains_to_eof(tmp_path, monkeypatch):
    run = _PipeRun(monkeypatch, None)
    assert run.run(tmp_path) == run.result + b"\0"
    client, evaluator = run.peers["client"], run.peers["evaluator"]
    assert client.inputs["fixture"] == run.fixture
    assert client.inputs["reply"] == run.reply
    assert evaluator.inputs["request"] == run.request
    assert set(run.acknowledged) == {client, evaluator}
    assert run.read_retries == run.wan_origins
    assert run.read_after_hangup == run.wan_origins
    assert run.write_retries == set(run.wan_sinks)
    assert run.waits
    sample = run.pacer.snapshot()
    assert sample["directed_stream_bytes"] == {
        "client->evaluator": len(run.request), "evaluator->client": len(run.reply),
    }
    assert run.forwarded == sample["directed_stream_bytes"]
    assert sample["client_stream_bytes"] == len(run.request) + len(run.reply)
    for source, size in zip(_PARTIES, (len(run.request), len(run.reply)), strict=True):
        total = 0
        events = [(0, 0)]
        for when, origin, _, count in run.history:
            if origin == source:
                total += count
                events.append((when, total))
        assert total == size
        for index, (start, before) in enumerate(events):
            for end, after in events[index:]:
                assert after - before <= (end - start) * 5_000_000 + CHUNK_BYTES + 1


@pytest.mark.parametrize(("fault", "deadline", "error", "message"), [
    ("launch", 1.0, RuntimeError, "client launch failed"),
    ("broken_request", 1.0, OSError, "relay pipe failed|Broken pipe"),
    ("child_exit", 1.0, RuntimeError, "exit status"),
    ("hold_reply", 0.2, TimeoutError, "work deadline"),
    (None, 0.001, TimeoutError, "work deadline"),
])
def test_q54_relay_fails_closed_and_retires_parent_fds(tmp_path, monkeypatch, fault, deadline, error, message):
    run = _PipeRun(monkeypatch, fault)
    with pytest.raises(error, match=message):
        run.run(tmp_path, deadline=deadline)
    if fault == "hold_reply":
        assert len(run.acknowledged) == 2
        assert run.peers["client"].sent["result"] == len(run.result)
    elif fault is None:
        assert not run.history
        assert run.waits == [1]


@pytest.mark.parametrize("fault", ("legacy", "parties", "profile", "rate", "links", "bucket"))
def test_q54_wan_rejects_invalid_mode_profile_or_nonempty_ledger(fault):
    conditions = WanConditions(upload_mbps=20) if fault == "profile" else BENCHMARK_WAN
    pacer = SharedPacer(conditions, ("client", "inference") if fault == "parties" else _PARTIES)
    bucket = pacer.buckets["client", "upload"]
    if fault == "rate":
        bucket["rate"] += 1
    elif fault == "links":
        pacer.links["client->evaluator"] = 1
    elif fault == "bucket":
        bucket["bytes"] = 1
    with pytest.raises(ValueError, match="WAN requires"):
        roles._validate_q54_wan_pacer(pacer, roles._GENERATED_Q54_MODE if fault == "legacy" else _MODE)


def test_q54_wan_prices_extra_pipes_and_passes_pacer_only_when_enabled(monkeypatch):
    from examples.benchmarks import openfhe_ckks_continuation as ckks
    from examples.benchmarks import openfhe_fixed_upstream as upstream
    from examples.benchmarks import openfhe_six_row_comparison as comparison

    class Comparison:
        def _delayed_launch(self, fixture):
            return nullcontext(object())

        def _delayed_role_quote(self):
            return quote

    monkeypatch.setattr(comparison, "SixRowComparison", Comparison)
    monkeypatch.setattr(upstream, "_require_generated_payload", lambda *args: None)
    monkeypatch.setattr(ckks, "ckks_resource_policy", lambda memory: memory)
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "_check_generated_q54_disk", lambda *args: None)
    resources = SimpleNamespace(policy=object(), observe=lambda **kwargs: None)
    quote = {"memory": resources.policy, "minimum_scratch_disk_bytes": 0,
             "common_bytes": {"pipe_buffers": 3 << 20, "client_slot_workspace": 1 << 20}}
    calls = []

    def measure(*args, **kwargs):
        calls.append(kwargs)
        return bytes(roles._q54_result_layout(_MODE)[1] + 1)

    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    pacer = SharedPacer(BENCHMARK_WAN, _PARTIES)

    def run(**options):
        return roles._run_generated_q54_roles(
            "fake probe", b"fixture", "plan", 5, quote=quote, resources=resources, deadline=1,
            assessment_bytes=0, _comparison=Comparison(), **_FLAGS, **options,
        )

    run()
    assert calls == [_FLAGS]
    required = 6 * (512 << 10) + roles._Q54_IO_CHUNK + (8 << 10) + 2 * READ_CHUNK_BYTES
    quote["common_bytes"]["pipe_buffers"] = required - 1
    with pytest.raises(ValueError, match="buffers exceed"):
        run(wan_pacer=pacer)
    assert calls == [_FLAGS]
    quote["common_bytes"]["pipe_buffers"] = required
    run(wan_pacer=pacer)
    assert calls[-1] == dict(**_FLAGS, wan_pacer=pacer)
