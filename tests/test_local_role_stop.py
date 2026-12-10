import asyncio
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from pllm.runtime import _local_role_stop as stop
from pllm.runtime import servers


pytestmark = pytest.mark.skipif(os.name != "posix", reason="inherited POSIX socketpair")


def deadline():
    return time.monotonic() + 2


@pytest.fixture
def owner():
    parent = stop.LocalRoleStop()
    try:
        yield parent
    finally:
        parent.close()


def spawn_double(parent, *, raw=False):
    fd, binding = parent.child_launch()
    inherited = os.dup(fd)
    child = socket.socket(fileno=inherited) if raw else stop.LocalRoleStopChild.adopt(inherited, binding)
    parent.spawned()
    return child, binding


def test_exec_round_trip(owner):
    fd, binding = owner.child_launch()
    assert not os.get_inheritable(fd)
    source = Path(stop.__file__).resolve().parents[2]
    child_code = """
import os
import sys
import time
from pllm.runtime._local_role_stop import LocalRoleStopChild

fd = int(sys.argv[1])
child = LocalRoleStopChild.adopt(fd, bytes.fromhex(sys.argv[2]))
assert not os.get_inheritable(fd)
deadline = time.monotonic() + 5
child.receive_stop(deadline)
child.acknowledge_drain(deadline)
assert child.fileno() == -1
"""
    env = {**os.environ, "PYTHONPATH": str(source)}
    with subprocess.Popen([sys.executable, "-c", child_code, str(fd), binding.hex()],
                          env=env, pass_fds=(fd,)) as child:
        owner.spawned()
        try:
            owner.request_stop(deadline())
            owner.receive_ack(deadline())
            assert child.wait(timeout=2) == 0
        finally:
            if child.poll() is None:
                child.kill()
    assert owner.fileno() == -1
    with pytest.raises(stop.LocalRoleStopError, match="out of order"):
        owner.request_stop(deadline())


class ShortIO:
    def __init__(self, channel):
        self.channel = channel

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def send(self, data):
        return self.channel.send(data[:3])

    def recv(self, size):
        return self.channel.recv(min(size, 2))


def test_round_trip_with_partial_reads_and_writes(owner, monkeypatch):
    child, _ = spawn_double(owner)
    try:
        monkeypatch.setattr(owner, "_channel", ShortIO(owner._channel))
        monkeypatch.setattr(child, "_channel", ShortIO(child._channel))
        with pytest.raises(stop.LocalRoleStopError, match="out of order"):
            child.acknowledge_drain(deadline())
        owner.request_stop(deadline())
        child.receive_stop(deadline())
        child.acknowledge_drain(deadline())
        owner.receive_ack(deadline())
        assert owner.fileno() == child.fileno() == -1
        with pytest.raises(stop.LocalRoleStopError, match="out of order"):
            child.acknowledge_drain(deadline())
    finally:
        child.close()


@pytest.mark.parametrize("case", ["stale", "wrong-kind", "truncated", "trailing", "empty"])
def test_supervisor_refuses_invalid_ack(owner, case):
    raw, binding = spawn_double(owner, raw=True)
    with raw:
        owner.request_stop(deadline())
        frame = stop._ACK + binding
        if case == "stale":
            with_binding = stop.LocalRoleStop()
            try:
                _, previous = with_binding.child_launch()
                assert previous != binding
                frame = stop._ACK + previous
            finally:
                with_binding.close()
        elif case == "wrong-kind":
            frame = stop._STOP + binding
        elif case == "truncated":
            frame = frame[:-1]
        elif case == "trailing":
            frame += b"x"
        elif case == "empty":
            frame = b""
        raw.sendall(frame)
        raw.shutdown(socket.SHUT_WR)
        with pytest.raises(stop.LocalRoleStopError):
            owner.receive_ack(deadline())
        assert owner.fileno() == -1
        with pytest.raises(stop.LocalRoleStopError, match="out of order"):
            owner.receive_ack(deadline())


def test_incomplete_ack_times_out_and_cannot_be_retried(owner):
    raw, binding = spawn_double(owner, raw=True)
    with raw:
        owner.request_stop(deadline())
        raw.sendall(stop._ACK + binding)  # Missing end-of-frame half-close.
        with pytest.raises(TimeoutError):
            owner.receive_ack(time.monotonic() + 0.03)
        assert owner.fileno() == -1
        with pytest.raises(stop.LocalRoleStopError, match="out of order"):
            owner.receive_ack(deadline())


def test_child_timeout_closes_child_descriptor(owner):
    child, _ = spawn_double(owner)
    with pytest.raises(TimeoutError):
        child.receive_stop(time.monotonic() + 0.03)
    assert child.fileno() == -1
    with pytest.raises(OSError):
        owner.request_stop(deadline())
    assert owner.fileno() == -1


def test_child_rejects_wrong_spawn_binding(owner):
    fd, binding = owner.child_launch()
    wrong_binding = bytes([binding[0] ^ 1]) + binding[1:]
    child = stop.LocalRoleStopChild.adopt(os.dup(fd), wrong_binding)
    try:
        owner.spawned()
        owner.request_stop(deadline())
        with pytest.raises(stop.LocalRoleStopError, match="invalid.*frame"):
            child.receive_stop(deadline())
        assert child.fileno() == -1
        with pytest.raises(stop.LocalRoleStopError, match="truncated"):
            owner.receive_ack(deadline())
        assert owner.fileno() == -1
    finally:
        child.close()


def test_close_before_spawn_retires_both_descriptors(owner):
    fd, _ = owner.child_launch()
    owner.close()
    owner.close()
    assert owner.fileno() == -1
    with pytest.raises(OSError):
        os.fstat(fd)
    with pytest.raises(stop.LocalRoleStopError, match="out of order"):
        owner.child_launch()


def test_adopt_closes_invalid_endpoint():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        fd = os.dup(listener.fileno())
        with pytest.raises(stop.LocalRoleStopError, match="invalid.*endpoint"):
            stop.LocalRoleStopChild.adopt(fd, b"x" * stop._BINDING_BYTES)
        with pytest.raises(OSError):
            os.fstat(fd)


def test_async_listener_only_times_out_after_first_byte(owner):
    child, _ = spawn_double(owner)

    async def exchange():
        listener = asyncio.create_task(child.wait_for_stop(0.01))
        await asyncio.sleep(0.03)
        assert not listener.done()
        owner.request_stop(deadline())
        await asyncio.wait_for(listener, timeout=2)
        child.acknowledge_drain(deadline())
        owner.receive_ack(deadline())

    try:
        asyncio.run(exchange())
    finally:
        child.close()


@pytest.mark.parametrize("outcome", ["clean", "held_reply", "drain_error", "lifespan_error"])
def test_owned_python_server_requires_drain_and_lifespan(outcome):
    channel = stop.LocalRoleStop()
    fd, binding = channel.child_launch()
    raw = object.__new__(servers.UsagePopen)
    owner = servers._RoleProcessOwner("dealer", False, raw, servers._RoleStopOwner(channel))
    child_code = """
import asyncio
from contextlib import asynccontextmanager, nullcontext
import sys
from starlette.applications import Starlette
import uvicorn
from pllm.runtime._local_role_stop import LocalRoleStopChild
from pllm.runtime.delegated_worker import _Reservation
from pllm.runtime.fss_worker import _RoleDrain, _run_local_graceful

channel = LocalRoleStopChild.adopt(int(sys.argv[1]), bytes.fromhex(sys.argv[2]))
drain = _RoleDrain()
startup = uvicorn.Server.startup

async def report_ready(server, sockets=None):
    await startup(server, sockets)
    assert server.started
    print("ready", flush=True)

uvicorn.Server.startup = report_ready

@asynccontextmanager
async def lifespan(app):
    reservation = _Reservation(nullcontext(), observe_release=True)
    drain.observe(reservation)
    reply = reservation.lease()
    yield
    reservation.close()
    if sys.argv[3] != "held_reply":
        reply.close()
    await asyncio.sleep(0)
    drain.attempts = 1
    drain.drained = int(sys.argv[3] != "drain_error")
    drain.finish()
    if sys.argv[3] == "lifespan_error":
        raise RuntimeError("failed lifespan")

try:
    _run_local_graceful(Starlette(lifespan=lifespan), channel, drain,
                        host="127.0.0.1", port=0, log_level="critical")
finally:
    channel.close()
"""
    env = {**os.environ, "PYTHONPATH": str(Path(stop.__file__).resolve().parents[2])}
    try:
        process = servers._spawn_role_process(
            [sys.executable, "-c", child_code, str(fd), binding.hex(), outcome],
            environment=env, stdout=subprocess.PIPE, pass_fds=(fd,),
            _owner=owner, _supervised=False)
        assert process is raw
        channel.spawned()
        assert select.select([process.stdout], [], [], 5)[0]
        assert process.stdout.readline() == b"ready\n"
        servers._stop_role_processes([process], _owners=[owner])
        assert owner.stop.graceful is (outcome == "clean")
        assert channel.fileno() == -1
    finally:
        channel.close()
        if getattr(raw, "_child_created", False):
            if raw.poll() is None:
                raw.kill()
            raw.wait(timeout=2)
            raw.stdout.close()


def test_stop_sends_to_every_exact_owner_before_wait_and_failure_is_sticky():
    events = []
    owners = []
    processes = []
    for role, result in (("dealer", "missing-ack"), ("worker_a", "uncertain-reap"),
                         ("worker_b", "zero")):
        def ack(_, role=role, result=result):
            events.append(("ack", role))
            if result == "missing-ack":
                raise TimeoutError("no ack")

        process = SimpleNamespace(
            poll=lambda: None, wait=lambda **_: 0,
            final_usage=lambda result=result: {"coverage": "unknown" if result == "uncertain-reap"
                                               else "os_process_exit", "normal_exit": True},
        )
        endpoint = SimpleNamespace(
            request_stop=lambda _, *, nonblocking, role=role: events.append(("stop", role)),
            receive_ack=ack, close=lambda: None,
        )
        processes.append(process)
        owners.append(servers._RoleProcessOwner(role, False, process, servers._RoleStopOwner(endpoint)))

    servers._stop_role_channels(owners, processes, deadline(), None)
    assert events[:3] == [("stop", owner.role) for owner in owners]
    assert [owner.stop.graceful for owner in owners] == [False, False, True]
    for owner in owners:
        owner.stop.channel.receive_ack = lambda _: None
    servers._stop_role_channels(owners, processes, deadline(), None)
    assert len(events) == 6
    assert [owner.stop.graceful for owner in owners] == [False, False, True]


def test_signal_fallback_reap_cannot_become_graceful():
    events = []
    process = SimpleNamespace(returncode=None)
    process.terminate = lambda: (events.append("term"), setattr(process, "returncode", 0))
    process.poll = lambda: process.returncode
    process.wait = lambda **_: process.returncode

    def no_ack(_):
        raise TimeoutError("stop acknowledgement lost")

    endpoint = SimpleNamespace(request_stop=lambda *a, **kw: events.append("stop"),
                               receive_ack=no_ack, close=lambda: None)
    owner = servers._RoleProcessOwner("dealer", True, process, servers._RoleStopOwner(endpoint))
    servers._stop_role_processes([process], _owners=[owner])
    servers._stop_role_processes([process], _owners=[owner])
    assert events == ["stop", "term"]
    assert process.returncode == 0 and owner.stop.graceful is False
