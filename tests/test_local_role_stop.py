import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest

from pllm.runtime import _local_role_stop as stop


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
