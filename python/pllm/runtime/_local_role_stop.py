"""Private, one-use stop exchange for an owned local subprocess.

The supervisor must bind each pair to the exact process it spawns. An ACK
only proves the exchange; the child must verify drain before issuing it and
the supervisor must independently reap the same process.
"""

import asyncio
import math
import os
import secrets
import socket
import time
from contextlib import suppress


_STOP = b"LRS1S"
_ACK = b"LRS1A"
_BINDING_BYTES = 16
ENV = "PLLM_LOCAL_ROLE_STOP"


class LocalRoleStopError(RuntimeError):
    """Invalid or out-of-order local role stop exchange."""


def _arm(channel, deadline):
    if not math.isfinite(deadline):
        raise ValueError("local role stop needs a finite monotonic deadline")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("local role stop deadline expired")
    channel.settimeout(remaining)


class _Endpoint:
    """Single-owner endpoint; callers serialize access."""

    def __init__(self, channel, binding, phase):
        self._channel = channel
        self._binding = binding
        self._phase = phase

    def fileno(self):
        return self._channel.fileno()

    def close(self):
        self._phase = "closed"
        self._channel.close()

    def _require(self, phase):
        if self._phase != phase:
            raise LocalRoleStopError("local role stop exchange out of order")

    def _send(self, kind, deadline, *, nonblocking=False):
        remaining = memoryview(kind + self._binding)
        while remaining:
            _arm(self._channel, deadline)
            if nonblocking:
                self._channel.setblocking(False)
            count = self._channel.send(remaining)
            if not count:
                raise LocalRoleStopError("short local role stop write")
            remaining = remaining[count:]
        _arm(self._channel, deadline)
        self._channel.shutdown(socket.SHUT_WR)

    def _receive(self, kind, deadline):
        expected = kind + self._binding
        frame = bytearray()
        while len(frame) < len(expected):
            _arm(self._channel, deadline)
            part = self._channel.recv(len(expected) - len(frame))
            if not part:
                raise LocalRoleStopError("truncated local role stop frame")
            frame.extend(part)
        if frame != expected:
            raise LocalRoleStopError("invalid local role stop frame")
        # Each direction carries exactly one frame, then a write half-close.
        _arm(self._channel, deadline)
        if self._channel.recv(1):
            raise LocalRoleStopError("trailing local role stop data")
        _arm(self._channel, deadline)


class LocalRoleStop(_Endpoint):
    """Supervisor endpoint; one pair and random binding per spawn."""

    def __init__(self):
        binding = secrets.token_bytes(_BINDING_BYTES)
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        super().__init__(parent, binding, "launch")
        self._child = child

    def child_launch(self):
        """Return (fd, binding) for this role's pass_fds and private launch metadata."""
        self._require("launch")
        return self._child.fileno(), self._binding

    def spawned(self):
        """Drop the supervisor copy of the inherited endpoint after spawn."""
        self._require("launch")
        self._child.close()
        self._phase = "ready"

    def request_stop(self, deadline, *, nonblocking=False):
        """Send before waiting for any role; deadline is absolute monotonic time."""
        self._require("ready")
        try:
            self._send(_STOP, deadline, nonblocking=nonblocking)
        except BaseException:
            self.close()
            raise
        self._phase = "requested"

    def receive_ack(self, deadline):
        self._require("requested")
        try:
            self._receive(_ACK, deadline)
        finally:
            self.close()

    def close(self):
        try:
            self._child.close()
        finally:
            super().close()


class LocalRoleStopChild(_Endpoint):
    """Child endpoint adopted from the exact inherited descriptor."""

    @classmethod
    def adopt(cls, fd, binding):
        if type(fd) is not int or not 3 <= fd < 1 << 31:
            raise LocalRoleStopError("invalid local role stop descriptor")
        channel = None
        try:
            channel = socket.socket(fileno=fd)
            if (type(binding) is not bytes or len(binding) != _BINDING_BYTES
                    or channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM
                    or channel.getsockname() != "" or channel.getpeername() != ""):
                raise LocalRoleStopError("invalid local role stop endpoint")
            channel.set_inheritable(False)
            return cls(channel, binding, "ready")
        except BaseException:
            if channel is None:
                with suppress(OSError):
                    os.close(fd)
            else:
                channel.close()
            raise

    def receive_stop(self, deadline):
        self._require("ready")
        try:
            self._receive(_STOP, deadline)
        except BaseException:
            self.close()
            raise
        self._phase = "requested"

    async def wait_for_stop(self, frame_seconds):
        """Wait indefinitely for the first byte; bound the rest of the frame."""
        self._require("ready")
        loop = asyncio.get_running_loop()
        self._channel.setblocking(False)
        try:
            frame = await loop.sock_recv(self._channel, 1)
            if not frame:
                raise LocalRoleStopError("truncated local role stop frame")
            expected = _STOP + self._binding
            async with asyncio.timeout(frame_seconds):
                while len(frame) < len(expected):
                    part = await loop.sock_recv(self._channel, len(expected) - len(frame))
                    if not part:
                        raise LocalRoleStopError("truncated local role stop frame")
                    frame += part
                if frame != expected or await loop.sock_recv(self._channel, 1):
                    raise LocalRoleStopError("invalid local role stop frame")
        except BaseException:
            self.close()
            raise
        self._phase = "requested"

    def acknowledge_drain(self, deadline):
        """Call only after the child has independently verified drain."""
        self._require("requested")
        try:
            self._send(_ACK, deadline)
        finally:
            self.close()
