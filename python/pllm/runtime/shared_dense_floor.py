"""One-use dense Boolean comparison shares for bounded dealer domains."""

from __future__ import annotations

import secrets
from threading import Lock

from .shared_mpc import SharedMPCError

DENSE_BOOLEAN_MAX_BITS = 8


def dense_boolean_key_bytes(bits: int) -> int:
    if type(bits) is not int or not 1 <= bits <= DENSE_BOOLEAN_MAX_BITS:
        raise SharedMPCError("dense Boolean floor width is unsupported")
    return ((1 << bits) + 7) // 8


class _DenseBooleanShare:
    """A full packed table share which is retained until its sole query."""

    def __init__(self, session_id: str, gate_id: str, party: int, bits: int, body: bytes) -> None:
        if type(body) is not bytes or len(body) != dense_boolean_key_bytes(bits):
            raise SharedMPCError("dense Boolean key body has invalid size")
        self.session_id, self.gate_id, self.party, self.bits = session_id, gate_id, party, bits
        self._body: bytes | None = body
        self._lock = Lock()

    def __reduce_ex__(self, _):
        raise TypeError("dense Boolean keys cannot be copied or serialized")

    @property
    def key_bytes(self) -> int:
        return dense_boolean_key_bytes(self.bits)

    @property
    def expanded_bytes(self) -> int:
        return len(self._body) if self._body is not None else 0

    def cancel(self) -> None:
        with self._lock:
            self._body = None

    def _take_body(self) -> bytes:
        with self._lock:
            body, self._body = self._body, None
        if body is None:
            raise SharedMPCError("dense Boolean key is unavailable")
        return body

    def less_than_share(self, public_value: int) -> int:
        # For a split equality slot the same interface reads the equality
        # table. The admitted key's position specifies its predicate.
        body = self._take_body()
        if type(public_value) is not int or not 0 <= public_value < 1 << self.bits:
            raise SharedMPCError("dense Boolean key public query is invalid")
        return (body[public_value // 8] >> (public_value % 8)) & 1


def _dense_boolean_keys(
    session_id: str, gate_id: str, point: int, bits: int, *, equality: bool = False,
) -> tuple[_DenseBooleanShare, _DenseBooleanShare]:
    size = dense_boolean_key_bytes(bits)
    if not 0 <= point < 1 << bits:
        raise SharedMPCError("dense Boolean key point is outside its domain")
    truth = (1 << point) if equality else (1 << point) - 1
    # Independent uniform bits for every entry and every predicate, even when
    # two predicates use the same limb. Each table alone is uniform.
    first = secrets.token_bytes(size)
    second = (int.from_bytes(first, "little") ^ truth).to_bytes(size, "little")
    return (
        _DenseBooleanShare(session_id, gate_id, 0, bits, first),
        _DenseBooleanShare(session_id, gate_id, 1, bits, second),
    )
