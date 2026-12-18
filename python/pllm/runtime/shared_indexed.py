"""One-time masked cyclic indexing into public integer tables."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import prod
from threading import Lock

import numpy as np

from .shared_mpc import (
    ExactSessionAdmission,
    SharedMPCError,
    _bounded_elements,
    _random_ring,
    _ring_array,
    _shape,
)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class IndexedTableRow:
    """Values on a certified inclusive interval starting at ``origin``."""

    origin: int
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.origin) is not int or type(self.values) is not tuple
            or not 1 <= len(self.values) <= 1024
            or not -(1 << 63) <= self.origin <= (1 << 63) - len(self.values)
            or any(type(value) is not int or not -(1 << 63) <= value < 1 << 63 for value in self.values)
        ):
            raise SharedMPCError("indexed lookup row is invalid")

    @property
    def domain(self) -> int:
        return 1 << (len(self.values) - 1).bit_length()


@dataclass(frozen=True, slots=True)
class IndexedLookup:
    """One independently masked index per batch, head, and row."""

    operation_id: str
    shape: tuple[int, int, int, int]
    input_scale: int
    output_scale: int
    rows: tuple[IndexedTableRow, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not 0 < len(self.operation_id.encode()) <= 128
            or len(shape) != 4 or shape[-1] != 1 or type(self.rows) is not tuple
            or len(self.rows) != shape[2] or any(not isinstance(row, IndexedTableRow) for row in self.rows)
            or any(type(scale) is not int or scale < 1 for scale in (self.input_scale, self.output_scale))
        ):
            raise SharedMPCError("indexed lookup geometry is invalid")
        _bounded_elements(shape, 16_384)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.cyclic-public-table.v1", shape, self.input_scale, self.output_scale,
            [(row.origin, row.domain, row.values) for row in self.rows],
        ]))

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def key_bytes(self) -> int:
        return 8 * prod(self.shape[:2]) * sum(row.domain for row in self.rows)

    @property
    def body_bytes(self) -> int:
        return self.key_bytes + 8 * self.elements


@dataclass(frozen=True, slots=True)
class IndexedLookupSchedule:
    base_graph_digest: str
    stages: tuple[tuple[IndexedLookup, ...], ...]
    graph_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            type(self.base_graph_digest) is not str or len(self.base_graph_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.base_graph_digest)
            or type(self.stages) is not tuple or not 1 <= len(self.stages) <= 4096
            or any(type(stage) is not tuple or any(not isinstance(slot, IndexedLookup) for slot in stage)
                   for stage in self.stages)
        ):
            raise SharedMPCError("indexed lookup schedule is invalid")
        names = [slot.operation_id for stage in self.stages for slot in stage]
        if not 1 <= len(names) <= 4096 or len(set(names)) != len(names):
            raise SharedMPCError("indexed lookup schedule has empty or duplicated operations")
        object.__setattr__(self, "graph_digest", _digest([
            "pllm.cyclic-public-table-schedule.v1", self.base_graph_digest,
            [[(slot.operation_id, slot.fingerprint) for slot in stage] for stage in self.stages],
        ]))

    def residual_budget(
        self, *, opened_elements: int, key_bytes: int, body_bytes: int,
    ) -> tuple[int, int, int]:
        slots = tuple(slot for stage in self.stages for slot in stage)
        residual = (
            opened_elements - sum(slot.elements for slot in slots),
            key_bytes - sum(slot.key_bytes for slot in slots),
            body_bytes - sum(slot.body_bytes for slot in slots),
        )
        if min(residual) <= 0:
            raise SharedMPCError("indexed lookup exceeds aggregate opening, key, or material budget")
        return residual


@dataclass(slots=True, repr=False, eq=False)
class _IndexedShare:
    shift: np.ndarray
    tables: tuple[np.ndarray, ...]


class IndexedPartyInventory:
    """Sealed, one-use share of a preflighted indexed lookup schedule."""

    def __init__(self, admission: ExactSessionAdmission, party: int, schedule: IndexedLookupSchedule) -> None:
        if type(party) is not int or party not in (0, 1) or admission.graph_digest != schedule.graph_digest:
            raise SharedMPCError("indexed lookup schedule differs from admission")
        self.session_id = admission.session_id
        self.party = party
        self.graph_digest = admission.graph_digest
        self.schedule_digest = admission.schedule_digest
        self._slots = {slot.operation_id: slot.fingerprint for step in schedule.stages for slot in step}
        self._shares: dict[str, _IndexedShare] = {}
        self._sealed = False
        self._cancelled = False
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("indexed lookup inventory cannot be copied or serialized")

    @property
    def remaining(self) -> int:
        with self._lock:
            return len(self._shares)

    def check(self, slot: IndexedLookup) -> None:
        with self._lock:
            self._check(slot)

    def _check(self, slot: IndexedLookup) -> None:
        if self._cancelled or not self._sealed or slot.operation_id not in self._shares:
            raise SharedMPCError("indexed lookup material is unavailable or consumed")
        if self._slots[slot.operation_id] != slot.fingerprint:
            raise SharedMPCError("indexed lookup table or geometry differs from admission")

    def take(self, slot: IndexedLookup) -> _IndexedShare:
        with self._lock:
            self._check(slot)
            return self._shares.pop(slot.operation_id)

    def seal(self) -> None:
        with self._lock:
            if self._cancelled or self._sealed or self._shares.keys() != self._slots.keys():
                raise SharedMPCError("indexed lookup inventory is unavailable or incomplete")
            self._sealed = True

    def require_active(self) -> None:
        with self._lock:
            if self._cancelled:
                raise SharedMPCError("indexed lookup was cancelled during execution")

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._shares.clear()


def issue_indexed_slot(slot: IndexedLookup, inventories: tuple[IndexedPartyInventory, IndexedPartyInventory]) -> None:
    """Test-dealer only; caller must reserve the full slot cost before issuance."""
    left, right = inventories
    if (
        left.party != 0 or right.party != 1 or left.session_id != right.session_id
        or left.graph_digest != right.graph_digest or left.schedule_digest != right.schedule_digest
    ):
        raise SharedMPCError("invalid indexed lookup issuance")
    with left._lock, right._lock:
        if any(source._cancelled or source._sealed or slot.operation_id in source._shares
               or source._slots.get(slot.operation_id) != slot.fingerprint for source in inventories):
            raise SharedMPCError("invalid indexed lookup issuance")
        shares = _issue_shares(slot)
        for inventory, share in zip(inventories, shares, strict=True):
            inventory._shares[slot.operation_id] = share


def _issue_shares(slot: IndexedLookup) -> tuple[_IndexedShare, _IndexedShare]:
    batch_heads = slot.shape[:2]
    masks = np.array([row.domain - 1 for row in slot.rows], dtype=np.uint64)[:, None]
    shift = _random_ring(slot.shape) & masks
    shift_left = _random_ring(slot.shape) & masks
    shift_right = (shift - shift_left) & masks
    tables_left, tables_right = [], []
    for index, row in enumerate(slot.rows):
        slots = _ring_array(row.values)
        padded = np.zeros(row.domain, dtype=np.uint64)
        padded[:len(slots)] = slots
        columns = np.arange(row.domain, dtype=np.uint64)
        shifted = padded[(columns - shift[:, :, index]) & np.uint64(row.domain - 1)]
        first = _random_ring((*batch_heads, row.domain))
        tables_left.append(first)
        tables_right.append(shifted - first)
    shares = []
    for own_shift, tables in ((shift_left, tables_left), (shift_right, tables_right)):
        own_shift.flags.writeable = False
        for table in tables:
            table.flags.writeable = False
        if own_shift.nbytes + sum(table.nbytes for table in tables) != slot.body_bytes:
            raise SharedMPCError("indexed lookup material differs from admission")
        shares.append(_IndexedShare(own_shift, tuple(tables)))
    return shares[0], shares[1]
