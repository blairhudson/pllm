"""One-time masked cyclic indexing into public integer tables."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from functools import cache
from math import prod
from threading import Lock
from typing import ClassVar

import numpy as np

from .shared_indexed_packed import PackedIndexedRow
from .shared_mpc import (
    ExactSessionAdmission,
    SharedMPCError,
    _bounded_elements,
    _random_ring,
    _ring_array,
    _shape,
)
from .shared_native_score import _score_executor
from .shared_score_fusion_interval import (
    MAX_INTERVAL_BITS, RING, evaluate_interval_batch, interval_evaluation_hmac_bound, interval_key_bytes,
    issue_interval_batch,
)
from .shared_score_fusion_packed import (
    finish_score_conversion, issue_score_conversion, packed_score_eval_hmacs, score_conversion_bytes,
    score_conversion_input,
)

_MAX_INTERVAL_EVALUATE_HMACS = 8_000_000
_MAX_INTERVAL_TABLE_WORDS = 1 << 20
_MAX_INDEXED_CONVERSION_BITS = 16_384


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class IndexedTableRow:
    """Values on a certified inclusive interval starting at ``origin``."""

    origin: int
    values: tuple[int, ...]
    _maximum_values: ClassVar[int] = 1024

    def __post_init__(self) -> None:
        if (
            type(self.origin) is not int or type(self.values) is not tuple
            or not 1 <= len(self.values) <= self._maximum_values
            or not -(1 << 63) <= self.origin <= (1 << 63) - len(self.values)
            or any(type(value) is not int or not -(1 << 63) <= value < 1 << 63 for value in self.values)
        ):
            raise SharedMPCError("indexed lookup row is invalid")

    @property
    def domain(self) -> int:
        return 1 << (len(self.values) - 1).bit_length()


@dataclass(frozen=True, slots=True)
class IntervalOnlyTableRow(IndexedTableRow):
    """A public row that requires a bounded keyed evaluator instead of dense shares."""

    _maximum_values: ClassVar[int] = 1 << MAX_INTERVAL_BITS

    def __post_init__(self) -> None:
        IndexedTableRow.__post_init__(self)
        if self.domain < 2:
            raise SharedMPCError("interval-only row requires a nontrivial domain")


@dataclass(frozen=True, slots=True)
class IndexedLookup:
    """One independently masked index per batch, head, and row."""

    operation_id: str
    shape: tuple[int, int, int, int]
    input_scale: int
    output_scale: int
    rows: tuple[IndexedTableRow, ...]
    fingerprint: str = field(init=False)
    exchanges: ClassVar[int] = 1
    conversion_bits: ClassVar[int] = 0
    boolean_opening_bits: ClassVar[int] = 0

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not 0 < len(self.operation_id.encode()) <= 128
            or len(shape) != 4 or shape[-1] != 1 or type(self.rows) is not tuple
            or len(self.rows) != shape[2] or any(not isinstance(row, IndexedTableRow) for row in self.rows)
            or any(type(scale) is not int or scale < 1 for scale in (self.input_scale, self.output_scale))
        ):
            raise SharedMPCError("indexed lookup geometry is invalid")
        if not isinstance(self, IntervalIndexedLookup) and any(
            isinstance(row, IntervalOnlyTableRow) for row in self.rows
        ):
            raise SharedMPCError("interval-only row requires an interval lookup")
        if sum(len(row.values) for row in self.rows if isinstance(row, IntervalOnlyTableRow)) > _MAX_INTERVAL_TABLE_WORDS:
            raise SharedMPCError("interval-only lookup exceeds the public table size limit")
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
    def opened_elements(self) -> int:
        return self.elements

    @property
    def admission_fingerprint(self) -> str:
        return self.fingerprint

    @property
    def frame_operations(self) -> tuple[str, ...]:
        return (self.operation_id,)

    @property
    def output_shape(self) -> tuple[int, int, int, int]:
        return self.shape

    def _row_columns(self, ordinal: int) -> tuple[IndexedTableRow, ...]:
        return (self.rows[ordinal],)

    def _row_key_bytes(self, ordinal: int) -> int:
        return 8 * prod(self.shape[:2]) * self.rows[ordinal].domain

    @property
    def key_bytes(self) -> int:
        row_bytes = sum(self._row_key_bytes(i) for i in range(len(self.rows)))
        return row_bytes + score_conversion_bytes(1, self.conversion_bits)

    @property
    def body_bytes(self) -> int:
        return self.key_bytes + 8 * self.elements


@dataclass(frozen=True, slots=True)
class IntervalIndexedLookup(IndexedLookup):
    """Evaluate public scalar or vector functions of one masked index per row."""

    additional_columns: tuple[tuple[IndexedTableRow, ...], ...] = field(default=(), kw_only=True)
    prefix_work_bound: bool = field(default=False, kw_only=True)
    forced_prefix_work_bound: bool = field(default=False, kw_only=True)
    packed_keys: bool = field(default=False, kw_only=True)
    _changes: tuple[tuple[tuple[tuple[int, int], ...], ...] | None, ...] = field(init=False, repr=False)
    _packed_rows: tuple[PackedIndexedRow | None, ...] = field(init=False, repr=False)
    _conversion_bits: int = field(init=False, repr=False)

    @classmethod
    def from_dense(cls, slot: IndexedLookup) -> IntervalIndexedLookup:
        if isinstance(slot, cls):
            return slot
        return cls(slot.operation_id, slot.shape, slot.input_scale, slot.output_scale, slot.rows)

    def __post_init__(self) -> None:
        IndexedLookup.__post_init__(self)
        if (type(self.prefix_work_bound) is not bool or type(self.forced_prefix_work_bound) is not bool
                or (self.forced_prefix_work_bound and not self.prefix_work_bound)):
            raise SharedMPCError("indexed interval work bound options are invalid")
        if type(self.packed_keys) is not bool:
            raise SharedMPCError("indexed packed key option is invalid")
        if (type(self.additional_columns) is not tuple or len(self.additional_columns) > 31
                or any(type(column) is not tuple or len(column) != len(self.rows)
                       for column in self.additional_columns)):
            raise SharedMPCError("indexed interval vector columns are invalid")
        for ordinal, row in enumerate(self.rows):
            if any(not isinstance(extra, IndexedTableRow) or extra.origin != row.origin
                   or len(extra.values) != len(row.values)
                   or isinstance(extra, IntervalOnlyTableRow) != isinstance(row, IntervalOnlyTableRow)
                   for extra in self._row_columns(ordinal)[1:]):
                raise SharedMPCError("indexed interval vector columns have mismatched domains")
        if self.additional_columns:
            primary_words = sum(len(row.values) for row in self.rows if isinstance(row, IntervalOnlyTableRow))
            if primary_words * self.output_shape[-1] > _MAX_INTERVAL_TABLE_WORDS:
                raise SharedMPCError("interval-only lookup exceeds the public table size limit")
        changes = []
        changes_for = cache(_cyclic_changes)
        width = self.output_shape[-1]
        for ordinal, row in enumerate(self.rows):
            bits = row.domain.bit_length() - 1
            if not isinstance(row, IntervalOnlyTableRow) and (
                not bits or interval_key_bytes(bits) >= 8 * row.domain * width
            ):
                changes.append(None)
                continue
            changes.append(tuple(changes_for(column) for column in self._row_columns(ordinal)))
        object.__setattr__(self, "_changes", tuple(changes))
        identity = [
            "pllm.cyclic-interval-table.v1", self.fingerprint,
            [change is not None for change in changes],
        ]
        if self.additional_columns:
            identity.extend(("vector", [[row.values for row in column] for column in self.additional_columns]))
        object.__setattr__(self, "fingerprint", _digest(identity))

        packed_rows = [None] * len(self.rows)
        conversion_bits = 0
        if self.packed_keys and len(self.operation_id.encode()) + len(".bit") <= 128:
            lanes = prod(self.shape[:2])
            compile_row = cache(PackedIndexedRow.compile)
            for ordinal in range(len(self.rows)):
                packed = compile_row(self._row_columns(ordinal))
                if packed is None:
                    continue
                bits = lanes * packed.code_bits
                if (
                    conversion_bits + bits <= _MAX_INDEXED_CONVERSION_BITS
                    and lanes * packed.point_bytes + score_conversion_bytes(1, bits) < self._legacy_row_key_bytes(ordinal)
                ):
                    packed_rows[ordinal] = packed
                    conversion_bits += bits
        object.__setattr__(self, "_packed_rows", tuple(packed_rows))
        object.__setattr__(self, "_conversion_bits", conversion_bits)

    @property
    def output_shape(self) -> tuple[int, int, int, int]:
        return (*self.shape[:-1], 1 + len(self.additional_columns))

    @property
    def admission_fingerprint(self) -> str:
        # The online caller verifies table identity; the graph also commits to
        # the work policy and the material format.
        fingerprint = self.fingerprint
        if self.forced_prefix_work_bound:
            fingerprint = _digest(["pllm.cyclic-table-forced-prefix-work.v1", fingerprint])
        elif self.prefix_work_bound:
            fingerprint = _digest(["pllm.cyclic-table-prefix-work.v1", fingerprint])
        if self.conversion_bits:
            fingerprint = _digest([
                "pllm.cyclic-table-packed-point.v1", fingerprint,
                [row.widths if row else None for row in self._packed_rows],
            ])
        return fingerprint

    @property
    def conversion_bits(self) -> int:
        return self._conversion_bits

    @property
    def frame_operations(self) -> tuple[str, ...]:
        if self.conversion_bits:
            return (self.operation_id, f"{self.operation_id}.bit")
        return (self.operation_id,)

    @property
    def exchanges(self) -> int:
        return len(self.frame_operations)

    def _row_columns(self, ordinal: int) -> tuple[IndexedTableRow, ...]:
        return (self.rows[ordinal], *(column[ordinal] for column in self.additional_columns))

    def _legacy_row_key_bytes(self, ordinal: int) -> int:
        row = self.rows[ordinal]
        if self._changes[ordinal] is None:
            return prod(self.shape[:2]) * 8 * row.domain * self.output_shape[-1]
        return prod(self.shape[:2]) * interval_key_bytes(row.domain.bit_length() - 1)

    def _row_key_bytes(self, ordinal: int) -> int:
        packed = self._packed_rows[ordinal]
        if packed is not None:
            return prod(self.shape[:2]) * packed.point_bytes
        return self._legacy_row_key_bytes(ordinal)

    @property
    def evaluate_hmacs(self) -> int:
        per_lane = 0
        for row, changes, packed in zip(self.rows, self._changes, self._packed_rows, strict=True):
            if packed is not None:
                per_lane += packed_score_eval_hmacs(packed.bits)
            elif changes is None:
                continue
            else:
                bits = row.domain.bit_length() - 1
                # Keep the legacy interval-only charge unless opted in.
                prefix = self.forced_prefix_work_bound if isinstance(row, IntervalOnlyTableRow) else self.prefix_work_bound
                if prefix:
                    per_lane += sum(interval_evaluation_hmac_bound(bits, len(column) + 1) for column in changes)
                else:
                    per_lane += 3 * bits * sum(len(column) + 1 for column in changes)
        return prod(self.shape[:2]) * per_lane


def compress_indexed_lookup(slot: IndexedLookup) -> IndexedLookup:
    """Opt into smaller exact keys where a bounded packed code is cheaper."""
    if isinstance(slot, IntervalIndexedLookup) and not slot.packed_keys:
        packed = replace(slot, packed_keys=True)
        return packed if packed.conversion_bits else slot
    return slot


def _cyclic_changes(row: IndexedTableRow) -> tuple[tuple[int, int], ...]:
    # Include the transition to zero padding. The interval adapter handles wrap.
    padded = row.values + (0,) * (row.domain - len(row.values))
    return tuple(
        (offset, (current - previous) % RING)
        for offset, (previous, current) in enumerate(zip(padded, padded[1:]), start=1)
        if current != previous
    )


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
        names = [name for stage in self.stages for slot in stage for name in slot.frame_operations]
        if not 1 <= sum(map(len, self.stages)) <= 4096 or len(set(names)) != len(names):
            raise SharedMPCError("indexed lookup schedule has empty or duplicated operations")
        if self.evaluate_hmacs > _MAX_INTERVAL_EVALUATE_HMACS:
            raise SharedMPCError("indexed interval schedule exceeds the aggregate evaluation work limit")
        object.__setattr__(self, "graph_digest", _digest([
            "pllm.cyclic-public-table-schedule.v1", self.base_graph_digest,
            [[(slot.operation_id, slot.admission_fingerprint) for slot in stage] for stage in self.stages],
        ]))

    @property
    def evaluate_hmacs(self) -> int:
        return sum(slot.evaluate_hmacs for stage in self.stages for slot in stage
                   if isinstance(slot, IntervalIndexedLookup))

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
    tables: tuple[np.ndarray | bytes, ...]
    conversion: bytes = b""

    def evaluate(self, slot: IndexedLookup, party: int, index: np.ndarray) -> np.ndarray:
        if slot.conversion_bits:
            raise SharedMPCError("packed indexed lookup requires its bit-conversion exchange")
        return self._evaluate_ring_rows(slot, party, index)

    def _evaluate_ring_rows(self, slot: IndexedLookup, party: int, index: np.ndarray) -> np.ndarray:
        changes = slot._changes if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
        packed = slot._packed_rows if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
        result = np.empty(slot.output_shape, dtype=np.uint64)
        # Group identical public functions, never masks. Keep each row's keys
        # and openings in the same row-major order across batch and head lanes.
        groups = {}
        for ordinal, (row, body, change) in enumerate(zip(slot.rows, self.tables, changes, strict=True)):
            if packed[ordinal] is not None:
                continue
            if change is None:
                queries = index[:, :, ordinal, 0]
                selected = np.take_along_axis(body, queries[..., None, None].astype(np.intp), axis=-1)
                result[:, :, ordinal, :] = selected[..., 0]
            else:
                groups.setdefault(slot._row_columns(ordinal), []).append(ordinal)
        native = _score_executor.get()
        for columns, rows in groups.items():
            domain = columns[0].domain
            bits = domain.bit_length() - 1
            body = b"".join(self.tables[i] for i in rows)
            queries = index.transpose(2, 0, 1, 3)[rows, :, :, 0]
            spec = tuple(
                (deltas, column.values[-1] % RING if len(column.values) == domain else 0)
                for column, deltas in zip(columns, changes[rows[0]], strict=True)
            )
            if len(spec) > 1 and native is not None:
                values = native._evaluate_columns(body, party, bits, queries, interval_key_bytes(bits), spec)
                result.transpose(2, 0, 1, 3)[rows] = values.reshape((*queries.shape, len(spec)))
            else:
                for out, (deltas, last) in enumerate(spec):
                    values = evaluate_interval_batch(body, party, bits, queries, deltas, last)
                    result.transpose(2, 0, 1, 3)[rows, :, :, out] = values.reshape(queries.shape)
        return result

    async def evaluate_online(
        self, slot: IndexedLookup, party: int, index: np.ndarray, exchange: Callable[[bytes], Awaitable[bytes]],
    ) -> np.ndarray:
        if not isinstance(slot, IntervalIndexedLookup) or not slot.conversion_bits:
            return self.evaluate(slot, party, index)
        packed_rows = [
            (ordinal, row) for ordinal, row in enumerate(slot._packed_rows) if row is not None
        ]
        codes = np.concatenate([
            row.code_shares(self.tables[ordinal], party, index[:, :, ordinal, 0]).reshape(-1)
            for ordinal, row in packed_rows
        ])[None, :]
        local, ring_share = score_conversion_input(self.conversion, codes)
        remote = await exchange(local)
        converted = finish_score_conversion(local, remote, party, ring_share).reshape(-1)
        result = self._evaluate_ring_rows(slot, party, index)
        lanes = prod(slot.shape[:2])
        start = 0
        for ordinal, row in packed_rows:
            stop = start + lanes * row.code_bits
            values = row.decode(converted[start:stop].reshape(lanes, row.code_bits), party)
            result[:, :, ordinal, :] = values.reshape((*slot.shape[:2], slot.output_shape[-1]))
            start = stop
        return result

    def pack(self) -> bytes:
        return b"".join(
            body if isinstance(body, bytes) else body.astype("<u8", copy=False).tobytes()
            for body in (self.shift, *self.tables, self.conversion)
        )

    @classmethod
    def read(cls, take: Callable[[int], memoryview], slot: IndexedLookup) -> _IndexedShare:
        def words(shape):
            array = np.frombuffer(take(8 * prod(shape)), dtype="<u8").astype(np.uint64).reshape(shape)
            array.flags.writeable = False
            return array

        shift = words(slot.shape)
        changes = slot._changes if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
        packed = slot._packed_rows if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
        if isinstance(slot, IntervalIndexedLookup) and np.any(
            shift > np.array([row.domain - 1 for row in slot.rows], dtype=np.uint64)[:, None]
        ):
            raise SharedMPCError("indexed interval shift differs from its admitted domain")
        tables = tuple(
            bytes(take(slot._row_key_bytes(i))) if change is not None or point is not None else
            words((*slot.shape[:2], slot.output_shape[-1], row.domain))
            for i, (row, change, point) in enumerate(zip(slot.rows, changes, packed, strict=True))
        )
        bits = slot.conversion_bits
        conversion = bytes(take(score_conversion_bytes(1, bits))) if bits else b""
        if bits % 8 and conversion[bits // 8] >> (bits % 8):
            raise SharedMPCError("indexed conversion body has invalid Boolean padding")
        return cls(shift, tables, conversion)


class IndexedPartyInventory:
    """Sealed, one-use share of a preflighted indexed lookup schedule."""

    def __init__(self, admission: ExactSessionAdmission, party: int, schedule: IndexedLookupSchedule) -> None:
        if type(party) is not int or party not in (0, 1) or admission.graph_digest != schedule.graph_digest:
            raise SharedMPCError("indexed lookup schedule differs from admission")
        self.session_id = admission.session_id
        self.party = party
        self.graph_digest = admission.graph_digest
        self.schedule_digest = admission.schedule_digest
        self._slots = {slot.operation_id: slot for step in schedule.stages for slot in step}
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

    def bound_slot(self, slot: IndexedLookup) -> IndexedLookup:
        """Resolve the graph-admitted material format for the runtime table."""
        with self._lock:
            return self._check(slot)

    def _check(self, slot: IndexedLookup) -> IndexedLookup:
        if self._cancelled or not self._sealed or slot.operation_id not in self._shares:
            raise SharedMPCError("indexed lookup material is unavailable or consumed")
        bound = self._slots[slot.operation_id]
        if bound.fingerprint != slot.fingerprint:
            raise SharedMPCError("indexed lookup table or geometry differs from admission")
        return bound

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
               or slot.operation_id not in source._slots
               or source._slots[slot.operation_id].admission_fingerprint != slot.admission_fingerprint
               for source in inventories):
            raise SharedMPCError("invalid indexed lookup issuance")
        shares = _issue_shares(slot, left.session_id)
        for inventory, share in zip(inventories, shares, strict=True):
            inventory._shares[slot.operation_id] = share


def _issue_shares(slot: IndexedLookup, session_id: str) -> tuple[_IndexedShare, _IndexedShare]:
    batch_heads = slot.shape[:2]
    masks = np.array([row.domain - 1 for row in slot.rows], dtype=np.uint64)[:, None]
    shift = _random_ring(slot.shape) & masks
    shift_left = _random_ring(slot.shape) & masks
    shift_right = (shift - shift_left) & masks
    tables_left, tables_right = [], []
    changes = slot._changes if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
    packed = slot._packed_rows if isinstance(slot, IntervalIndexedLookup) else (None,) * len(slot.rows)
    for index, (row, change, point) in enumerate(zip(slot.rows, changes, packed, strict=True)):
        if point is not None:
            first, second = point.issue(session_id, f"{slot.operation_id}.{index}", shift[:, :, index, 0])
            tables_left.append(first)
            tables_right.append(second)
            continue
        if change is not None:
            first, second = issue_interval_batch(
                session_id, f"{slot.operation_id}.{index}", shift[:, :, index, 0], row.domain.bit_length() - 1,
            )
            tables_left.append(first)
            tables_right.append(second)
            continue
        columns = slot._row_columns(index)
        padded = np.zeros((len(columns), row.domain), dtype=np.uint64)
        padded[:, :len(row.values)] = _ring_array([column.values for column in columns])
        indices = (np.arange(row.domain, dtype=np.uint64) - shift[:, :, index]) & np.uint64(row.domain - 1)
        shifted = padded[:, indices].transpose(1, 2, 0, 3)
        first = _random_ring((*batch_heads, slot.output_shape[-1], row.domain))
        tables_left.append(first)
        tables_right.append(shifted - first)
    shares = []
    bits = slot.conversion_bits
    conversion = issue_score_conversion(1, bits) if bits else (b"", b"")
    role_tables = ((shift_left, tables_left), (shift_right, tables_right))
    for (own_shift, tables), da_bits in zip(role_tables, conversion, strict=True):
        own_shift.flags.writeable = False
        for table in tables:
            if isinstance(table, np.ndarray):
                table.flags.writeable = False
        if own_shift.nbytes + len(da_bits) + sum(len(table) if isinstance(table, bytes) else table.nbytes
                                                for table in tables) != slot.body_bytes:
            raise SharedMPCError("indexed lookup material differs from admission")
        shares.append(_IndexedShare(own_shift, tuple(tables), da_bits))
    return shares[0], shares[1]
