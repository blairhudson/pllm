"""Test-dealer additive comparison tables for exact signed floors in ring 2**64.

One party holds a pseudorandom table A; the other holds [z < r_low] - A.
Both evaluate only their local table at the public, uniformly masked z_low.
Reference only: no distributed issuer, material transport, or security claim.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import prod
from threading import Lock
from typing import cast

import numpy as np

from .shared_carry import carry_tree_schedule
from .shared_compact_fss import ArithmeticComparisons, issue_arithmetic_comparisons
from .shared_mpc import (
    ExactSessionAdmission,
    ExactSessionSlot,
    ExactTruncationMaskShare,
    PartyRuntime,
    ReferenceDealer,
    SharedMPCError,
    SharedTensor,
    ValueOpeningFrame,
    _bounded_elements,
    _random_ring,
    _shape,
    ring_opening_payload_bytes,
)
from .shared_party import LocalPreprocessingInventory, SharedComputeParty
from .shared_session import SessionStatus, SharedPeerConnection

_MAX_BITS = 10
_SEED_BYTES = 32
_MAX_TABLE_BYTES = 64 * 1024 * 1024
_DOMAIN = b"pllm.shared_arithmetic_fss.table.v1"


def _comparison_tables(
    low_mask: np.ndarray, bits: int, seed: bytes, schedule_digest: str, operation_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    domain = 1 << bits
    context = _DOMAIN + bytes.fromhex(schedule_digest) + operation_id.encode()
    stream = hashlib.shake_256(context + seed).digest(8 * domain * low_mask.size)
    first = np.frombuffer(stream, dtype="<u8").reshape(low_mask.size, domain)
    queries = np.arange(domain, dtype=np.uint64)
    second = np.subtract(
        queries < low_mask.reshape(-1, 1), first, dtype=np.uint64,
    )
    second.flags.writeable = False
    return first, second


@dataclass(slots=True, repr=False, eq=False)
class _ArithmeticMaskShare:
    session_id: str
    mask_id: str
    party: int
    bits: int
    opened_element_budget: int
    value: np.ndarray
    shifted: np.ndarray
    sign_bit_share: np.ndarray
    _comparison_table: np.ndarray | ArithmeticComparisons | None
    _lock: Lock = field(default_factory=Lock)

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("arithmetic FSS masks cannot be copied or serialized")

    def cancel(self) -> None:
        with self._lock:
            if isinstance(self._comparison_table, ArithmeticComparisons):
                self._comparison_table.cancel()
            self._comparison_table = None

    def carry(self, opened: np.ndarray) -> SharedTensor:
        with self._lock:
            table, self._comparison_table = self._comparison_table, None
        if table is None:
            raise SharedMPCError("arithmetic FSS comparison table was already consumed")
        if opened.dtype != np.uint64 or opened.shape != self.value.shape:
            if isinstance(table, ArithmeticComparisons):
                table.cancel()
            raise SharedMPCError("arithmetic FSS comparison opening is invalid")
        indexes = (opened.reshape(-1) & np.uint64((1 << self.bits) - 1)).astype(np.intp)
        values = (
            table.compare_once(indexes) if isinstance(table, ArithmeticComparisons)
            else table[np.arange(opened.size), indexes]
        ).reshape(opened.shape)
        return SharedTensor(
            self.session_id, f"{self.mask_id}.carry.arithmetic", self.party,
            np.ascontiguousarray(values, dtype=np.uint64), 1,
        )


class ArithmeticFssInventory(LocalPreprocessingInventory):
    """One holder's sealed material; construct through ArithmeticFssDealer."""

    def __init__(self, session_id: str, party: int, *, capacity: int) -> None:
        super().__init__(session_id, party, capacity=capacity)
        self._direct: dict[str, _ArithmeticMaskShare] = {}
        self._direct_in_flight: dict[str, _ArithmeticMaskShare] = {}
        self._direct_slots: frozenset[str] | None = None
        self._lock = Lock()
        self._holder_bound = False

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("arithmetic FSS inventories cannot be copied or serialized")

    def _require_space(self, operation_id: str) -> None:
        if self.exact_admission is not None or operation_id in self._direct:
            raise SharedMPCError("arithmetic FSS inventory is sealed or operation is duplicated")
        super()._require_space(operation_id)

    def _bind(
        self, admission: ExactSessionAdmission, fallback: ExactSessionAdmission | None,
    ) -> None:
        if self.exact_admission is not None or self._cancelled:
            raise SharedMPCError("arithmetic FSS inventory is unavailable")
        expected = {slot.operation_id for slot in admission.slots if slot.method == "fss"}
        self._seal_direct(expected)
        if fallback is not None:
            super().bind_exact_admission(fallback)
        self.exact_admission = admission

    def _seal_direct(self, expected: set[str]) -> None:
        if self._direct_slots is not None or self._direct.keys() != expected:
            raise SharedMPCError("arithmetic FSS direct material is incomplete")
        self._direct_slots = frozenset(expected)

    def uses_direct_comparison(self, operation_id: str) -> bool:
        return self._direct_slots is not None and operation_id in self._direct_slots

    def _claim_holder(self) -> None:
        with self._lock:
            if self._direct_slots is None or self.exact_admission is None or self._cancelled or self._holder_bound:
                raise SharedMPCError("arithmetic FSS inventory is not ready for a fresh holder")
            self._holder_bound = True

    def _take_direct(
        self, operation_id: str, shape: tuple[int, ...], bits: int,
    ) -> _ArithmeticMaskShare:
        with self._lock:
            mask = self._direct.pop(operation_id, None)
            if mask is None:
                raise SharedMPCError("arithmetic FSS mask is unavailable or consumed")
            if type(bits) is not int or bits != mask.bits or shape != mask.value.shape:
                mask.cancel()
                raise SharedMPCError("arithmetic FSS shift or shape differs from session admission")
            self._direct_in_flight[operation_id] = mask
        return mask

    def _retire_direct(self, operation_id: str) -> None:
        with self._lock:
            mask = self._direct_in_flight.pop(operation_id, None)
            if mask is not None:
                mask.cancel()

    def cancel(self) -> None:
        with self._lock:
            for rows in (self._direct, self._direct_in_flight):
                for mask in rows.values():
                    mask.cancel()
                rows.clear()
            super().cancel()

    @property
    def remaining(self) -> int:
        return super().remaining + len(self._direct)


@dataclass(frozen=True, slots=True)
class ArithmeticFssFootprint:
    """Logical ready bodies and compact bodies excluding metadata and framing.

    Seed/correction delivery is an encoding estimate; the reference dealer
    hands out already expanded tables in-process.
    """

    direct_mask_lanes: int
    direct_comparison_ready_bytes_per_party: int
    direct_comparison_encoded_bytes_by_party: tuple[int, int]
    encoded_material_body_bytes_by_party: tuple[int, int]


class ArithmeticFssDealer:
    """Admit a mixed exact session before issuing any one-use material.

    Short ``fss`` slots use direct ring shares. Long ``hybrid_tree`` slots and
    multiplication use the existing reference dealer. Only the trusted test
    harness may hold this dealer and unpack the two returned inventories.
    """

    def __init__(
        self,
        session_id: str,
        graph_digest: str,
        slots: Sequence[ExactSessionSlot],
        core_triples: Mapping[str, tuple[int, ...]] | None = None,
        *,
        max_table_bytes_per_party: int = _MAX_TABLE_BYTES,
        max_material_body_bytes_per_party: int = 256 * 1024 * 1024,
    ) -> None:
        if (
            not self._valid_name(session_id) or type(graph_digest) is not str
            or len(graph_digest) != 64 or any(c not in "0123456789abcdef" for c in graph_digest)
            or not 1 <= len(slots) <= 4096
            or type(max_table_bytes_per_party) is not int
            or not 1 <= max_table_bytes_per_party <= _MAX_TABLE_BYTES
            or type(max_material_body_bytes_per_party) is not int
            or max_material_body_bytes_per_party <= 0
        ):
            raise SharedMPCError("arithmetic FSS session identity or limits are invalid")
        self._slots = tuple(slots)
        online_operations: set[str] = set()
        carry_triples: dict[str, tuple[int, ...]] = {}
        long_slots = []
        table_bytes = short_count = short_lanes = total_lanes = 0
        for slot in self._slots:
            if (
                type(slot) is not ExactSessionSlot or not self._valid_name(slot.operation_id)
                or type(slot.shape) is not tuple or len(slot.shape) > 8
                or type(slot.bits) is not int or not 1 <= slot.bits < 63
                or type(slot.low_bits) is not int or type(slot.method) is not str
            ):
                raise SharedMPCError("arithmetic FSS session contains invalid exact slot")
            lanes = _bounded_elements(_shape(slot.shape), 1_048_576 // slot.bits)
            total_lanes += lanes
            self._reserve_name(online_operations, slot.operation_id)
            if slot.method == "fss" and slot.bits <= _MAX_BITS and slot.low_bits == 0:
                table_bytes += 8 * lanes * (1 << slot.bits)
                short_count += 1
                short_lanes += lanes
            elif (
                slot.method == "hybrid_tree" and slot.bits > _MAX_BITS
                and 1 <= slot.low_bits <= _MAX_BITS
            ):
                long_slots.append(slot)
                self._reserve_name(online_operations, f"{slot.operation_id}.bit")
                for name, dims in carry_tree_schedule(
                    slot.operation_id, slot.shape, slot.bits - slot.low_bits,
                ):
                    self._reserve_name(online_operations, name)
                    carry_triples[name] = dims
            else:
                raise SharedMPCError("arithmetic FSS requires short fss or long hybrid_tree slots")
        if not short_count or table_bytes > max_table_bytes_per_party:
            raise SharedMPCError("arithmetic FSS session requires short slots within the table byte cap")

        core = tuple(sorted((core_triples or {}).items(), key=lambda item: str(item[0])))
        core_bytes = 0
        for name, shape in core:
            self._reserve_name(online_operations, name)
            if type(shape) is not tuple or len(shape) > 8:
                raise SharedMPCError("arithmetic FSS core triple shape is invalid")
            core_bytes += 24 * _bounded_elements(_shape(shape), 1_048_576)
        self._triples = (*carry_triples.items(), *core)
        self._capacity = len(self._slots) + len(self._triples)
        common_bytes = 24 * short_lanes + core_bytes
        fallback_budget = max_material_body_bytes_per_party - common_bytes - table_bytes
        if fallback_budget < 0 or (long_slots and fallback_budget == 0):
            raise SharedMPCError("arithmetic FSS session exceeds material body budget")

        reference = ReferenceDealer(session_id, opened_element_budget=total_lanes)
        self._fallback = reference.admit_exact_session(
            graph_digest, long_slots, max_material_body_bytes_per_party=fallback_budget,
        ) if long_slots else None
        legacy_bytes = self._fallback.per_party_material_body_bytes if self._fallback else 0
        legacy_keys = self._fallback.per_party_key_bytes if self._fallback else 0
        encoded_comparison = (_SEED_BYTES * short_count, table_bytes)
        self._footprint = ArithmeticFssFootprint(
            short_lanes, table_bytes, encoded_comparison,
            (common_bytes + legacy_bytes + encoded_comparison[0],
             common_bytes + legacy_bytes + encoded_comparison[1]),
        )
        manifest = json.dumps({
            "session": session_id, "graph": graph_digest,
            "slots": [
                (s.operation_id, s.shape, s.bits,
                 "direct_arithmetic_fss" if s.method == "fss" else s.method, s.low_bits)
                for s in self._slots
            ],
            "core_triples": core,
        }, separators=(",", ":")).encode()
        self._admission = ExactSessionAdmission(
            session_id=session_id, graph_digest=graph_digest,
            schedule_digest=hashlib.sha256(_DOMAIN + b"\0" + manifest).hexdigest(),
            total_opened_elements=total_lanes, per_party_key_bytes=legacy_keys + table_bytes,
            slots=self._slots, per_party_material_body_bytes=common_bytes + legacy_bytes + table_bytes,
        )
        self._maximum_operations = len(online_operations)
        self._reference: ReferenceDealer | None = reference
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("arithmetic FSS dealers cannot be copied or serialized")

    @staticmethod
    def _valid_name(name: str) -> bool:
        return type(name) is str and 1 <= len(name.encode()) <= 128

    @classmethod
    def _reserve_name(cls, names: set[str], name: str) -> None:
        if not cls._valid_name(name) or name in names:
            raise SharedMPCError("arithmetic FSS online operation identity is invalid or duplicated")
        names.add(name)

    @property
    def admission(self) -> ExactSessionAdmission:
        return self._admission

    @property
    def footprint(self) -> ArithmeticFssFootprint:
        return self._footprint

    @property
    def maximum_operations(self) -> int:
        return self._maximum_operations

    def issue(self) -> tuple[ArithmeticFssInventory, ArithmeticFssInventory]:
        """Issue and expand offline once; a failed issue cannot be retried."""
        with self._lock:
            reference, self._reference = self._reference, None
        if reference is None:
            raise SharedMPCError("arithmetic FSS dealer was already consumed")
        admission = self.admission
        inventories = (
            ArithmeticFssInventory(admission.session_id, 0, capacity=self._capacity),
            ArithmeticFssInventory(admission.session_id, 1, capacity=self._capacity),
        )
        try:
            for slot in self._slots:
                if slot.method == "fss":
                    self._issue_direct(admission, slot, inventories)
                else:
                    pair = reference.fss_truncation_masks(
                        slot.shape, slot.operation_id, bits=slot.bits,
                        low_bits=slot.low_bits, carry_tree=True,
                    )
                    for inventory, mask in zip(inventories, pair, strict=True):
                        inventory.add_fss_truncation(slot.operation_id, mask)
            for name, shape in self._triples:
                for inventory, triple in zip(
                    inventories, reference.multiplication_triples(shape, name), strict=True,
                ):
                    inventory.add_triple(name, triple)
            for inventory in inventories:
                inventory._bind(admission, self._fallback)
            return inventories
        except BaseException:
            for inventory in inventories:
                inventory.cancel()
            raise

    @staticmethod
    def _issue_direct(
        admission: ExactSessionAdmission, slot: ExactSessionSlot,
        inventories: tuple[ArithmeticFssInventory, ArithmeticFssInventory],
        *, opened_element_budget: int | None = None, compact: bool = False, wide: bool = False,
    ) -> None:
        r = _random_ring(slot.shape)
        point = r & np.uint64((1 << slot.bits) - 1)
        tables = issue_arithmetic_comparisons(point, slot.bits, wide=wide) if compact else _comparison_tables(
            point, slot.bits, secrets.token_bytes(_SEED_BYTES),
            admission.schedule_digest, slot.operation_id,
        )
        try:
            mask, shifted, sign = (_random_ring(slot.shape) for _ in range(3))
            words = ((mask, shifted, sign), (r - mask, (r >> slot.bits) - shifted, (r >> 63) - sign))
            for inventory, body, table in zip(inventories, words, tables, strict=True):
                inventory._require_space(slot.operation_id)
                inventory._direct[slot.operation_id] = _ArithmeticMaskShare(
                    admission.session_id, slot.operation_id, inventory.party, slot.bits,
                    admission.total_opened_elements if opened_element_budget is None else opened_element_budget,
                    *body, table,
                )
        except BaseException:
            if compact:
                for table in tables:
                    table.cancel()
            raise


class ArithmeticFssComputeParty(SharedComputeParty):
    """Reference adapter: one masked opening for admitted arithmetic floors."""

    def __init__(
        self, runtime: PartyRuntime, peer: SharedPeerConnection,
        preprocessing: ArithmeticFssInventory, *, max_opening_elements: int,
    ) -> None:
        super().__init__(
            runtime, peer, preprocessing, max_opening_elements=max_opening_elements,
            truncation="fss_lowbits_tree_highbits",
        )
        preprocessing._claim_holder()
        self.preprocessing: ArithmeticFssInventory = preprocessing

    async def multiply(
        self, left: SharedTensor, right: SharedTensor, operation_id: str,
    ) -> SharedTensor:
        try:
            return await super().multiply(left, right, operation_id)
        except BaseException as exc:
            self._abort(exc)
            raise

    async def truncate_fss(
        self, value: SharedTensor, operation_id: str, *, bits: int, signed_bound: int,
    ) -> SharedTensor:
        mask = None
        try:
            if not self.preprocessing.uses_direct_comparison(operation_id):
                return await super().truncate_fss(
                    value, operation_id, bits=bits, signed_bound=signed_bound,
                )
            mask = self.preprocessing._take_direct(operation_id, value.shape, bits)
            if (
                prod(value.shape) > self.max_opening_elements
                or ring_opening_payload_bytes(
                    self.runtime.session_id, operation_id, self.runtime.party,
                    value.shape, multiply=False,
                ) > self.peer.max_payload_bytes
            ):
                raise SharedMPCError("arithmetic FSS opening exceeds peer element or payload limit")
            if self.peer.stats.sent_frames >= self.peer.state.commitment.maximum_operations:
                raise SharedMPCError("arithmetic FSS opening exceeds peer operation limit")
            await self.peer.handshake()
            if self.preprocessing._cancelled:
                raise SharedMPCError("arithmetic FSS preprocessing inventory was cancelled")
            # Exact begin/open/finish use this mask's common identity and three
            # ring shares; only the unused Beaver carry helpers need low bits.
            state, opening = self.runtime.begin_exact_truncate(
                value, cast(ExactTruncationMaskShare, mask), operation_id, signed_bound=signed_bound,
            )
            peer_opening = ValueOpeningFrame.unpack(
                await self.peer.exchange("truncate.fss.ring", operation_id, opening.pack()),
                max_elements=self.max_opening_elements,
            )
            # A concurrent operation may have failed while this exchange was pending.
            if self.peer.state.status is not SessionStatus.ACTIVE:
                raise SharedMPCError("arithmetic FSS peer session is no longer active")
            opened = self.runtime._open_exact(state, opening, peer_opening)
            return self.runtime.finish_exact_truncate(
                state, opened, mask.carry(opened), f"{operation_id}.result",
            )
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            if mask is not None:
                self.preprocessing._retire_direct(operation_id)

    def _abort(self, cause: BaseException) -> None:
        self.preprocessing.cancel()
        self.peer.state.abort(f"shared arithmetic FSS session failed: {type(cause).__name__}")

    async def close(self) -> None:
        """Retire unused material when a response ends early or is cancelled."""
        self.preprocessing.cancel()
        await self.peer.close()
