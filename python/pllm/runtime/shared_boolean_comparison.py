"""Exact bounded sign comparison using packed Boolean triples and stock daBits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import prod
from threading import Lock
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from .shared_adaptive import ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT
from .shared_mpc import ExactSessionAdmission, SharedMPCError, SharedTensor, _shape
from .shared_seeded_boolean import SeededBooleanMaterial
from .shared_score_fusion_packed import (
    finish_score_conversion,
    issue_score_conversion,
    score_conversion_bytes,
    score_conversion_input,
)
from .shared_score_selectors import _ScoreBooleanBatch, _bits, _gate_opening_chunks, _pack, _random_bits, _unpack

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


# Match the packed Boolean opening bound of the score-selector circuit.
_MAX_FRAME_BITS = ADAPTIVE_FLOOR_LIMIT
MAX_BOOLEAN_FLOOR_SHIFT = 8
MAX_BOOLEAN_FLOOR_BITS = 16


@dataclass(frozen=True, slots=True)
class BooleanCarryComparison:
    """Return arithmetic shares of [difference < 0] within a public bound.

    The sign bit of the reduced ring sum is the XOR of the two local top
    bits and the carry over their lower bits. Each party contributes its
    own local bits to an XOR-shared circuit. Only masked AND operands and
    a masked output bit are opened; there is no arithmetic floor or mask.
    """

    operation_id: str
    shape: tuple[int, ...]
    signed_bound: int
    opened_elements: ClassVar[int] = 0
    gate_counts: tuple[int, ...] = field(init=False)
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not self.operation_id
            or type(self.signed_bound) is not int or not 0 <= self.signed_bound < 1 << 16
            or prod(shape) > _MAX_FRAME_BITS
        ):
            raise SharedMPCError("Boolean carry comparison has invalid identity, shape or signed bound")
        object.__setattr__(self, "shape", shape)
        width = self.low_bits
        counts = [width]  # Per-bit generate: left AND right.
        while width > 1:
            pairs = width // 2
            # p_high AND g_low, plus p_high AND p_low except at the root.
            counts.append(pairs if width == 2 else 2 * pairs)
            width = (width + 1) // 2
        object.__setattr__(self, "gate_counts", tuple(counts))
        if any(len(name.encode()) > 128 for name in self.frame_operations):
            raise SharedMPCError("Boolean carry comparison frame identity is too long")
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.boolean-carry-comparison.v1", self.operation_id, shape, self.signed_bound, counts,
        ]))

    @property
    def low_bits(self) -> int:
        return max(1, self.signed_bound.bit_length())

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def and_gates(self) -> int:
        return self.elements * sum(self.gate_counts)

    @property
    def conversion_bits(self) -> int:
        return self.elements

    @property
    def boolean_opening_bits(self) -> int:
        return 2 * self.and_gates

    @property
    def _triple_bytes(self) -> int:
        return (3 * self.and_gates + 7) // 8

    @property
    def key_bytes(self) -> int:
        return self._triple_bytes + score_conversion_bytes(self.elements, 1)

    @property
    def body_bytes(self) -> int:
        return self.key_bytes

    @property
    def opening_chunks(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(min(_MAX_FRAME_BITS, count - start) for start in range(0, count, _MAX_FRAME_BITS))
            for count in (2 * self.elements * gates for gates in self.gate_counts)
        )

    @property
    def frame_operations(self) -> tuple[str, ...]:
        count = sum(map(len, self.opening_chunks))
        return (self.operation_id, *(f"{self.operation_id}.and{i}" for i in range(1, count)),
                f"{self.operation_id}.bit")

    @property
    def exchanges(self) -> int:
        return len(self.frame_operations)

    @property
    def opening_payload_bytes(self) -> int:
        """Maximum packed payload, excluding the authenticated peer envelope."""
        bits = max(self.conversion_bits, *(max(round_sizes) for round_sizes in self.opening_chunks))
        return (bits + 7) // 8

    @property
    def peer_payload_bytes(self) -> int:
        """Total packed payload sent by one party, including per-frame padding."""
        return (self.conversion_bits + 7) // 8 + sum(
            (bits + 7) // 8 for round_sizes in self.opening_chunks for bits in round_sizes
        )

    def _issue(self) -> tuple[bytes, bytes]:
        left, right = _random_bits(2 * self.and_gates).reshape(2, self.and_gates)
        mask = _random_bits(3 * self.and_gates)
        triples = np.concatenate((left, right, left & right))
        conversion = issue_score_conversion(self.elements, 1)
        return _pack(mask) + conversion[0], _pack(mask ^ triples) + conversion[1]

    def _check_body(self, body: bytes) -> None:
        if len(body) != self.body_bytes:
            raise SharedMPCError("Boolean carry comparison body differs from its slot")
        for bits, end in (
            (3 * self.and_gates, self._triple_bytes),
            (self.conversion_bits, self._triple_bytes + (self.conversion_bits + 7) // 8),
        ):
            if bits % 8 and body[end - 1] >> (bits % 8):
                raise SharedMPCError("Boolean carry comparison body has invalid padding")

    async def run(self, party: SharedComputeParty, difference: SharedTensor) -> SharedTensor:
        """Consume exactly one slot before sending the first masked opening."""
        runtime, peer = party.runtime, party.peer
        try:
            runtime._check(difference)
            if difference.shape != self.shape:
                raise SharedMPCError("Boolean carry comparison input differs from its admitted shape")
            source = self.check(party)
            body = source._take(self)
            runtime._burn_ledger.burn(runtime.session_id, runtime.party, "boolean comparison", self.operation_id)
            operations = iter(self.frame_operations)
            rounds = iter(self.opening_chunks)
            triples = _unpack(body[:self._triple_bytes], 3 * self.and_gates).reshape(
                3, self.elements, sum(self.gate_counts),
            )
            offset = 0

            async def exchange(kind: str, local: bytes, count: int) -> bytes:
                runtime.stats.uploaded_bytes += len(local)
                remote = await peer.exchange(kind, next(operations), local)
                runtime.stats.downloaded_bytes += len(remote)
                source.require_active()
                peer.state.channel_id
                if len(remote) != (count + 7) // 8 or (count % 8 and remote[-1] >> (count % 8)):
                    raise SharedMPCError("Boolean carry comparison opening has invalid length or padding")
                return remote

            async def multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
                nonlocal offset
                stop = offset + left.shape[1]
                a, b, c = triples[..., offset:stop]
                offset = stop
                local = np.concatenate(((left ^ a).ravel(), (right ^ b).ravel()))
                chunks = next(rounds)
                if local.size != sum(chunks):
                    raise SharedMPCError("Boolean carry comparison opening differs from its circuit")
                start = 0
                for count in chunks:
                    chunk = local[start:start + count]
                    remote = await exchange("lookup.boolean_carry.and", _pack(chunk), count)
                    chunk ^= _unpack(remote, count)
                    start += count
                d, e = local.reshape(2, *left.shape)
                product = c ^ (d & b) ^ (e & a)
                if runtime.party == 0:
                    product ^= d & e
                return product

            local = _bits(difference.values.ravel(), self.low_bits + 1)
            propagate = local[:, :-1]
            zeros = np.zeros_like(propagate)
            inputs = (propagate, zeros) if runtime.party == 0 else (zeros, propagate)
            generate = await multiply(*inputs)
            while (width := generate.shape[1]) > 1:
                end = width - width % 2
                high = propagate[:, 1:end:2]
                low_generate = generate[:, :end:2]
                if width == 2:
                    merged = await multiply(high, low_generate)
                else:
                    merged, merged_propagate = np.split(await multiply(
                        np.concatenate((high, high), axis=1),
                        np.concatenate((low_generate, propagate[:, :end:2]), axis=1),
                    ), 2, axis=1)
                    propagate = np.concatenate((merged_propagate, propagate[:, end:]), axis=1)
                # g_high and p_high are mutually exclusive, so OR is XOR.
                generate = np.concatenate((generate[:, 1:end:2] ^ merged, generate[:, end:]), axis=1)

            bits, dabits = score_conversion_input(body[self._triple_bytes:], generate ^ local[:, -1:])
            remote = await exchange("lookup.boolean_carry.bit", bits, self.conversion_bits)
            result = finish_score_conversion(bits, remote, runtime.party, dabits)
            if offset != triples.shape[-1] or next(rounds, None) is not None or next(operations, None) is not None:
                raise SharedMPCError("Boolean carry comparison did not use its full admitted circuit")
            return SharedTensor(runtime.session_id, self.operation_id, runtime.party, result.reshape(self.shape), 1)
        except BaseException as exc:
            peer.state.abort(f"Boolean carry comparison failed: {type(exc).__name__}")
            party.preprocessing.cancel()
            raise

    def check(self, party: SharedComputeParty) -> BooleanComparisonInventory:
        return _check_slot(self, party)


def _floor_gate_counts(low: int, high: int) -> tuple[int, ...]:
    counts = [low + high]
    while low > 1 or high > 1:
        counts.append((1 if low == 2 else 2 * (low // 2)) + 2 * (high // 2))
        low, high = (low + 1) // 2, (high + 1) // 2
    return (*counts, 1)


def _root_merge_counts(width: int) -> tuple[int, ...]:
    counts = []
    while width > 1:
        counts.append(1 if width == 2 else 2 * (width // 2))
        width = (width + 1) // 2
    return tuple(counts)


@dataclass(frozen=True, slots=True)
class BooleanCarryTruncation:
    """Exact signed floor via Boolean carries of two reduced additive shares."""

    operation_id: str
    shape: tuple[int, ...]
    bits: int
    signed_bound: int
    opened_elements: ClassVar[int] = 0
    gate_counts: tuple[int, ...] = field(init=False)
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not self.operation_id
            or type(self.bits) is not int or not 1 <= self.bits <= MAX_BOOLEAN_FLOOR_SHIFT
            or type(self.signed_bound) is not int or not 0 <= self.signed_bound < 1 << (MAX_BOOLEAN_FLOOR_BITS - 1)
            or 2 * prod(shape) > _MAX_FRAME_BITS
        ):
            raise SharedMPCError("Boolean carry floor has invalid identity, shape, shift or signed bound")
        object.__setattr__(self, "shape", shape)
        if self.width - self.bits == 1:
            counts = (self.bits, *_root_merge_counts(self.bits))
        elif self.parallel_roots:
            low, full = _root_merge_counts(self.bits), _root_merge_counts(self.width)
            counts = (self.width, *(count + (low[i] if i < len(low) else 0) for i, count in enumerate(full)))
        else:
            counts = _floor_gate_counts(self.bits, self.width - self.bits)
        object.__setattr__(self, "gate_counts", counts)
        if any(len(name.encode()) > 128 for name in self.frame_operations):
            raise SharedMPCError("Boolean carry floor frame identity is too long")
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.boolean-carry-floor.v1", self.operation_id, shape, self.bits, self.signed_bound, self.gate_counts,
        ]))

    @property
    def width(self) -> int:
        return max(self.bits, self.signed_bound.bit_length()) + 1

    @property
    def parallel_roots(self) -> bool:
        return (self.width - 1).bit_length() == (max(self.bits, self.width - self.bits) - 1).bit_length()

    @property
    def elements(self) -> int:
        return prod(self.shape)

    @property
    def and_gates(self) -> int:
        return self.elements * sum(self.gate_counts)

    @property
    def conversion_bits(self) -> int:
        return self.elements if self.width - self.bits == 1 else 2 * self.elements

    @property
    def boolean_opening_bits(self) -> int:
        return 2 * self.and_gates

    @property
    def _seeded(self) -> SeededBooleanMaterial:
        return SeededBooleanMaterial(self.and_gates, self.conversion_bits)

    @property
    def key_bytes(self) -> int:
        return self._seeded.encoded_bytes

    @property
    def body_bytes(self) -> int:
        return self.key_bytes

    @property
    def opening_chunks(self) -> tuple[tuple[int, ...], ...]:
        return _gate_opening_chunks(self.gate_counts, self.elements, _MAX_FRAME_BITS)

    @property
    def frame_operations(self) -> tuple[str, ...]:
        count = sum(map(len, self.opening_chunks))
        return (self.operation_id, *(f"{self.operation_id}.and{i}" for i in range(1, count)),
                f"{self.operation_id}.bit")

    @property
    def exchanges(self) -> int:
        return len(self.frame_operations)

    @property
    def opening_payload_bytes(self) -> int:
        bits = max(self.conversion_bits, *(max(sizes) for sizes in self.opening_chunks))
        return (bits + 7) // 8

    @property
    def peer_payload_bytes(self) -> int:
        return (self.conversion_bits + 7) // 8 + sum(
            (bits + 7) // 8 for sizes in self.opening_chunks for bits in sizes
        )

    def _issue(self) -> tuple[bytes, bytes]:
        return self._seeded.issue()

    def _check_body(self, body: bytes) -> None:
        if len(body) != self.body_bytes:
            raise SharedMPCError("Boolean carry floor body differs from its slot")

    def check(self, party: SharedComputeParty) -> BooleanComparisonInventory:
        return _check_slot(self, party)

    async def run(
        self, party: SharedComputeParty, value: SharedTensor, *, bits: int, signed_bound: int,
    ) -> SharedTensor:
        runtime, peer = party.runtime, party.peer
        try:
            runtime._check(value)
            if (
                value.shape != self.shape or type(bits) is not int or bits != self.bits
                or type(signed_bound) is not int or not 0 <= signed_bound <= self.signed_bound
                or value.scale % (1 << self.bits)
            ):
                raise SharedMPCError("Boolean carry floor differs from its admitted inputs")
            source = self.check(party)
            if peer.stats.sent_frames + self.exchanges > peer.state.commitment.maximum_operations:
                raise SharedMPCError("Boolean carry floor exceeds the remaining peer frame limit")
            body = source._take(self)
            runtime._burn_ledger.burn(runtime.session_id, runtime.party, "boolean carry floor", self.operation_id)
            triples, xor, ring = self._seeded.expand(body, runtime.party)
            operations = iter(self.frame_operations)

            async def exchange(kind: str, local: bytes) -> bytes:
                runtime.stats.uploaded_bytes += len(local)
                remote = await peer.exchange(kind, next(operations), local)
                runtime.stats.downloaded_bytes += len(remote)
                source.require_active()
                peer.state.channel_id
                return remote

            async def open_and(local: bytes) -> bytes:
                return await exchange("lookup.boolean_carry.and", local)

            batch = _ScoreBooleanBatch(
                triples.reshape(3, self.elements, -1), runtime.party, self.opening_chunks, open_and,
            )
            sign = 1 << (self.width - 1)
            local = value.values.ravel() & np.uint64((1 << self.width) - 1)
            bit_shares = _bits(local, self.width)
            sign_only = self.width - bits == 1
            if sign_only:
                # The signed quotient is -1 or 0; the reduced ring's sign bit suffices.
                carry, = await _parallel_floor_carries(bit_shares[:, :-1], (bits,), runtime.party, batch)
                carries = carry ^ bit_shares[:, -1:]
            else:
                if runtime.party == 0:
                    local ^= np.uint64(sign)  # Add the signed bias in the reduced ring.
                    bit_shares[:, -1] ^= 1
                if self.parallel_roots:
                    carries = np.concatenate(
                        await _parallel_floor_carries(bit_shares, (bits, self.width), runtime.party, batch), axis=1,
                    )
                else:
                    carries = await _split_floor_carries(bit_shares, bits, runtime.party, batch)
            batch.finish()
            masked = _pack(carries.ravel() ^ xor)
            remote = await exchange("lookup.boolean_carry.bit", masked)
            converted = finish_score_conversion(masked, remote, runtime.party, ring.reshape(carries.shape))
            if next(operations, None) is not None:
                raise SharedMPCError("Boolean carry floor did not use its full admitted circuit")

            # Add the carry across the floor boundary and subtract wrap in the
            # reduced ring. Unbias in quotient units (the bias is a multiple of 2^bits).
            if sign_only:
                output = -converted
            else:
                low, wrap = converted.T
                output = (local >> np.uint64(bits)) + low - (wrap << np.uint64(self.width - bits))
                if runtime.party == 0:
                    output -= np.uint64(sign >> bits)
            return SharedTensor(runtime.session_id, self.operation_id, runtime.party,
                                output.reshape(self.shape), value.scale >> bits)
        except BaseException as exc:
            peer.state.abort(f"Boolean carry floor failed: {type(exc).__name__}")
            party.preprocessing.cancel()
            raise


async def _parallel_floor_carries(
    local: np.ndarray, widths: tuple[int, ...], party: int, batch: _ScoreBooleanBatch,
) -> tuple[np.ndarray, ...]:
    zeros = np.zeros_like(local)
    inputs = (local, zeros) if party == 0 else (zeros, local)
    generate = await batch.multiply(*inputs)
    trees = [(generate[:, :width], local[:, :width]) for width in widths]
    while any(g.shape[1] > 1 for g, _ in trees):
        left, right, ends = [], [], []
        for g, p in trees:
            width = g.shape[1]
            end = width - width % 2
            high = p[:, 1:end:2]
            left.append(high)
            right.append(g[:, :end:2])
            if width > 2:
                left.append(high)
                right.append(p[:, :end:2])
            ends.append(end)
        merged = await batch.multiply(np.concatenate(left, axis=1), np.concatenate(right, axis=1))
        offset = 0
        for i, ((g, p), end) in enumerate(zip(trees, ends, strict=True)):
            pairs = end // 2
            next_g = np.concatenate((g[:, 1:end:2] ^ merged[:, offset:offset + pairs], g[:, end:]), axis=1)
            offset += pairs
            if g.shape[1] > 2:
                p = np.concatenate((merged[:, offset:offset + pairs], p[:, end:]), axis=1)
                offset += pairs
            trees[i] = next_g, p
    return tuple(g for g, _ in trees)


async def _split_floor_carries(
    local: np.ndarray, bits: int, party: int, batch: _ScoreBooleanBatch,
) -> np.ndarray:
    zeros = np.zeros_like(local)
    inputs = (local, zeros) if party == 0 else (zeros, local)
    generate = await batch.multiply(*inputs)
    lo, hi = np.split(generate, (bits,), axis=1)
    lo_propagate, hi_propagate = np.split(local, (bits,), axis=1)
    while lo.shape[1] > 1 or hi.shape[1] > 1:
        low_pairs, high_pairs = lo.shape[1] // 2, hi.shape[1] // 2
        low_end, high_end = 2 * low_pairs, 2 * high_pairs
        low_high = lo_propagate[:, 1:low_end:2]
        high_high = hi_propagate[:, 1:high_end:2]
        left = [low_high, high_high, high_high]
        right = [lo[:, :low_end:2], hi[:, :high_end:2], hi_propagate[:, :high_end:2]]
        if lo.shape[1] > 2:
            left.append(low_high)
            right.append(lo_propagate[:, :low_end:2])
        products = await batch.multiply(np.concatenate(left, axis=1), np.concatenate(right, axis=1))
        lo_merge, hi_merge, hi_prop, lo_prop = np.split(
            products, (low_pairs, low_pairs + high_pairs, low_pairs + 2 * high_pairs), axis=1,
        )
        lo = np.concatenate((lo[:, 1:low_end:2] ^ lo_merge, lo[:, low_end:]), axis=1)
        hi = np.concatenate((hi[:, 1:high_end:2] ^ hi_merge, hi[:, high_end:]), axis=1)
        lo_propagate = np.concatenate((lo_prop, lo_propagate[:, low_end:]), axis=1)
        hi_propagate = np.concatenate((hi_prop, hi_propagate[:, high_end:]), axis=1)
    return np.concatenate((lo, hi ^ await batch.multiply(hi_propagate, lo)), axis=1)


BooleanSlot = BooleanCarryComparison | BooleanCarryTruncation


def _check_slot(slot: BooleanSlot, party: SharedComputeParty) -> BooleanComparisonInventory:
    runtime, peer = party.runtime, party.peer
    source = getattr(party.preprocessing, "boolean_comparisons", None)
    if (
        source is None or party.truncation_method == "probabilistic"
        or (source.session_id, source.party) != (runtime.session_id, runtime.party)
        or (source.graph_digest, source.schedule_digest) != (
            peer.state.commitment.graph_fingerprint, peer.state.commitment.schedule_digest,
        )
    ):
        raise SharedMPCError("Boolean carry comparison lacks peer-bound material")
    if slot.elements > party.max_opening_elements or slot.opening_payload_bytes > peer.max_payload_bytes:
        raise SharedMPCError("Boolean carry comparison exceeds peer opening limits")
    source._check(slot)
    return source


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class BooleanComparisonSchedule:
    """Commit all Boolean slots in decision order before other lookup schedules."""

    base_graph_digest: str
    stages: tuple[tuple[BooleanSlot, ...], ...]
    graph_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            type(self.stages) is not tuple or not 1 <= len(self.stages) <= 4096
            or any(type(stage) is not tuple for stage in self.stages)
            or not 1 <= sum(map(len, self.stages)) <= 4096
        ):
            raise SharedMPCError("Boolean carry comparison schedule has invalid stages")
        slots = self.slots
        if any(type(slot) not in (BooleanCarryComparison, BooleanCarryTruncation) for slot in slots):
            raise SharedMPCError("Boolean carry comparison schedule has invalid slots")
        names = tuple(name for slot in slots for name in slot.frame_operations)
        if (
            type(self.base_graph_digest) is not str or len(self.base_graph_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.base_graph_digest)
            or len(names) > 4096 or len(set(names)) != len(names)
        ):
            raise SharedMPCError("Boolean carry comparison schedule has invalid or colliding operations")
        # Keep the expanded gate-work limit even when delivery uses seeds.
        if self.key_bytes > ADAPTIVE_KEY_LIMIT or sum(3 * slot.and_gates for slot in slots) > 8 * ADAPTIVE_KEY_LIMIT:
            raise SharedMPCError("Boolean carry comparison exceeds the aggregate material budget")
        object.__setattr__(self, "graph_digest", _digest([
            "pllm.boolean-comparison-schedule.v1", self.base_graph_digest,
            [[slot.fingerprint for slot in stage] for stage in self.stages],
        ]))

    @property
    def slots(self) -> tuple[BooleanSlot, ...]:
        return tuple(slot for stage in self.stages for slot in stage)

    @property
    def key_bytes(self) -> int:
        return sum(slot.key_bytes for slot in self.slots)

    @property
    def body_bytes(self) -> int:
        return sum(slot.body_bytes for slot in self.slots)


class BooleanComparisonInventory:
    """One-use, role-local comparison material from an admitted delivery record."""

    def __init__(self, admission: ExactSessionAdmission, party: int, schedule: BooleanComparisonSchedule, read) -> None:
        self.session_id = admission.session_id
        self.graph_digest = admission.graph_digest
        self.schedule_digest = admission.schedule_digest
        self.party = party
        self._lock = Lock()
        self._cancelled = False
        self._material: dict[str, tuple[str, bytes]] = {}
        self._truncations = {
            slot.operation_id: slot for slot in schedule.slots if isinstance(slot, BooleanCarryTruncation)
        }
        try:
            for slot in schedule.slots:
                body = bytes(read(slot.body_bytes))
                slot._check_body(body)
                self._material[slot.operation_id] = (slot.fingerprint, body)
        except BaseException:
            self.cancel()
            raise

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("Boolean comparison inventories cannot be copied or serialized")

    @property
    def remaining(self) -> int:
        with self._lock:
            return len(self._material)

    def lookup_truncation(self, operation: str) -> BooleanCarryTruncation | None:
        return self._truncations.get(operation)

    def _lookup(self, slot: BooleanSlot) -> bytes:
        item = self._material.get(slot.operation_id)
        if self._cancelled or item is None:
            raise SharedMPCError("Boolean carry comparison material is unavailable or consumed")
        fingerprint, body = item
        if fingerprint != slot.fingerprint:
            raise SharedMPCError("Boolean carry comparison differs from its admitted slot")
        return body

    def _check(self, slot: BooleanSlot) -> None:
        with self._lock:
            self._lookup(slot)

    def _take(self, slot: BooleanSlot) -> bytes:
        with self._lock:
            body = self._lookup(slot)
            del self._material[slot.operation_id]
            return body

    def require_active(self) -> None:
        with self._lock:
            if self._cancelled:
                raise SharedMPCError("Boolean carry comparison material was cancelled")

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._material.clear()
