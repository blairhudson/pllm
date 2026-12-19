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
from .shared_score_fusion_packed import (
    finish_score_conversion,
    issue_score_conversion,
    score_conversion_bytes,
    score_conversion_input,
)
from .shared_score_selectors import _bits, _pack, _random_bits, _unpack

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


# Match the packed Boolean opening bound of the score-selector circuit.
_MAX_FRAME_BITS = ADAPTIVE_FLOOR_LIMIT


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
        if self.elements > party.max_opening_elements or self.opening_payload_bytes > peer.max_payload_bytes:
            raise SharedMPCError("Boolean carry comparison exceeds peer opening limits")
        source._check(self)
        return source


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class BooleanComparisonSchedule:
    """Commit all Boolean slots in decision order before other lookup schedules."""

    base_graph_digest: str
    stages: tuple[tuple[BooleanCarryComparison, ...], ...]
    graph_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            type(self.stages) is not tuple or not 1 <= len(self.stages) <= 4096
            or any(type(stage) is not tuple for stage in self.stages)
            or not 1 <= sum(map(len, self.stages)) <= 4096
        ):
            raise SharedMPCError("Boolean carry comparison schedule has invalid stages")
        slots = self.slots
        if any(type(slot) is not BooleanCarryComparison for slot in slots):
            raise SharedMPCError("Boolean carry comparison schedule has invalid slots")
        names = tuple(name for slot in slots for name in slot.frame_operations)
        if (
            type(self.base_graph_digest) is not str or len(self.base_graph_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.base_graph_digest)
            or len(names) > 4096 or len(set(names)) != len(names)
        ):
            raise SharedMPCError("Boolean carry comparison schedule has invalid or colliding operations")
        # Material cap also bounds exact Boolean work: each gate costs three
        # stored bits per role and exactly two masked bits opened per role.
        if self.key_bytes > ADAPTIVE_KEY_LIMIT:
            raise SharedMPCError("Boolean carry comparison exceeds the aggregate material budget")
        object.__setattr__(self, "graph_digest", _digest([
            "pllm.boolean-comparison-schedule.v1", self.base_graph_digest,
            [[slot.fingerprint for slot in stage] for stage in self.stages],
        ]))

    @property
    def slots(self) -> tuple[BooleanCarryComparison, ...]:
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

    def _lookup(self, slot: BooleanCarryComparison) -> bytes:
        item = self._material.get(slot.operation_id)
        if self._cancelled or item is None:
            raise SharedMPCError("Boolean carry comparison material is unavailable or consumed")
        fingerprint, body = item
        if fingerprint != slot.fingerprint:
            raise SharedMPCError("Boolean carry comparison differs from its admitted slot")
        return body

    def _check(self, slot: BooleanCarryComparison) -> None:
        with self._lock:
            self._lookup(slot)

    def _take(self, slot: BooleanCarryComparison) -> bytes:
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
