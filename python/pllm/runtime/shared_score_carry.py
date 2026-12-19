"""Exact score selectors over additive shares using packed Boolean carries."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_score_fusion_packed import issue_score_conversion, score_conversion_bytes, score_conversion_input
from .shared_score_selectors import (
    _Comparison,
    _ScoreBooleanBatch,
    _bits,
    _gate_opening_chunks,
    _issue_boolean_triples,
    _pack,
    _unpack,
)
from .shared_seeded_boolean import SeededBooleanMaterial


@dataclass(frozen=True, slots=True)
class CarryScoreSelectors:
    """Compute the signs of ``raw - threshold`` in the certified signed ring.

    The thresholds share a low-bit residue. One carry for the entire lower
    group serves all thresholds; upper groups run in the same Boolean batches.
    As with stock Boolean carry comparisons, only Beaver differences and
    masked output bits are exchanged.
    """

    bits: int
    low_bits: int
    thresholds: tuple[int, ...]
    seeded: bool = field(default=False, kw_only=True)
    gate_counts: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.low_bits < self.bits or not self.thresholds or type(self.seeded) is not bool:
            raise SharedMPCError("score carry comparator has invalid geometry")
        divisor = 1 << self.low_bits
        residue = self.thresholds[0] % divisor
        if any(t % divisor != residue or not -(1 << self.bits) < t < 1 << self.bits for t in self.thresholds):
            raise SharedMPCError("score carry thresholds do not share an admitted low-bit residue")
        low, high, count = self.low_bits, self.bits - self.low_bits, len(self.thresholds)
        gates = [low + high * count]
        while low > 1 or high > 1:
            gates.append(2 * (low // 2 + high // 2 * count))
            low, high = (low + 1) // 2, (high + 1) // 2
        gates.append(count)
        object.__setattr__(self, "gate_counts", tuple(gates))

    def _triple_bits(self, lanes: int) -> int:
        return 3 * lanes * sum(self.gate_counts)

    def seeded_material(self, lanes: int) -> SeededBooleanMaterial | None:
        if self.seeded:
            return SeededBooleanMaterial(lanes * sum(self.gate_counts), lanes * len(self.thresholds))
        return None

    def key_bytes(self, lanes: int) -> int:
        material = self.seeded_material(lanes)
        if material is not None:
            return material.encoded_bytes
        return (self._triple_bits(lanes) + 7) // 8 + score_conversion_bytes(lanes, len(self.thresholds))

    def opening_chunks(self, lanes: int, max_bits: int) -> tuple[tuple[int, ...], ...]:
        return _gate_opening_chunks(self.gate_counts, lanes, max_bits)

    def issue(self, lanes: int) -> tuple[bytes, bytes]:
        material = self.seeded_material(lanes)
        if material is not None:
            return material.issue()
        left, right = _issue_boolean_triples(lanes * sum(self.gate_counts))
        conversion = issue_score_conversion(lanes, len(self.thresholds))
        return left + conversion[0], right + conversion[1]

    async def prepare_conversion(
        self, body: bytes, party: int, raw: np.ndarray,
        exchange: Callable[[bytes], Awaitable[bytes]], *, max_opening_bits: int,
    ) -> tuple[bytes, np.ndarray]:
        lanes = raw.size
        if len(body) != self.key_bytes(lanes):
            raise SharedMPCError("score carry body differs from its input shape")
        material = self.seeded_material(lanes)
        if material is None:
            triple_bits = self._triple_bits(lanes)
            end = (triple_bits + 7) // 8
            triples = _unpack(body[:end], triple_bits)
        else:
            triples, xor, ring = material.expand(body, party)
        triples = triples.reshape(3, lanes, sum(self.gate_counts))
        batch = _ScoreBooleanBatch(triples, party, self.opening_chunks(lanes, max_opening_bits), exchange)

        values = raw.reshape(lanes, 1)
        if party == 0:
            bias = np.asarray(self.thresholds, dtype=np.int64).view(np.uint64)
            values = values - bias
        local = np.broadcast_to(_bits(values, self.bits + 1), (lanes, len(self.thresholds), self.bits + 1))
        low = local[:, :1, :self.low_bits]
        high = local[..., self.low_bits:self.bits]
        propagate = np.concatenate((low.reshape(lanes, -1), high.reshape(lanes, -1)), axis=1)
        zeros = np.zeros_like(propagate)
        operands = (propagate, zeros) if party == 0 else (zeros, propagate)
        generate = await batch.multiply(*operands)
        # For an addition, the group-generate and group-propagate bits are
        # disjoint, and obey the same merge as greater and equal.
        lower = _Comparison(generate[:, None, :self.low_bits], low)
        upper = _Comparison(generate[:, self.low_bits:].reshape(high.shape), high)
        while lower.wide or upper.wide:
            states = tuple(state for state in (lower, upper) if state.wide)
            operands = tuple(state.operands() for state in states)
            left, right = (np.concatenate([part.reshape(lanes, -1) for part in side], axis=1)
                           for side in zip(*operands, strict=True))
            product = await batch.multiply(left, right)
            start = 0
            for state, (part, _) in zip(states, operands, strict=True):
                stop = start + part.size // lanes
                state.merge(product[:, start:stop].reshape(part.shape))
                start = stop
        carry = upper.greater[..., 0] ^ await batch.multiply(
            upper.equal[..., 0], np.broadcast_to(lower.greater[..., 0], upper.equal.shape[:-1]),
        )
        batch.finish()
        selectors = carry ^ local[..., -1] ^ np.uint8(party == 0)
        if material is not None:
            return _pack(selectors.ravel() ^ xor), ring.reshape(selectors.shape)
        return score_conversion_input(body[end:], selectors)
