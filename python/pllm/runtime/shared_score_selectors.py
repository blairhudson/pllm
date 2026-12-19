"""Threshold shares from an admitted score opening."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from secrets import token_bytes

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_score_fusion_interval import evaluate_interval_batch
from .shared_score_fusion_packed import issue_score_conversion, score_conversion_bytes, score_conversion_input


def evaluate_score_selectors(
    body: bytes, party: int, bits: int, opened: np.ndarray, changes: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """At each score change, share the bit that the original input crossed it."""
    if not changes:
        return np.empty((*opened.shape, 0), dtype=np.uint64)
    return np.stack(tuple(
        evaluate_interval_batch(body, party, bits, opened, ((threshold, 1),), 1).reshape(opened.shape)
        for threshold, _ in changes
    ), axis=-1)


def _pack(bits: np.ndarray) -> bytes:
    return np.packbits(bits, bitorder="little").tobytes()


def _unpack(payload: bytes, count: int) -> np.ndarray:
    if len(payload) != (count + 7) // 8 or (count % 8 and payload[-1] >> (count % 8)):
        raise SharedMPCError("score Boolean share has invalid length or padding")
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8), count=count, bitorder="little")


def _random_bits(count: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(token_bytes((count + 7) // 8), dtype=np.uint8),
                         count=count, bitorder="little")


def _bits(words: np.ndarray, width: int) -> np.ndarray:
    return ((words[..., None] >> np.arange(width, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8)


def _gate_opening_chunks(
    gate_counts: tuple[int, ...], lanes: int, max_bits: int,
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(min(max_bits, count - start) for start in range(0, count, max_bits))
        for count in (2 * lanes * gates for gates in gate_counts)
    )


def _issue_boolean_triples(
    gate_count: int, *, secret_bits: np.ndarray | None = None,
) -> tuple[bytes, bytes]:
    left, right = _random_bits(2 * gate_count).reshape(2, gate_count)
    triples = np.concatenate((left, right, left & right))
    secret = triples if secret_bits is None else np.concatenate((secret_bits, triples))
    random_share = _random_bits(secret.size)
    return _pack(random_share), _pack(random_share ^ secret)


class _ScoreBooleanBatch:
    """Consume the committed Beaver triples in order, one packed batch per circuit round."""

    def __init__(
        self, triples: np.ndarray, party: int, chunks: tuple[tuple[int, ...], ...],
        exchange: Callable[[bytes], Awaitable[bytes]],
    ) -> None:
        self._triples = triples
        self._party = party
        self._chunks = iter(chunks)
        self._exchange = exchange
        self._offset = 0

    async def multiply(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        stop = self._offset + left.shape[1]
        a, b, c = self._triples[..., self._offset:stop]
        self._offset = stop
        local = np.concatenate(((left ^ a).ravel(), (right ^ b).ravel()))
        chunks = next(self._chunks, ())
        if local.size != sum(chunks):
            raise SharedMPCError("score Boolean openings differ from their circuit")
        start = 0
        for size in chunks:
            share = local[start:start + size]
            share ^= _unpack(await self._exchange(_pack(share)), size)
            start += size
        d, e = local.reshape(2, *left.shape)
        product = c ^ (d & b) ^ (e & a)
        if self._party == 0:
            product ^= d & e
        return product

    def finish(self) -> None:
        if self._offset != self._triples.shape[-1] or next(self._chunks, None) is not None:
            raise SharedMPCError("score Boolean circuit left unused material")


@dataclass(slots=True)
class _Comparison:
    """Groups of adjacent bits, low first, compared against public words."""

    greater: np.ndarray
    equal: np.ndarray

    @classmethod
    def start(cls, private: np.ndarray, public: np.ndarray, party: int) -> _Comparison:
        equal = private ^ (public ^ 1) if party == 0 else np.broadcast_to(private, public.shape)
        return cls(private & (public ^ 1), equal)

    @property
    def wide(self) -> bool:
        return self.greater.shape[-1] > 1

    def operands(self) -> tuple[np.ndarray, np.ndarray]:
        width = self.greater.shape[-1] // 2 * 2
        higher_equal = self.equal[..., 1:width:2]
        return (
            np.stack((higher_equal, higher_equal), axis=-1),
            np.stack((self.greater[..., :width:2], self.equal[..., :width:2]), axis=-1),
        )

    def merge(self, products: np.ndarray) -> None:
        width = products.shape[-2] * 2
        # hi>q OR (hi=q AND lo>q); the two terms cannot both hold.
        greater = self.greater[..., 1:width:2] ^ products[..., 0]
        self.greater = np.concatenate((greater, self.greater[..., width:]), axis=-1)
        self.equal = np.concatenate((products[..., 1], self.equal[..., width:]), axis=-1)

    @classmethod
    def paired(cls, private: np.ndarray, public: np.ndarray, products: np.ndarray, party: int) -> _Comparison:
        """Reuse each private two-bit product across all public comparisons."""
        width = 2 * products.shape[-1]
        low, high = private[..., :width:2], private[..., 1:width:2]
        one = np.uint8(party == 0)
        equal = np.stack((one ^ low ^ high ^ products, low ^ products, high ^ products, products), axis=-1)
        greater = np.stack((low ^ high ^ products, high, products, np.zeros_like(products)), axis=-1)
        words = (public[..., :width:2] | (public[..., 1:width:2] << 1))[..., None]
        pairs = cls(
            np.take_along_axis(greater, words, axis=-1)[..., 0],
            np.take_along_axis(equal, words, axis=-1)[..., 0],
        )
        if width != public.shape[-1]:
            last = cls.start(private[..., width:], public[..., width:], party)
            pairs.greater = np.concatenate((pairs.greater, last.greater), axis=-1)
            pairs.equal = np.concatenate((pairs.equal, last.equal), axis=-1)
        return pairs


@dataclass(frozen=True, slots=True)
class BooleanScoreSelectors:
    """Stock batched Boolean Beaver comparisons followed by stock daBits."""

    bits: int
    low_bits: int
    thresholds: tuple[int, ...]
    paired_high: bool = field(default=False, kw_only=True)
    gate_counts: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not 1 <= self.low_bits < self.bits or not self.thresholds or type(self.paired_high) is not bool:
            raise SharedMPCError("score Boolean comparator has invalid geometry")
        low_mask = (1 << self.low_bits) - 1
        residue = self.thresholds[0] & low_mask
        if any(not 0 < t < 1 << self.bits or (t & low_mask) != residue for t in self.thresholds):
            raise SharedMPCError("score Boolean thresholds do not share an admitted low-bit residue")
        lower, upper = self.low_bits, self.bits - self.low_bits
        query_count = len(self.thresholds) + 1
        counts = []
        while lower > 1 or upper > 1:
            # The first upper merge can share one AND per private pair across
            # every public query. All remaining merges use two ANDs per pair.
            upper_cost = upper // 2 * (1 if self.paired_high and not counts else 2 * query_count)
            counts.append(4 * (lower // 2) + upper_cost)
            lower, upper = (lower + 1) // 2, (upper + 1) // 2
        counts.append(query_count)
        object.__setattr__(self, "gate_counts", tuple(counts))

    def bit_material_count(self, lanes: int) -> int:
        return lanes * (self.bits + 3 * sum(self.gate_counts))

    def key_bytes(self, lanes: int) -> int:
        return (self.bit_material_count(lanes) + 7) // 8 + score_conversion_bytes(lanes, len(self.thresholds))

    def opening_chunks(self, lanes: int, max_bits: int) -> tuple[tuple[int, ...], ...]:
        return _gate_opening_chunks(self.gate_counts, lanes, max_bits)

    def issue(self, point: np.ndarray) -> tuple[bytes, bytes]:
        mask = _bits(point.ravel(), self.bits).ravel()
        left, right = _issue_boolean_triples(point.size * sum(self.gate_counts), secret_bits=mask)
        conversion = issue_score_conversion(point.size, len(self.thresholds))
        return left + conversion[0], right + conversion[1]

    async def prepare_conversion(
        self, body: bytes, party: int, opened: np.ndarray,
        exchange: Callable[[bytes], Awaitable[bytes]], *, max_opening_bits: int,
    ) -> tuple[bytes, np.ndarray]:
        lanes = opened.size
        if len(body) != self.key_bytes(lanes):
            raise SharedMPCError("score Boolean body differs from its opening shape")
        count = self.bit_material_count(lanes)
        end = (count + 7) // 8
        data = _unpack(body[:end], count)
        mask = data[:lanes * self.bits].reshape(lanes, 1, self.bits)
        triples = data[lanes * self.bits:].reshape(3, lanes, sum(self.gate_counts))
        batch = _ScoreBooleanBatch(triples, party, self.opening_chunks(lanes, max_opening_bits), exchange)

        async def multiply(operands: tuple[tuple[np.ndarray, np.ndarray], ...]) -> np.ndarray:
            left, right = (np.concatenate([part.reshape(lanes, -1) for part in side], axis=1)
                           for side in zip(*operands, strict=True))
            return await batch.multiply(left, right)

        y = opened.reshape(lanes, 1)
        thresholds = np.asarray(self.thresholds, dtype=np.uint64)
        shifted = (y - thresholds) & np.uint64((1 << self.bits) - 1)
        queries = np.concatenate((y, shifted), axis=1)
        # All score thresholds are congruent modulo 2**low_bits. Evaluate
        # one lower group for y, one for every shifted query collectively.
        lower = _Comparison.start(mask[..., :self.low_bits], _bits(queries[:, :2], self.low_bits), party)
        high = mask[..., self.low_bits:]
        public_high = _bits(queries >> self.low_bits, self.bits - self.low_bits)
        paired_width = high.shape[-1] // 2
        if self.paired_high and paired_width:
            width = paired_width * 2
            low_operands = (lower.operands(),) if lower.wide else ()
            product = await multiply((*low_operands, (high[..., :width:2], high[..., 1:width:2])))
            if low_operands:
                shape = low_operands[0][0].shape
                lower.merge(product[:, :-paired_width].reshape(shape))
            upper = _Comparison.paired(high, public_high, product[:, None, -paired_width:], party)
        else:
            upper = _Comparison.start(high, public_high, party)
        while lower.wide or upper.wide:
            states = tuple(state for state in (lower, upper) if state.wide)
            operands = tuple(state.operands() for state in states)
            product = await multiply(operands)
            start = 0
            for state, (left, _) in zip(states, operands, strict=True):
                stop = start + left.size // lanes
                state.merge(product[:, start:stop].reshape(left.shape))
                start = stop
        low_greater = lower.greater[..., 0]
        shifted_greater = np.repeat(low_greater[:, 1:], len(thresholds), axis=1)
        low_greater = np.concatenate((low_greater[:, :1], shifted_greater), axis=1)
        suffix = upper.greater[..., 0] ^ await multiply(((upper.equal[..., 0], low_greater),))
        batch.finish()
        selectors = suffix[:, :1] ^ suffix[:, 1:]
        if party == 0:
            # Suffix parity XOR [y < threshold] yields [z < threshold].
            # Flip the public term to obtain [z >= threshold].
            selectors ^= (y >= thresholds).astype(np.uint8)
        return score_conversion_input(body[end:], selectors)
