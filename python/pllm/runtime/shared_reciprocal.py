"""Exact lookup of the four-step fixed-point attention reciprocal."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor, _bounded_elements, ring_opening_payload_bytes
from .shared_party import SharedComputeParty


_MAX_SHIFT = 10
_MAX_ENUMERATED = 16_384
_MAX_ELEMENTS = 16_384


def check_signed_gap(bound: int) -> None:
    if type(bound) is not int or not 0 < bound < 1 << 62:
        raise SharedMPCError("exact truncation requires a strict signed gap")


@dataclass(frozen=True, slots=True)
class _Row:
    thresholds: tuple[int, ...]
    differences: tuple[int, ...]
    last: int


@dataclass(frozen=True, slots=True)
class ReciprocalLookup:
    rows: tuple[_Row, ...]
    shape: tuple[int, int, int]
    span: int
    probability_scale: int

    @property
    def bits(self) -> int:
        return self.span.bit_length()

    @classmethod
    def build(
        cls,
        *,
        batch: int,
        heads: int,
        query_tokens: int,
        key_tokens: int,
        scale: int,
        probability_scale: int,
        offset_min: int,
        offset_max: int,
        exponential_bound: int,
    ) -> ReciprocalLookup:
        """Certify and enumerate each causal row's public denominator interval."""
        if not 0 < query_tokens <= key_tokens <= probability_scale or min(batch, heads) <= 0:
            raise SharedMPCError("reciprocal lookup geometry is invalid")
        if not 0 < scale + offset_min <= scale + offset_max <= exponential_bound:
            raise SharedMPCError("reciprocal lookup denominator bounds are invalid")
        _bounded_elements((batch, heads, query_tokens), _MAX_ELEMENTS)
        # Retain the Newton path's conservative signed-gap admission even
        # though these products are evaluated publicly in unbounded integers.
        first_count = key_tokens - query_tokens + 1
        initializer = round(probability_scale / first_count)
        denominator_bound = exponential_bound * key_tokens
        refined_bound = 2 * probability_scale + 2
        residual_bound = 2 * probability_scale + 1
        for inverse_bound in (initializer + 1, refined_bound):
            check_signed_gap(denominator_bound * inverse_bound)
            check_signed_gap(inverse_bound * residual_bound)

        offset_range = offset_max - offset_min
        span = key_tokens * offset_range
        if span.bit_length() > _MAX_SHIFT:
            raise SharedMPCError("reciprocal lookup exceeds supported comparison width")
        count_sum = query_tokens * (first_count + key_tokens) // 2
        if count_sum * offset_range + query_tokens > _MAX_ENUMERATED:
            raise SharedMPCError("reciprocal lookup exceeds public enumeration limit")

        max_changes = _MAX_ELEMENTS // (batch * heads)
        rows = []
        changes = 0
        for count in range(first_count, key_tokens + 1):
            # Match the legacy double-precision division and ties-to-even rounding.
            initial = round(probability_scale / count)
            inverse_bounds = (initial + 1, refined_bound, refined_bound, refined_bound)
            baseline = count * scale
            thresholds, differences = [], []
            last = 0
            variation = 0
            for offset in range(count * offset_min, count * offset_max + 1):
                denominator = baseline + offset
                inverse = initial
                for bound in inverse_bounds:
                    if abs(inverse) > bound:
                        raise SharedMPCError("reciprocal lookup exceeds Newton inverse bound")
                    residual = 2 * probability_scale - denominator * inverse // scale
                    if abs(residual) > residual_bound:
                        raise SharedMPCError("reciprocal lookup exceeds Newton signed bounds")
                    inverse = inverse * residual // probability_scale
                if abs(inverse) > refined_bound:
                    raise SharedMPCError("reciprocal lookup exceeds Newton inverse bound")
                if offset != count * offset_min and inverse != last:
                    changes += 1
                    if changes > max_changes:
                        raise SharedMPCError("reciprocal lookup comparison shape is too large")
                    thresholds.append(denominator)
                    differences.append(inverse - last)
                    variation += abs(inverse - last)
                last = inverse
            if abs(last) + variation >= 1 << 62:
                raise SharedMPCError("reciprocal lookup sum exceeds signed ring range")
            rows.append(_Row(tuple(thresholds), tuple(differences), last))
        return cls(tuple(rows), (batch, heads, changes), span, probability_scale)

    def check_peer(self, party: SharedComputeParty, operation_id: str) -> None:
        if self.shape[-1] and (
            prod(self.shape) > party.max_opening_elements
            or ring_opening_payload_bytes(
                party.runtime.session_id, operation_id, party.runtime.party, self.shape, multiply=False,
            ) > party.peer.max_payload_bytes
        ):
            raise SharedMPCError("reciprocal lookup exceeds peer opening limit")

    async def evaluate(
        self, party: SharedComputeParty, denominator: SharedTensor, *, prefix: str,
    ) -> SharedTensor:
        runtime = party.runtime
        operation_id = f"{prefix}.inverse_lookup"
        self.check_peer(party, operation_id)
        if denominator.shape != (*self.shape[:2], len(self.rows), 1):
            raise SharedMPCError("reciprocal lookup denominator shape differs from schedule")
        result = runtime.mul_public(denominator, 0, f"{operation_id}.zero")
        if self.shape[-1]:
            counts = [len(row.thresholds) for row in self.rows]
            inputs = SharedTensor(
                denominator.session_id, f"{operation_id}.inputs", denominator.party,
                np.repeat(denominator.values[..., 0], counts, axis=-1), 1 << self.bits,
            )
            # Subtracting the absolute threshold cancels count*S locally.
            # Each remaining gap is strictly inside (-2**bits, 2**bits).
            gaps = runtime.add_public(
                inputs, [-t for row in self.rows for t in row.thresholds], f"{operation_id}.gaps",
            )
            floors = await party.truncate(gaps, operation_id, bits=self.bits, signed_bound=self.span)
            weighted = runtime.mul_public_tensor(
                floors, [d for row in self.rows for d in row.differences], f"{operation_id}.delta",
            )
            start = 0
            for i, count in enumerate(counts):
                result.values[..., i, 0] = weighted.values[..., start:start + count].sum(
                    axis=-1, dtype=np.uint64,
                )
                start += count
        last = np.array([row.last for row in self.rows], dtype=np.int64)[:, None]
        inverse = runtime.add_public(result, last, f"{operation_id}.value")
        return runtime.reinterpret_scale(inverse, self.probability_scale, f"{prefix}.inverse")
