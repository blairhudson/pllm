"""Bounded exact lookup of the causal attention score polynomial."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Literal

import numpy as np

from .shared_carry import carry_tree_schedule
from .shared_mpc import (
    SharedMPCError,
    SharedTensor,
    _bounded_elements,
    _shape,
    ring_opening_payload_bytes,
)
from .shared_party import SharedComputeParty
from .shared_reciprocal import check_signed_gap


_MAX_ELEMENTS = 16_384
_MAX_GRID_POINTS = 16_384
ScoreLookupMethod = Literal["raw", "after_first_floor"]


@dataclass(frozen=True, slots=True)
class ScoreLookup:
    """Replace the attention score polynomial with a public change-point schedule.

    Input is the raw signed QK dot at the SDK score-sum scale label (``scale``).
    ``coefficient`` is the public fixed-point inverse-sqrt-width multiplier.
    Both methods return encoded contributions at ``scale`` with future keys
    zeroed. The input bound is a caller-supplied public contract.
    """

    shape: tuple[int, int, int, int]
    scale: int
    coefficient: int
    raw_bound: int
    method: ScoreLookupMethod = "raw"
    thresholds: tuple[int, ...] = field(init=False, repr=False)
    differences: tuple[int, ...] = field(init=False, repr=False)
    last: int = field(init=False, repr=False)
    comparison_bits: int = field(init=False)
    comparison_bound: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if len(shape) != 4 or shape[2] > shape[3]:
            raise SharedMPCError("score lookup causal geometry is invalid")
        _bounded_elements(shape, _MAX_ELEMENTS)
        object.__setattr__(self, "shape", shape)
        if self.method not in ("raw", "after_first_floor"):
            raise SharedMPCError("score lookup method is unsupported")
        scale, coefficient, raw = self.scale, self.coefficient, self.raw_bound
        if type(scale) is not int or scale < 2 or scale & (scale - 1):
            raise SharedMPCError("score lookup scale must be a power of two of at least two")
        if type(coefficient) is not int or not 0 < coefficient <= scale:
            raise SharedMPCError("score lookup coefficient is invalid")
        check_signed_gap(raw)
        check_signed_gap(scale)

        grid_low, grid_high = -raw // scale, raw // scale
        if grid_high - grid_low + 1 > _MAX_GRID_POINTS:
            raise SharedMPCError("score lookup exceeds public grid limit")
        score_low = grid_low * coefficient // scale
        score_high = grid_high * coefficient // scale
        max_score = max(-score_low, score_high)
        if max_score > scale // 2:
            raise SharedMPCError("score lookup exceeds polynomial approximation range")
        square = max_score**2
        for bound in (
            max(-grid_low, grid_high) * coefficient,
            square,
            (square // scale) * (scale // 2),
            scale + score_high + score_high**2 // (2 * scale),
        ):
            check_signed_gap(max(1, bound))

        # Evaluate only the first floor's grid. A change at grid point n
        # starts exactly at raw >= n*S, including negative n.
        stride = scale if self.method == "raw" else 1
        last = scale + score_low + score_low**2 // (2 * scale)
        thresholds, differences = [], []
        for grid in range(grid_low + 1, grid_high + 1):
            score = grid * coefficient // scale
            current = scale + score + score**2 // (2 * scale)
            if current != last:
                thresholds.append(grid * stride)
                differences.append(current - last)
                last = current
        object.__setattr__(self, "thresholds", tuple(thresholds))
        object.__setattr__(self, "differences", tuple(differences))
        object.__setattr__(self, "last", last)

        # A positive bound includes raw -1 and 0, so there is always a
        # change at zero: their encoded scores are -1 and 0 respectively.
        _bounded_elements((*self._active_shape, len(thresholds)), _MAX_ELEMENTS)
        low, high = (-raw, raw) if self.method == "raw" else (grid_low, grid_high)
        below, above = thresholds[-1] - low, high - thresholds[0]
        bound = max(below, above)
        check_signed_gap(bound)
        # Every gap lies in [-2**bits, 2**bits - 1].
        bits = max(1, max(below - 1, above).bit_length())
        object.__setattr__(self, "comparison_bits", bits)
        object.__setattr__(self, "comparison_bound", bound)

    @property
    def _active_shape(self) -> tuple[int, int, int]:
        batch, heads, queries, keys = self.shape
        active = queries * (2 * keys - queries + 1) // 2
        return batch, heads, active

    def exact_truncation_schedule(
        self, *, prefix: str,
    ) -> tuple[tuple[str, tuple[int, ...], int], ...]:
        """Return (operation ID, shape, shift) in exact preprocessing order."""
        if type(prefix) is not str or not prefix:
            raise SharedMPCError("score lookup operation prefix is invalid")
        comparison = (
            f"{prefix}.score_lookup", (*self._active_shape, len(self.thresholds)), self.comparison_bits,
        )
        if self.method == "raw":
            return (comparison,)
        first_floor = (f"{prefix}.score_truncate", self._active_shape, self.scale.bit_length() - 1)
        return first_floor, comparison

    def check_peer(self, party: SharedComputeParty, *, prefix: str) -> None:
        """Preflight the exact backend and all opening shapes before score work."""
        mode = party.truncation_method
        if mode == "probabilistic":
            raise SharedMPCError("score lookup requires exact truncation")
        schedule = self.exact_truncation_schedule(prefix=prefix)
        if mode == "fss" and any(bits > 10 for _, _, bits in schedule):
            raise SharedMPCError("score lookup exceeds pure FSS comparison width")

        admission = party.preprocessing.exact_admission
        slots = {} if admission is None else {slot.operation_id: slot for slot in admission.slots}
        methods = {
            "exact": ("beaver",),
            "fss": ("fss",),
            "fss_lowbits_exact_highbits": ("fss", "hybrid"),
            "fss_lowbits_tree_highbits": ("fss", "hybrid_tree"),
        }
        runtime = party.runtime
        for name, shape, bits in schedule:
            slot = slots.get(name)
            if slot is None or (slot.shape, slot.bits) != (shape, bits) or slot.method not in methods[mode]:
                raise SharedMPCError("score lookup differs from exact session admission")
            if slot.method == "hybrid_tree":
                carries = carry_tree_schedule(name, shape, bits - slot.low_bits)
            else:
                first = 1 if slot.method == "beaver" else slot.low_bits or bits
                carries = ((f"{name}.carry.{bit}", shape) for bit in range(first, bits))
            for operation, dims in ((name, shape), *carries):
                if (
                    prod(dims) > party.max_opening_elements
                    or ring_opening_payload_bytes(
                        runtime.session_id, operation, runtime.party, dims, multiply=operation != name,
                    ) > party.peer.max_payload_bytes
                ):
                    raise SharedMPCError("score lookup exceeds peer opening limit")

    async def evaluate(
        self, party: SharedComputeParty, scores: SharedTensor, *, prefix: str,
    ) -> SharedTensor:
        """Evaluate on one party's shares; only the exact backend exchanges masked data."""
        runtime = party.runtime
        if (
            scores.shape != self.shape or scores.scale != self.scale
            or scores.session_id != runtime.session_id or scores.party != runtime.party
        ):
            raise SharedMPCError("score lookup input differs from schedule or party")
        self.check_peer(party, prefix=prefix)
        schedule = self.exact_truncation_schedule(prefix=prefix)
        # Pack and scatter only public causal positions. Neither access
        # pattern nor comparison count depends on any secret values.
        queries, keys = self.shape[2:]
        rows, columns = np.tril_indices(queries, k=keys - queries, m=keys)
        packed = SharedTensor(
            scores.session_id, f"{prefix}.score_lookup.packed", scores.party,
            np.ascontiguousarray(scores.values[..., rows, columns]), scores.scale,
        )
        if self.method == "after_first_floor":
            name, _, bits = schedule[0]
            packed = await party.truncate(packed, name, bits=bits, signed_bound=self.raw_bound)
        operation, comparison_shape, bits = schedule[-1]
        expanded = SharedTensor(
            scores.session_id, f"{operation}.inputs", scores.party,
            np.ascontiguousarray(np.broadcast_to(packed.values[..., None], comparison_shape)),
            1 << bits,
        )
        gaps = runtime.add_public(expanded, [-t for t in self.thresholds], f"{operation}.gaps")
        floors = await party.truncate(gaps, operation, bits=bits, signed_bound=self.comparison_bound)
        # Floors are -1 below their threshold and 0 at or above it.
        # The weighted differences telescope from the final table value.
        weighted = runtime.mul_public_tensor(floors, self.differences, f"{operation}.deltas")
        reduced = runtime.sum_axis(weighted, -1, f"{operation}.sum")
        values = runtime.add_public(reduced, self.last, f"{operation}.value")
        output = np.zeros(self.shape, dtype=np.uint64)
        output[..., rows, columns] = values.values
        return SharedTensor(scores.session_id, f"{prefix}.exponential", scores.party, output, self.scale)
