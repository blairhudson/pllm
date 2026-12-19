"""Exact signed floors using only the stock arithmetic Beaver multiplications."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor, _shape

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class CarryFloor:
    """Bounded signed floor of an additive share, using two private-input carries.

    Add the public midpoint and take each local share modulo ``2**width``.
    Their sum modulo this base is now the nonnegative shifted input. The
    lower carry completes the local quotient; the full carry removes wrap.
    The individual share bits are party-owned inputs to ordinary Beaver
    products and never opened. All circuit dimensions are public.
    """

    operation_id: str
    shape: tuple[int, ...]
    bits: int
    signed_bound: int

    def __post_init__(self) -> None:
        if (
            type(self.operation_id) is not str or not self.operation_id
            or type(self.bits) is not int or not 0 < self.bits < 63
            or type(self.signed_bound) is not int or not 0 <= self.signed_bound < 1 << 62
        ):
            raise SharedMPCError("carry floor requires a supported shift and strict signed bound")
        object.__setattr__(self, "shape", _shape(self.shape))

    @property
    def width(self) -> int:
        return max(self.bits + 1, self.signed_bound.bit_length() + 1)

    def _levels(self) -> Iterator[tuple[str, tuple[int, ...]]]:
        low, high = self.bits, self.width - self.bits
        level = 0
        while low > 1 or high > 1:
            pairs = low // 2 + high // 2
            yield f"{self.operation_id}.carry{level}", (*self.shape, 2 * pairs)
            low, high = (low + 1) // 2, (high + 1) // 2
            level += 1

    def products(self) -> dict[str, tuple[int, ...]]:
        return {
            f"{self.operation_id}.generate": (*self.shape, self.width),
            **dict(self._levels()),
            f"{self.operation_id}.wrap": self.shape,
        }

    async def run(self, party: SharedComputeParty, value: SharedTensor) -> SharedTensor:
        runtime = party.runtime
        runtime._check(value)
        divisor = 1 << self.bits
        if value.shape != self.shape or value.scale % divisor:
            raise SharedMPCError("carry floor input differs from its planned shape or scale")

        async def multiply(name: str, left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return (await party.multiply(
                SharedTensor(value.session_id, f"{name}.left", value.party, left, 1),
                SharedTensor(value.session_id, f"{name}.right", value.party, right, 1),
                name,
            )).values

        base = 1 << self.width
        midpoint = base // 2
        local = (value.values + np.uint64(midpoint if value.party == 0 else 0)) & np.uint64(base - 1)
        words = (local[..., None] >> np.arange(self.width, dtype=np.uint64)) & np.uint64(1)
        zeros = np.zeros_like(words)
        left, right = (words, zeros) if value.party == 0 else (zeros, words)
        generate = await multiply(f"{self.operation_id}.generate", left, right)
        propagate = words - np.uint64(2) * generate

        low = (generate[..., :self.bits], propagate[..., :self.bits])
        high = (generate[..., self.bits:], propagate[..., self.bits:])
        for name, _ in self._levels():
            right_propagates = [p[..., 1::2] for _, p in (low, high)]
            lower_generates = [g[..., :g.shape[-1] - 1:2] for g, _ in (low, high)]
            lower_propagates = [p[..., :p.shape[-1] - 1:2] for _, p in (low, high)]
            pairs = [p.shape[-1] for p in right_propagates]
            products = await multiply(
                name, np.concatenate(right_propagates * 2, axis=-1),
                np.concatenate(lower_generates + lower_propagates, axis=-1),
            )
            low_g, high_g, low_p, high_p = np.split(
                products, (pairs[0], sum(pairs), sum(pairs) + pairs[0]), axis=-1,
            )
            low = _combine(low, low_g, low_p)
            high = _combine(high, high_g, high_p)

        lower_carry = low[0][..., 0]
        wrap = high[0][..., 0] + await multiply(f"{self.operation_id}.wrap", high[1][..., 0], lower_carry)
        quotient = (local >> np.uint64(self.bits)) + lower_carry - np.uint64(base // divisor) * wrap
        if value.party == 0:
            quotient -= np.uint64(midpoint // divisor)
        return SharedTensor(value.session_id, f"{self.operation_id}.result", value.party, quotient, value.scale // divisor)


def _combine(segment, merged_generate, merged_propagate):
    generate, propagate = segment
    tail = generate.shape[-1] - generate.shape[-1] % 2
    return (
        np.concatenate((generate[..., 1::2] + merged_generate, generate[..., tail:]), axis=-1),
        np.concatenate((merged_propagate, propagate[..., tail:]), axis=-1),
    )
