from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class RMSNormApproximation:
    """Public fixed-point tangent used for inverse square root."""

    weight: np.ndarray
    intercept: int
    slope: int
    epsilon: int
    scale: int
    minimum_statistic: int
    maximum_statistic: int
    maximum_sampled_relative_error: float

    def __post_init__(self) -> None:
        raw_weight = np.asarray(self.weight)
        if raw_weight.ndim != 1 or raw_weight.size == 0:
            raise SharedMPCError("RMSNorm weight must be a non-empty vector")
        if not np.issubdtype(raw_weight.dtype, np.integer):
            raise SharedMPCError("RMSNorm weight must contain integers")
        if int(raw_weight.min()) < -(1 << 63) or int(raw_weight.max()) >= 1 << 63:
            raise SharedMPCError("RMSNorm weight exceeds signed ring range")
        weight = np.ascontiguousarray(raw_weight, dtype=np.int64)
        weight.setflags(write=False)
        if self.scale < 2 or self.scale & (self.scale - 1):
            raise SharedMPCError("RMSNorm scale must be a power of two of at least two")
        if self.epsilon < 0:
            raise SharedMPCError("RMSNorm epsilon cannot be negative")
        if not 0 < self.minimum_statistic < self.maximum_statistic:
            raise SharedMPCError("RMSNorm calibration interval is invalid")
        if self.epsilon < self.minimum_statistic:
            raise SharedMPCError("RMSNorm epsilon does not enforce calibrated lower bound")
        if not 0 < self.maximum_sampled_relative_error < 1:
            raise SharedMPCError("RMSNorm relative-error limit is invalid")
        samples = np.linspace(self.minimum_statistic, self.maximum_statistic, 65537)
        estimate = self.intercept + samples * self.slope / self.scale
        expected = self.scale / np.sqrt(samples / self.scale)
        if (
            float(np.max(np.abs(estimate - expected) / expected))
            > self.maximum_sampled_relative_error
        ):
            raise SharedMPCError("RMSNorm approximation exceeds its relative-error limit")
        object.__setattr__(self, "weight", weight)


    def bounds(self, signed_bound: int, *, refine_inverse: bool = False) -> RMSNormBounds:
        approximation = self
        width = int(approximation.weight.size)
        mean_scale = 1 << (approximation.scale.bit_length() - 1 + (width - 1).bit_length())
        mean_coefficient = round(Fraction(mean_scale, width))
        square = signed_bound * signed_bound
        square_scaled = (square >> (approximation.scale.bit_length() - 1)) + 1
        mean_product = square_scaled * width * mean_coefficient
        statistic = (mean_product >> (mean_scale.bit_length() - 1)) + 1
        statistic += approximation.epsilon
        inverse_product = statistic * abs(approximation.slope)
        inverse = (
            (inverse_product >> (approximation.scale.bit_length() - 1))
            + abs(approximation.intercept)
            + 1
        )
        newton_products = ()
        if refine_inverse:
            inverse_square = inverse * inverse
            statistic_product = statistic * (inverse_square // approximation.scale)
            residual = max(3 * approximation.scale, statistic_product // approximation.scale)
            refinement_product = inverse * residual
            newton_products = (inverse_square, statistic_product, refinement_product)
            inverse = refinement_product // (2 * approximation.scale) + 1
        normalized_product = signed_bound * inverse
        normalized = (normalized_product >> (approximation.scale.bit_length() - 1)) + 1
        weight_product = normalized * max(
            abs(int(approximation.weight.min())), abs(int(approximation.weight.max()))
        )
        return RMSNormBounds(
            square,
            square_scaled,
            mean_product,
            statistic,
            inverse_product,
            inverse,
            normalized_product,
            weight_product,
            newton_products,
        )

    def exact_truncation_schedule(
        self, shape: tuple[int, ...], signed_bound: int, *, prefix: str,
        refine_inverse: bool = False,
    ) -> tuple[tuple[str, tuple[int, ...], int], ...]:
        """Exact-only schedule; validate all signed gaps before opening anything."""
        if not shape or shape[-1] != self.weight.size:
            raise SharedMPCError("RMSNorm tensor does not match approximation")
        if type(signed_bound) is not int or signed_bound <= 0:
            raise SharedMPCError("exact RMSNorm requires a positive signed input bound")
        bounds = self.bounds(signed_bound, refine_inverse=refine_inverse)
        if bounds.statistic > self.maximum_statistic:
            raise SharedMPCError("RMSNorm bound exceeds calibrated approximation interval")

        bits = self.scale.bit_length() - 1
        scalar = (*shape[:-1], 1)
        operations = [
            ("square_truncate", shape, bits, bounds.square),
            ("mean_truncate", scalar, bits + (shape[-1] - 1).bit_length(), bounds.mean_product),
            ("inverse_truncate", scalar, bits, bounds.inverse_product),
        ]
        if refine_inverse:
            for stage, shift, bound in zip(
                ("newton_square", "newton_statistic", "newton_update"),
                (bits, bits, bits + 1),
                bounds.newton_products,
                strict=True,
            ):
                operations.append((f"{stage}_truncate", scalar, shift, bound))
        operations.extend([
            ("normalize_truncate", shape, bits, bounds.normalized_product),
            ("weight_truncate", shape, bits, bounds.weight_product),
        ])
        if any(not 0 <= bound < 1 << 62 or not 0 < shift < 63
               for _, _, shift, bound in operations):
            raise SharedMPCError("exact RMSNorm requires a strict signed gap and supported shift")
        return tuple((f"{prefix}.{name}", dims, shift) for name, dims, shift, _ in operations)


@dataclass(frozen=True, slots=True)
class RMSNormBounds:
    square: int
    square_scaled: int
    mean_product: int
    statistic: int
    inverse_product: int
    inverse: int
    normalized_product: int
    weight_product: int
    newton_products: tuple[int, ...] = ()


class NetworkSharedRMSNorm:
    def __init__(
        self,
        party: SharedComputeParty,
        approximation: RMSNormApproximation,
        *,
        prefix: str,
        refine_inverse: bool = False,
    ) -> None:
        if not prefix:
            raise ValueError("RMSNorm operation prefix cannot be empty")
        self.party = party
        self.approximation = approximation
        self.prefix = prefix
        self.refine_inverse = refine_inverse

    def bounds(self, signed_bound: int) -> RMSNormBounds:
        return self.approximation.bounds(signed_bound, refine_inverse=self.refine_inverse)

    async def _refine(
        self, statistic: SharedTensor, inverse: SharedTensor, bounds: RMSNormBounds
    ) -> SharedTensor:
        """One fixed-point Newton inverse-square-root step, keeping all values shared."""
        runtime = self.party.runtime
        scale = self.approximation.scale
        bits = scale.bit_length() - 1
        square_bound, statistic_bound, update_bound = bounds.newton_products
        square = await self.party.multiply(inverse, inverse, f"{self.prefix}.newton_square")
        square = await self.party.truncate(
            square, f"{self.prefix}.newton_square_truncate", bits=bits, signed_bound=max(1, square_bound),
        )
        product = await self.party.multiply(statistic, square, f"{self.prefix}.newton_statistic")
        product = await self.party.truncate(
            product, f"{self.prefix}.newton_statistic_truncate",
            bits=bits, signed_bound=max(1, statistic_bound),
        )
        residual = runtime.mul_public(product, -1, f"{self.prefix}.newton_negative")
        residual = runtime.add_public(residual, 3 * scale, f"{self.prefix}.newton_residual")
        update = await self.party.multiply(inverse, residual, f"{self.prefix}.newton_update")
        update = runtime.reinterpret_scale(update, 2 * scale * scale, f"{self.prefix}.newton_half")
        return await self.party.truncate(
            update, f"{self.prefix}.newton_update_truncate",
            bits=bits + 1, signed_bound=max(1, update_bound),
        )

    async def run(self, value: SharedTensor, *, signed_bound: int) -> SharedTensor:
        approximation = self.approximation
        if value.scale != approximation.scale or value.shape[-1] != approximation.weight.size:
            raise SharedMPCError("RMSNorm tensor does not match approximation")
        runtime = self.party.runtime
        scale = approximation.scale
        fraction_bits = scale.bit_length() - 1
        bounds = self.bounds(signed_bound)
        if bounds.statistic > self.approximation.maximum_statistic:
            raise SharedMPCError("RMSNorm bound exceeds calibrated approximation interval")
        if self.party.truncation_method != "probabilistic":
            approximation.exact_truncation_schedule(
                value.shape, signed_bound, prefix=self.prefix, refine_inverse=self.refine_inverse,
            )
        elif self.refine_inverse:
            raise SharedMPCError("RMSNorm Newton refinement requires exact truncation")

        square = await self.party.multiply(value, value, f"{self.prefix}.square")
        square = await self.party.truncate(
            square,
            f"{self.prefix}.square_truncate",
            bits=fraction_bits,
            signed_bound=bounds.square,
        )
        total = runtime.sum_last(square, f"{self.prefix}.sum")
        mean_scale = 1 << (fraction_bits + (approximation.weight.size - 1).bit_length())
        mean_coefficient = round(Fraction(mean_scale, approximation.weight.size))
        statistic = runtime.mul_public(total, mean_coefficient, f"{self.prefix}.mean_product")
        statistic = runtime.reinterpret_scale(
            statistic,
            scale * mean_scale,
            f"{self.prefix}.mean_scaled",
        )
        statistic = await self.party.truncate(
            statistic,
            f"{self.prefix}.mean_truncate",
            bits=mean_scale.bit_length() - 1,
            signed_bound=bounds.mean_product,
        )
        statistic = runtime.add_public(
            statistic,
            approximation.epsilon,
            f"{self.prefix}.epsilon",
        )

        inverse = runtime.mul_public(
            statistic, approximation.slope, f"{self.prefix}.inverse_product"
        )
        inverse = runtime.reinterpret_scale(inverse, scale * scale, f"{self.prefix}.inverse_scaled")
        inverse = await self.party.truncate(
            inverse,
            f"{self.prefix}.inverse_truncate",
            bits=fraction_bits,
            signed_bound=max(1, bounds.inverse_product),
        )
        inverse = runtime.add_public(inverse, approximation.intercept, f"{self.prefix}.inverse")
        if self.refine_inverse:
            inverse = await self._refine(statistic, inverse, bounds)
        inverse = runtime.broadcast_last(
            inverse, value.shape[-1], f"{self.prefix}.inverse_broadcast"
        )

        normalized = await self.party.multiply(value, inverse, f"{self.prefix}.normalize")
        normalized = await self.party.truncate(
            normalized,
            f"{self.prefix}.normalize_truncate",
            bits=fraction_bits,
            signed_bound=bounds.normalized_product,
        )
        output = runtime.mul_public_tensor(
            normalized, approximation.weight, f"{self.prefix}.weight"
        )
        output = runtime.reinterpret_scale(output, scale * scale, f"{self.prefix}.weight_scaled")
        return await self.party.truncate(
            output,
            f"{self.prefix}.weight_truncate",
            bits=fraction_bits,
            signed_bound=max(1, bounds.weight_product),
        )
