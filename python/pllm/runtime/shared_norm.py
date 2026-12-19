from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import prod

import numpy as np

from .shared_fusion import common_dyadic_factor
from .shared_indexed import IndexedLookup
from .shared_mpc import SharedMPCError, SharedTensor, _bounded_elements, _shape
from .shared_norm_fusion import (
    RMSNormLookupMethod,
    _evaluate_norm_lookup,
    _NormLookups,
    check_norm_lookup_method,
)
from .shared_norm_projection import ExactNormTail
from .shared_party import SharedComputeParty


# Bound the enumerated input and each temporary comparison tensor. The domain
# cap also keeps the staircase comparison in the SDK's short FSS shift range.
_STAIRCASE_MAX_INDEX = (1 << 10) - 1
_STAIRCASE_MAX_ELEMENTS = 16_384


@dataclass(frozen=True, slots=True)
class _StaircaseMean:
    coefficient: int
    bits: int
    product_bound: int

    @property
    def index_bound(self) -> int:
        return self.product_bound >> self.bits


@dataclass(frozen=True, slots=True)
class _InverseStaircase:
    maximum_sum: int
    thresholds: tuple[int, ...]
    differences: tuple[int, ...]
    last: int
    maximum_absolute_inverse: int
    mean: _StaircaseMean | None = None

    @property
    def index_bound(self) -> int:
        return self.maximum_sum if self.mean is None else self.mean.index_bound

    @property
    def bits(self) -> int:
        return self.index_bound.bit_length()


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
    cancel_weight_factor: bool = False

    def __post_init__(self) -> None:
        if type(self.cancel_weight_factor) is not bool:
            raise SharedMPCError("RMSNorm weight cancellation flag must be Boolean")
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

    @property
    def weight_factor(self) -> int:
        if not self.cancel_weight_factor:
            return 1
        return common_dyadic_factor(tuple(map(int, self.weight)), self.scale)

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
        staircase: bool = False,
        compact_staircase: bool = False,
        fuse_tail: bool = False,
        lookup_method: RMSNormLookupMethod | None = None,
        lookups: list[IndexedLookup] | None = None,
        weight_floor_bounds: dict[str, int] | None = None,
    ) -> tuple[tuple[str, tuple[int, ...], int], ...]:
        """Return exact floors and append any separately admitted typed lookup slots.

        Schedule the square product only when the square floor is present.
        Raw indexed methods fold the mean into their table. The mean-indexed
        method schedules the exact reduced mean separately.
        """
        schedule, bounds, _, _, indexed = self._exact_plan(
            shape, signed_bound, prefix=prefix, refine_inverse=refine_inverse, staircase=staircase,
            compact_staircase=compact_staircase, fuse_tail=fuse_tail,
            lookup_method=lookup_method,
        )
        if indexed is not None and indexed.slots:
            if lookups is None:
                raise SharedMPCError("RMSNorm requires a typed lookup schedule")
            lookups.extend(indexed.slots)
        weight_op = f"{prefix}.weight_truncate"
        if weight_floor_bounds is not None and schedule and schedule[-1][0] == weight_op:
            weight_floor_bounds[weight_op] = max(1, bounds.weight_product // self.weight_factor)
        return schedule

    def _exact_plan(
        self, shape: tuple[int, ...], signed_bound: int, *, prefix: str,
        refine_inverse: bool, staircase: bool, compact_staircase: bool = False, fuse_tail: bool = False,
        lookup_method: RMSNormLookupMethod | None = None,
    ) -> tuple[tuple[tuple[str, tuple[int, ...], int], ...], RMSNormBounds, _InverseStaircase | None,
               ExactNormTail | None, _NormLookups | None]:
        if type(staircase) is not bool or (staircase and not refine_inverse):
            raise SharedMPCError("RMSNorm staircase requires exact Newton refinement")
        if type(compact_staircase) is not bool or (compact_staircase and not staircase):
            raise SharedMPCError("compact RMSNorm staircase requires staircase normalization")
        if type(fuse_tail) is not bool:
            raise SharedMPCError("RMSNorm tail fusion flag must be Boolean")
        check_norm_lookup_method(lookup_method, staircase=staircase)
        if staircase:
            shape = _shape(shape)
            _bounded_elements(shape, _STAIRCASE_MAX_ELEMENTS)
            if any(type(word) is not int for word in (self.scale, self.epsilon, self.intercept, self.slope)):
                raise SharedMPCError("RMSNorm staircase requires integer fixed-point coefficients")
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

        table = indexed = None
        if staircase:
            # Certify the raw nonnegative sum before deriving the lookup range.
            # Keep the original calibration and signed-gap checks above.
            maximum_sum = shape[-1] * (bounds.square >> bits)
            mean_lookup = lookup_method == "inverse_mean_interval" or (
                lookup_method == "inverse_auto_interval" and maximum_sum > _STAIRCASE_MAX_INDEX
            )
            compact = mean_lookup or (compact_staircase and lookup_method is None)
            table = self._inverse_staircase(maximum_sum, compact=compact)
            staircase_operations = []
            square_operations = operations[:1]
            if table.thresholds and table.mean is not None and table.mean.bits:
                mean = table.mean
                staircase_operations.append((
                    "staircase_mean_truncate", scalar, mean.bits, mean.product_bound,
                ))
            if lookup_method is not None:
                indexed = _NormLookups.compile(
                    shape, self.scale, signed_bound, prefix=prefix, method=lookup_method,
                    index_bound=table.index_bound, thresholds=table.thresholds, differences=table.differences,
                    last=table.last, weight=tuple(map(int, self.weight)),
                )
                if indexed.square is not None:
                    square_operations = []
            elif table.thresholds:
                comparison_shape = (*shape[:-1], len(table.thresholds))
                _bounded_elements(comparison_shape, _STAIRCASE_MAX_ELEMENTS)
                staircase_operations.append((
                    "staircase_truncate", comparison_shape, table.bits, table.index_bound,
                ))
            operations = [*square_operations, *staircase_operations, *operations[-2:]]
        factor = self.weight_factor
        tail = None
        if indexed is not None and indexed.tail is not None:
            operations = operations[:-2]
        elif fuse_tail:
            tail = ExactNormTail(shape, self.scale, bounds.normalized_product, tuple(map(int, self.weight)),
                                 prefix, weight_factor=factor)
            operations = operations[:-2]
        elif factor > 1:
            operations.pop()  # weight_truncate, after checking the original signed gap
            if factor < self.scale:
                operations.append(("weight_truncate", shape, bits - (factor.bit_length() - 1),
                                   bounds.weight_product // factor))
        schedule = tuple((f"{prefix}.{name}", dims, shift) for name, dims, shift, _ in operations)
        return schedule + (tail.schedule() if tail else ()), bounds, table, tail, indexed

    def staircase_output_bound(self, signed_bound: int, *, compact_staircase: bool = False) -> int:
        """Bound both signed floors using the full certified staircase domain."""
        _, _, table, _, _ = self._exact_plan(
            (int(self.weight.size),), signed_bound, prefix="bound", refine_inverse=True, staircase=True,
            compact_staircase=compact_staircase,
        )
        assert table is not None
        # Negative floors can increase magnitude. Round up after each product.
        normalized = -(-signed_bound * table.maximum_absolute_inverse // self.scale)
        weight = max(abs(int(self.weight.min())), abs(int(self.weight.max())))
        return max(1, -(-normalized * weight // self.scale))

    def _inverse_staircase(self, maximum_sum: int, *, compact: bool = False) -> _InverseStaircase:
        if not compact and not 0 <= maximum_sum <= _STAIRCASE_MAX_INDEX:
            raise SharedMPCError("RMSNorm staircase sum exceeds its supported domain")
        scale = self.scale
        width = int(self.weight.size)
        mean_scale = scale << (width - 1).bit_length()
        mean_coefficient = round(Fraction(mean_scale, width))
        mean = None
        index_bound = maximum_sum
        if compact:
            # Cancel only common powers of two from the already-rounded ratio.
            # The reduced floor is exactly the original floor at every sum.
            ratio = Fraction(mean_coefficient, mean_scale)
            mean = _StaircaseMean(
                ratio.numerator, ratio.denominator.bit_length() - 1, maximum_sum * ratio.numerator,
            )
            if not 0 <= maximum_sum <= mean.product_bound < 1 << 62 or mean.bits >= 63:
                raise SharedMPCError("compact RMSNorm mean requires a strict signed gap and supported shift")
            index_bound = mean.index_bound
            if index_bound > _STAIRCASE_MAX_INDEX:
                raise SharedMPCError("compact RMSNorm staircase mean exceeds its supported domain")
        thresholds, differences = [], []
        last = 0
        maximum_absolute_inverse = 0
        for index in range(index_bound + 1):
            offset = index if compact else index * mean_coefficient // mean_scale
            statistic = self.epsilon + offset
            inverse = self.intercept + statistic * self.slope // scale
            inverse_square = inverse * inverse // scale
            residual = 3 * scale - statistic * inverse_square // scale
            refined = inverse * residual // (2 * scale)
            maximum_absolute_inverse = max(maximum_absolute_inverse, abs(refined))
            if index and last != refined:
                thresholds.append(index)
                differences.append(refined - last)
            last = refined
        return _InverseStaircase(maximum_sum, tuple(thresholds), tuple(differences), last,
                                 maximum_absolute_inverse, mean)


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
        staircase: bool = False,
        compact_staircase: bool = False,
        fuse_tail: bool = False,
        lookup_method: RMSNormLookupMethod | None = None,
    ) -> None:
        if not prefix:
            raise ValueError("RMSNorm operation prefix cannot be empty")
        if type(staircase) is not bool or (
            staircase and (not refine_inverse or party.truncation_method == "probabilistic")
        ):
            raise SharedMPCError("RMSNorm staircase requires exact Newton refinement")
        if type(compact_staircase) is not bool or (compact_staircase and not staircase):
            raise SharedMPCError("compact RMSNorm staircase requires staircase normalization")
        if type(fuse_tail) is not bool or (fuse_tail and party.truncation_method == "probabilistic"):
            raise SharedMPCError("RMSNorm tail fusion requires exact truncation")
        check_norm_lookup_method(lookup_method, staircase=staircase)
        self.party = party
        self.approximation = approximation
        self.prefix = prefix
        self.refine_inverse = refine_inverse
        self.staircase = staircase
        self.compact_staircase = compact_staircase
        self.fuse_tail = fuse_tail
        self.lookup_method = lookup_method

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

    async def _staircase_index(self, total: SharedTensor, table: _InverseStaircase) -> SharedTensor:
        runtime = self.party.runtime
        index = total
        if table.mean is not None:
            mean = table.mean
            if mean.coefficient != 1:
                index = runtime.mul_public(index, mean.coefficient, f"{self.prefix}.staircase_mean_product")
            if mean.bits:
                index = runtime.reinterpret_scale(
                    index, total.scale << mean.bits, f"{self.prefix}.staircase_mean_scaled",
                )
                index = await self.party.truncate(
                    index, f"{self.prefix}.staircase_mean_truncate", bits=mean.bits,
                    signed_bound=mean.product_bound,
                )
        return index

    async def _evaluate_staircase(self, total: SharedTensor, table: _InverseStaircase) -> SharedTensor:
        runtime = self.party.runtime
        if not table.thresholds:
            zero = runtime.mul_public(total, 0, f"{self.prefix}.staircase_zero")
            return runtime.add_public(zero, table.last, f"{self.prefix}.inverse")
        index = await self._staircase_index(total, table)
        batch = runtime.broadcast_last(index, len(table.thresholds), f"{self.prefix}.staircase_sum")
        gaps = runtime.add_public(batch, [-t for t in table.thresholds], f"{self.prefix}.staircase_gaps")
        gaps = runtime.reinterpret_scale(gaps, 1 << table.bits, f"{self.prefix}.staircase_scaled")
        # Since 2**bits > index_bound, each signed floor is -1 below
        # its threshold and 0 otherwise. The weighted differences telescope.
        floors = await self.party.truncate(
            gaps, f"{self.prefix}.staircase_truncate", bits=table.bits, signed_bound=table.index_bound,
        )
        weighted = runtime.mul_public_tensor(floors, table.differences, f"{self.prefix}.staircase_delta")
        lower = runtime.sum_last(weighted, f"{self.prefix}.staircase_reduce")
        inverse = runtime.add_public(lower, table.last, f"{self.prefix}.staircase_value")
        return runtime.reinterpret_scale(inverse, total.scale, f"{self.prefix}.inverse")

    async def _inverse(self, total: SharedTensor, bounds: RMSNormBounds) -> SharedTensor:
        runtime = self.party.runtime
        approximation = self.approximation
        scale = approximation.scale
        fraction_bits = scale.bit_length() - 1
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
        return inverse

    async def run(self, value: SharedTensor, *, signed_bound: int) -> SharedTensor:
        approximation = self.approximation
        if value.scale != approximation.scale or value.shape[-1] != approximation.weight.size:
            raise SharedMPCError("RMSNorm tensor does not match approximation")
        runtime = self.party.runtime
        scale = approximation.scale
        fraction_bits = scale.bit_length() - 1
        table = None
        tail = None
        indexed = None
        if self.party.truncation_method != "probabilistic":
            schedule, bounds, table, tail, indexed = approximation._exact_plan(
                value.shape, signed_bound, prefix=self.prefix,
                refine_inverse=self.refine_inverse, staircase=self.staircase,
                compact_staircase=self.compact_staircase, fuse_tail=self.fuse_tail,
                lookup_method=self.lookup_method,
            )
            if self.staircase or self.fuse_tail:
                mode = "staircase" if self.staircase else "tail fusion"
                if self.party.truncation_method == "fss" and any(bits > 10 for _, _, bits in schedule):
                    raise SharedMPCError(f"RMSNorm {mode} schedule exceeds pure FSS shift width")
                if any(prod(dims) > self.party.max_opening_elements for _, dims, _ in schedule):
                    raise SharedMPCError(f"RMSNorm {mode} schedule exceeds peer opening limit")
            if indexed is not None:
                runtime._check(value)
                for slot in indexed.slots:
                    self.party.check_indexed_lookup(slot)
        else:
            if approximation.cancel_weight_factor:
                raise SharedMPCError("RMSNorm weight cancellation requires exact truncation")
            bounds = self.bounds(signed_bound)
            if bounds.statistic > approximation.maximum_statistic:
                raise SharedMPCError("RMSNorm bound exceeds calibrated approximation interval")
            if self.refine_inverse:
                raise SharedMPCError("RMSNorm Newton refinement requires exact truncation")

        rank = None
        if indexed is not None and indexed.square is not None:
            square, rank = await indexed.evaluate_square(self.party, value)
        else:
            square = await self.party.multiply(value, value, f"{self.prefix}.square")
            square = await self.party.truncate(
                square, f"{self.prefix}.square_truncate", bits=fraction_bits, signed_bound=bounds.square,
            )
        total = runtime.sum_last(square, f"{self.prefix}.sum")
        if indexed is not None and indexed.tail is not None and indexed.tail.staircase_stride:
            assert table is not None
            index = await self._staircase_index(total, table)
            return await indexed.tail.run(self.party, value, index, rank)
        if indexed is not None and indexed.inverse is not None:
            assert table is not None
            index = await self._staircase_index(total, table)
            inverse = await _evaluate_norm_lookup(self.party, index, indexed.inverse)
        elif table is None:
            inverse = await self._inverse(total, bounds)
        else:
            inverse = await self._evaluate_staircase(total, table)
        if indexed is not None and indexed.tail is not None:
            return await indexed.tail.run(self.party, value, inverse, rank)
        inverse = runtime.broadcast_last(
            inverse, value.shape[-1], f"{self.prefix}.inverse_broadcast"
        )

        normalized = await self.party.multiply(value, inverse, f"{self.prefix}.normalize")
        if tail:
            return await tail.run(self.party, normalized)
        normalized = await self.party.truncate(
            normalized,
            f"{self.prefix}.normalize_truncate",
            bits=fraction_bits,
            signed_bound=bounds.normalized_product,
        )
        factor = approximation.weight_factor
        weight = approximation.weight if factor == 1 else approximation.weight // factor
        output = runtime.mul_public_tensor(normalized, weight, f"{self.prefix}.weight")
        denominator = scale // factor
        if denominator == 1:
            return output
        output = runtime.reinterpret_scale(output, scale * denominator, f"{self.prefix}.weight_scaled")
        return await self.party.truncate(
            output,
            f"{self.prefix}.weight_truncate",
            bits=denominator.bit_length() - 1,
            signed_bound=max(1, bounds.weight_product // factor),
        )
