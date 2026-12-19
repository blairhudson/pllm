from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, Literal

import numpy as np

from .shared_carry_floor import CarryFloor
from .shared_gate_fusion import GateFusion, gate_activation_slot
from .shared_indexed import (
    IndexedLookup, IndexedTableRow, IntervalIndexedLookup, IntervalOnlyTableRow, _MAX_INTERVAL_TABLE_WORDS, _digest,
)
from .shared_mpc import (
    BeaverTripleShare,
    MultiplicationState,
    OpeningFrame,
    PartyRuntime,
    PublicQuantizedMatrix,
    SharedMPCError,
    SharedTensor,
    TruncationMaskShare,
    TruncationState,
    ValueOpeningFrame,
    _shape,
)
from .shared_projection_reuse import GateProjectionReuse

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty

NetworkGateFusion = GateFusion | Literal[
    "projection_interval", "projection_vector", "projection_product", "linearized_projection",
    "linearized_projection_carry", "linearized_product_lookup",
]
PROJECTION_FUSIONS = ("projection_interval", "projection_vector", "projection_product")
CARRY_GATE_FUSION = "linearized_projection_carry"
FOLDED_PRODUCT_LOOKUP = "linearized_product_lookup"


@dataclass(frozen=True, slots=True)
class SharedMLPWeights:
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray
    gate_row_multipliers: np.ndarray | None = None
    up_row_multipliers: np.ndarray | None = None
    down_row_multipliers: np.ndarray | None = None
    gate_scale: int = 1
    up_scale: int = 1
    down_scale: int = 1
    gate_matrix: PublicQuantizedMatrix = field(init=False)
    up_matrix: PublicQuantizedMatrix = field(init=False)
    down_matrix: PublicQuantizedMatrix = field(init=False)

    def __post_init__(self) -> None:
        gate = np.asarray(self.gate)
        up = np.asarray(self.up)
        down = np.asarray(self.down)
        if gate.ndim != 2 or up.shape != gate.shape:
            raise SharedMPCError("gate and up weights must be equal-shape matrices")
        if down.ndim != 2 or down.shape[1] != gate.shape[0]:
            raise SharedMPCError("down weight does not match intermediate width")
        if down.shape[0] != gate.shape[1]:
            raise SharedMPCError("down weight output does not match hidden width")
        for value in (gate, up, down):
            if np.any(value < -128) or np.any(value > 127):
                raise SharedMPCError("shared MLP weights must fit int8")
        matrices = []
        for value, multipliers, scale in (
            (gate, self.gate_row_multipliers, self.gate_scale),
            (up, self.up_row_multipliers, self.up_scale),
            (down, self.down_row_multipliers, self.down_scale),
        ):
            if multipliers is None:
                multipliers = np.ones(value.shape[0], dtype=np.int64)
            matrices.append(PublicQuantizedMatrix(value, multipliers, scale))
        object.__setattr__(self, "gate_matrix", matrices[0])
        object.__setattr__(self, "up_matrix", matrices[1])
        object.__setattr__(self, "down_matrix", matrices[2])


@dataclass(frozen=True, slots=True)
class SharedMLPBounds:
    hidden: int
    gate: int
    up: int
    activation_numerator: int
    activation: int
    product: int
    output: int

    @classmethod
    def for_weights(cls, weights: SharedMLPWeights, hidden_bound: int, scale: int) -> SharedMLPBounds:
        gate = weights.gate_matrix.output_bound(hidden_bound)
        up = weights.up_matrix.output_bound(hidden_bound)
        numerator = 2 * scale * gate + gate * gate
        activation = (numerator >> (scale.bit_length() + 1)) + 1
        product = activation * up
        return cls(
            hidden_bound, gate, up, numerator, activation, product,
            weights.down_matrix.output_bound((product >> (scale.bit_length() - 1)) + 1),
        )


def linearized_gate_projection(
    gate: PublicQuantizedMatrix, hidden_bound: int, scale: int,
) -> PublicQuantizedMatrix | None:
    """Fold the quadratic activation into the gate projection when exact."""
    raw_bound = gate.scaled_bound(hidden_bound)
    bound = -(-raw_bound // gate.scale)
    # Even at negative odd g, floor(g/2 + g*g/(4*S)) equals floor(g/2)
    # if the nonnegative correction is strictly below one half.
    if bound * bound >= 2 * scale or gate.scale >= 1 << 62:
        return None
    # floor(floor(raw/D)/2) is floor(raw/(2*D)) for either sign.
    return PublicQuantizedMatrix(gate.coefficients, gate.row_multipliers, 2 * gate.scale)


def batched_linearized_projection(
    linearized: PublicQuantizedMatrix, up: PublicQuantizedMatrix, hidden_bound: int,
) -> PublicQuantizedMatrix:
    """Align the up numerator to the folded gate's doubled denominator."""
    if (linearized.scale != 2 * up.scale or linearized.coefficients.shape != up.coefficients.shape
            or np.any(up.row_multipliers > np.iinfo(np.int64).max // 2)):
        raise SharedMPCError("incompatible folded gate and up projections")
    aligned = PublicQuantizedMatrix(up.coefficients, 2 * up.row_multipliers, linearized.scale)
    matrix = PublicQuantizedMatrix.stack((linearized, aligned))
    matrix.scaled_bound(hidden_bound)
    return matrix


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldedProductLookup(IntervalIndexedLookup):
    """Pack two signed projection codes into one independently masked index per lane."""

    strides: tuple[int, ...]
    origins: tuple[int, ...]

    def __post_init__(self) -> None:
        IntervalIndexedLookup.__post_init__(self)
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.folded-product-lookup.v1", self.fingerprint, self.strides, self.origins,
        ]))

    @classmethod
    def compile(
        cls, gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, shape: tuple[int, ...], *,
        hidden_bound: int, scale: int, prefix: str,
    ) -> FoldedProductLookup:
        def ranges(matrix: PublicQuantizedMatrix) -> tuple[range, ...]:
            matrix.scaled_bound(hidden_bound)
            result = []
            for row, multiplier in zip(matrix.coefficients, matrix.row_multipliers, strict=True):
                bound = sum(abs(int(word)) for word in row) * int(multiplier) * hidden_bound
                # Floor both endpoints: the negative endpoint may have greater magnitude.
                result.append(range((-bound) // matrix.scale, bound // matrix.scale + 1))
            return tuple(result)

        rows, strides, origins = [], [], []
        words = 0
        for activation, rising in zip(ranges(gate), ranges(up), strict=True):
            size = len(activation) * len(rising)
            words += size
            if size > IntervalOnlyTableRow._maximum_values or words > _MAX_INTERVAL_TABLE_WORDS:
                raise SharedMPCError("folded MLP product exceeds the interval lookup domain")
            row_type = IntervalOnlyTableRow if size > IndexedTableRow._maximum_values else IndexedTableRow
            rows.append(row_type(0, tuple(left * right // scale for left in activation for right in rising)))
            # Every signed activation code occupies one disjoint block of up codes.
            strides.append(len(rising))
            origins.append(activation.start * len(rising) + rising.start)
        return cls(
            f"{prefix}.folded_product_lookup", (1, prod(shape[:-1]), len(rows), 1), scale, scale, tuple(rows),
            strides=tuple(strides), origins=tuple(origins), prefix_work_bound=True,
            forced_prefix_work_bound=any(isinstance(row, IntervalOnlyTableRow) for row in rows),
        )

    async def run(self, party: SharedComputeParty, activation: SharedTensor, up: SharedTensor) -> SharedTensor:
        runtime = party.runtime
        base = self.operation_id
        high = runtime.mul_public_tensor(activation, self.strides, f"{base}.high")
        packed = runtime.add(high, up, f"{base}.packed")
        offset = runtime.add_public(packed, tuple(-origin for origin in self.origins), f"{base}.offset")
        index = SharedTensor(offset.session_id, offset.tensor_id, offset.party,
                             offset.values.reshape(self.shape), offset.scale)
        result = await party.lookup_indexed(index, self)
        return SharedTensor(result.session_id, result.tensor_id, result.party,
                            result.values.reshape(up.shape), result.scale)


@dataclass(frozen=True, slots=True)
class _MLPCarryPlan:
    projection: PublicQuantizedMatrix
    projection_floor: CarryFloor
    product_floor: CarryFloor
    scale: int

    def products(self, prefix: str) -> dict[str, tuple[int, ...]]:
        return {
            **self.projection_floor.products(),
            f"{prefix}.gate_product": self.product_floor.shape,
            **self.product_floor.products(),
        }


def _mlp_carry_plan(
    weights: SharedMLPWeights, shape: tuple[int, ...], *,
    hidden_bound: int, scale: int, prefix: str, batch_gate_up: bool,
) -> _MLPCarryPlan:
    gate, up = weights.gate_matrix, weights.up_matrix
    if (
        not prefix or _shape(shape)[-1] != gate.coefficients.shape[1]
        or type(hidden_bound) is not int or hidden_bound <= 0
        or type(scale) is not int or scale < 2 or scale & (scale - 1)
        or batch_gate_up is not True or up.scale <= 1
    ):
        raise SharedMPCError("carry MLP requires eligible batched folded gate and up projections")
    linearized = linearized_gate_projection(gate, hidden_bound, scale)
    if linearized is None or gate.output_bound(hidden_bound) > scale:
        raise SharedMPCError("carry MLP requires eligible batched folded gate and up projections")
    matrix = batched_linearized_projection(linearized, up, hidden_bound)
    lanes = int(gate.coefficients.shape[0])
    projection_floor = CarryFloor(
        f"{prefix}.gate_up_linearized", (*shape[:-1], 2 * lanes),
        matrix.scale.bit_length() - 1, matrix.scaled_bound(hidden_bound),
    )
    product_floor = CarryFloor(
        f"{prefix}.product", (*shape[:-1], lanes), scale.bit_length() - 1,
        linearized.output_bound(hidden_bound) * up.output_bound(hidden_bound),
    )
    weights.down_matrix.scaled_bound(-(-product_floor.signed_bound // scale))
    return _MLPCarryPlan(matrix, projection_floor, product_floor, scale)


def _network_gate_plan(
    weights: SharedMLPWeights, shape: tuple[int, ...], *,
    hidden_bound: int, scale: int, prefix: str, method: NetworkGateFusion | None,
) -> tuple[IndexedLookup | None, GateProjectionReuse | None, PublicQuantizedMatrix | None]:
    gate, up = weights.gate_matrix, weights.up_matrix
    if method in ("linearized_projection", FOLDED_PRODUCT_LOOKUP):
        linearized = linearized_gate_projection(gate, hidden_bound, scale)
        if linearized is None:
            raise SharedMPCError("gate projection exceeds the exact linearized activation range")
        lookup = FoldedProductLookup.compile(
            linearized, up, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix,
        ) if method == FOLDED_PRODUCT_LOOKUP else None
        return lookup, None, linearized
    if method == "projection_product":
        reuse = GateProjectionReuse.compile_product(gate, up, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix)
        if reuse is None:
            # Preserve the original lane mapping. If projection reuse itself is
            # ineligible, both public planning and execution use the exact MLP.
            reuse = GateProjectionReuse.vector_fallback(
                gate, up, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix,
            )
        return (reuse.slot, reuse, None) if reuse is not None else (None, None, None)
    if method in PROJECTION_FUSIONS:
        reuse = GateProjectionReuse.compile(
            gate, up, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix,
            vector=method == "projection_vector",
        )
        return reuse.slot, reuse, None
    if method is None:
        return None, None, None
    lookup = gate_activation_slot(gate, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix, method=method)
    return lookup, None, None


def network_mlp_schedule(
    weights: SharedMLPWeights,
    hidden_shape: tuple[int, ...],
    *,
    hidden_bound: int,
    scale: int,
    prefix: str,
    batch_gate_up: bool = False,
    gate_fusion: NetworkGateFusion | None = None,
    projection_floors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]], IndexedLookup | None]:
    """Plan one network MLP call, including its optional delivered lookup."""
    shape = _shape(hidden_shape)
    if (
        not prefix or shape[-1] != weights.gate_matrix.coefficients.shape[1]
        or type(hidden_bound) is not int or hidden_bound <= 0
        or type(scale) is not int or scale < 2 or scale & (scale - 1)
        or type(batch_gate_up) is not bool
        or (batch_gate_up and weights.gate_matrix.scale != weights.up_matrix.scale)
    ):
        raise SharedMPCError("network shared MLP schedule geometry or scales are invalid")
    floors = []
    def projection(
        name: str, matrix: PublicQuantizedMatrix, *, bound: int = hidden_bound,
    ) -> None:
        if matrix.scale > 1:
            slot = (f"{prefix}.{name}.truncate", (*shape[:-1], matrix.coefficients.shape[0]),
                    matrix.scale.bit_length() - 1)
            floors.append(slot)
            if projection_floors is not None:
                projection_floors.append((*slot, matrix.scaled_bound(bound)))

    if gate_fusion == CARRY_GATE_FUSION:
        carry = _mlp_carry_plan(
            weights, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix, batch_gate_up=batch_gate_up,
        )
        projection("down_quantize", weights.down_matrix, bound=-(-carry.product_floor.signed_bound // scale))
        return floors, carry.products(prefix), None

    lookup, reuse, linearized = _network_gate_plan(
        weights, shape, hidden_bound=hidden_bound, scale=scale, prefix=prefix, method=gate_fusion,
    )

    # A unit-scale up projection is already local and needs no floor lanes.
    if linearized is not None and batch_gate_up and weights.up_matrix.scale > 1:
        projection("gate_up_linearized", batched_linearized_projection(linearized, weights.up_matrix, hidden_bound))
    elif linearized is not None:
        projection("gate_linearized", linearized)
        projection("up_quantize", weights.up_matrix)
    elif reuse is not None:
        if reuse.raw_matrix is None:
            projection("up_quantize", weights.up_matrix)
    elif batch_gate_up:
        projection("gate_up_quantize", PublicQuantizedMatrix.stack((weights.gate_matrix, weights.up_matrix)))
    else:
        projection("gate_quantize", weights.gate_matrix)
        projection("up_quantize", weights.up_matrix)
    intermediate = (*shape[:-1], weights.gate_matrix.coefficients.shape[0])
    products = {}
    bits = scale.bit_length() - 1
    if lookup is None and linearized is None:
        products[f"{prefix}.gate_square"] = intermediate
        floors.append((f"{prefix}.activation_truncate", intermediate, bits + 2))
    if not isinstance(lookup, FoldedProductLookup) and (reuse is None or not reuse.fused_product):
        products[f"{prefix}.gate_product"] = intermediate
        floors.append((f"{prefix}.product_truncate", intermediate, bits))
    if projection_floors is None:
        projection("down_quantize", weights.down_matrix)
    else:
        bounds = SharedMLPBounds.for_weights(weights, hidden_bound, scale)
        projection("down_quantize", weights.down_matrix, bound=bounds.product // scale + 1)
    return floors, products, lookup


@dataclass(frozen=True, slots=True)
class SharedMLPProjection:
    gate: SharedTensor
    up: SharedTensor
    gate_bound: int
    up_bound: int


@dataclass(frozen=True, slots=True)
class GateSquareState:
    projection: SharedMLPProjection
    multiplication: MultiplicationState
    opening: OpeningFrame


@dataclass(frozen=True, slots=True)
class GateProductState:
    multiplication: MultiplicationState
    opening: OpeningFrame
    output_bound: int


@dataclass(frozen=True, slots=True)
class ActivationTruncationState:
    projection: SharedMLPProjection
    truncation: TruncationState
    opening: ValueOpeningFrame
    output_bound: int


@dataclass(frozen=True, slots=True)
class StaticGateProductState:
    multiplication: MultiplicationState
    opening: OpeningFrame
    output_bound: int


@dataclass(frozen=True, slots=True)
class ProductTruncationState:
    truncation: TruncationState
    opening: ValueOpeningFrame
    output_bound: int


class SharedMLPParty:
    """Party-local quadratic-SiLU MLP vertical slice.

    Quadratic activation is ``x / 2 + x^2 / 4``. Scale growth is retained
    exactly instead of using an insecure local truncation.
    """

    def __init__(self, runtime: PartyRuntime, weights: SharedMLPWeights) -> None:
        if any(
            matrix.scale != 1 or np.any(matrix.row_multipliers != 1)
            for matrix in (weights.gate_matrix, weights.up_matrix, weights.down_matrix)
        ):
            raise SharedMPCError("legacy local MLP does not support quantized weight scales")
        self.runtime = runtime
        self.weights = weights

    def project(self, hidden: SharedTensor, *, signed_bound: int) -> SharedMLPProjection:
        gate_norm = int(np.max(np.sum(np.abs(self.weights.gate.astype(np.int64)), axis=1)))
        up_norm = int(np.max(np.sum(np.abs(self.weights.up.astype(np.int64)), axis=1)))
        return SharedMLPProjection(
            gate=self.runtime.linear_public(
                hidden, self.weights.gate, "mlp.gate", signed_bound=signed_bound
            ),
            up=self.runtime.linear_public(
                hidden, self.weights.up, "mlp.up", signed_bound=signed_bound
            ),
            gate_bound=signed_bound * gate_norm,
            up_bound=signed_bound * up_norm,
        )

    def begin_gate_square(
        self,
        projection: SharedMLPProjection,
        triple: BeaverTripleShare,
    ) -> GateSquareState:
        state, opening = self.runtime.begin_multiply(
            projection.gate,
            projection.gate,
            triple,
            "mlp.gate_square",
        )
        return GateSquareState(projection, state, opening)

    def finish_gate_square(
        self,
        state: GateSquareState,
        peer: OpeningFrame,
        product_triple: BeaverTripleShare,
    ) -> GateProductState:
        gate_square = self.runtime.finish_multiply(
            state.multiplication,
            state.opening,
            peer,
            "mlp.gate_squared",
        )
        input_scale = state.projection.gate.scale
        linear = self.runtime.mul_public(
            state.projection.gate,
            2 * input_scale,
            "mlp.gate_linear_numerator",
        )
        linear = self.runtime.reinterpret_scale(
            linear,
            input_scale * input_scale,
            "mlp.gate_linear_aligned",
        )
        numerator = self.runtime.add(linear, gate_square, "mlp.activation_numerator")
        activated = self.runtime.reinterpret_scale(
            numerator,
            4 * input_scale * input_scale,
            "mlp.activated_gate",
        )
        multiplication, opening = self.runtime.begin_multiply(
            activated,
            state.projection.up,
            product_triple,
            "mlp.gate_product",
        )
        numerator_bound = (
            2 * input_scale * state.projection.gate_bound
            + state.projection.gate_bound * state.projection.gate_bound
        )
        return GateProductState(
            multiplication,
            opening,
            numerator_bound * state.projection.up_bound,
        )

    def finish(
        self,
        state: GateProductState,
        peer: OpeningFrame,
    ) -> SharedTensor:
        product = self.runtime.finish_multiply(
            state.multiplication,
            state.opening,
            peer,
            "mlp.product",
        )
        return self.runtime.linear_public(
            product,
            self.weights.down,
            "mlp.output",
            signed_bound=state.output_bound,
        )


class StaticSharedMLPParty:
    """Party-local quadratic-SiLU MLP with bounded probabilistic truncation."""

    def __init__(self, runtime: PartyRuntime, weights: SharedMLPWeights) -> None:
        if any(
            matrix.scale != 1 or np.any(matrix.row_multipliers != 1)
            for matrix in (weights.gate_matrix, weights.up_matrix, weights.down_matrix)
        ):
            raise SharedMPCError("static local MLP does not support quantized weight scales")
        self.runtime = runtime
        self.weights = weights

    def project(
        self,
        hidden: SharedTensor,
        *,
        signed_bound: int,
    ) -> tuple[SharedMLPProjection, int, int]:
        if signed_bound <= 0:
            raise SharedMPCError("shared MLP input bound must be positive")
        gate_norm = int(np.max(np.sum(np.abs(self.weights.gate.astype(np.int64)), axis=1)))
        up_norm = int(np.max(np.sum(np.abs(self.weights.up.astype(np.int64)), axis=1)))
        projection = SharedMLPProjection(
            gate=self.runtime.linear_public(
                hidden,
                self.weights.gate,
                "mlp.static.gate",
                signed_bound=signed_bound,
            ),
            up=self.runtime.linear_public(
                hidden,
                self.weights.up,
                "mlp.static.up",
                signed_bound=signed_bound,
            ),
            gate_bound=signed_bound * gate_norm,
            up_bound=signed_bound * up_norm,
        )
        return projection, projection.gate_bound, projection.up_bound

    def begin_gate_square(
        self,
        projection: SharedMLPProjection,
        triple: BeaverTripleShare,
    ) -> GateSquareState:
        state, opening = self.runtime.begin_multiply(
            projection.gate,
            projection.gate,
            triple,
            "mlp.static.gate_square",
        )
        return GateSquareState(projection, state, opening)

    def begin_activation_truncation(
        self,
        state: GateSquareState,
        peer: OpeningFrame,
        mask: TruncationMaskShare,
        *,
        gate_bound: int,
    ) -> ActivationTruncationState:
        gate_square = self.runtime.finish_multiply(
            state.multiplication,
            state.opening,
            peer,
            "mlp.static.gate_squared",
        )
        scale = state.projection.gate.scale
        if scale < 2 or scale & (scale - 1):
            raise SharedMPCError("static shared MLP scale must be a power of two of at least two")
        if gate_bound > scale:
            raise SharedMPCError("quadratic SiLU is calibrated only for gate values in [-1, 1]")
        linear = self.runtime.mul_public(
            state.projection.gate,
            2 * scale,
            "mlp.static.gate_linear_numerator",
        )
        linear = self.runtime.reinterpret_scale(
            linear,
            scale * scale,
            "mlp.static.gate_linear_aligned",
        )
        numerator = self.runtime.add(linear, gate_square, "mlp.static.activation_numerator")
        numerator = self.runtime.reinterpret_scale(
            numerator,
            4 * scale * scale,
            "mlp.static.activation_scaled",
        )
        numerator_bound = 2 * scale * gate_bound + gate_bound * gate_bound
        truncate_bits = scale.bit_length() + 1
        truncation, opening = self.runtime.begin_truncate(
            numerator,
            mask,
            "mlp.static.activation_truncate",
            signed_bound=numerator_bound,
        )
        output_bound = (numerator_bound >> truncate_bits) + 1
        return ActivationTruncationState(
            state.projection,
            truncation,
            opening,
            output_bound,
        )

    def begin_gate_product(
        self,
        state: ActivationTruncationState,
        peer: ValueOpeningFrame,
        triple: BeaverTripleShare,
        *,
        up_bound: int,
    ) -> StaticGateProductState:
        activated = self.runtime.finish_truncate(
            state.truncation,
            state.opening,
            peer,
            "mlp.static.activated_gate",
        )
        multiplication, opening = self.runtime.begin_multiply(
            activated,
            state.projection.up,
            triple,
            "mlp.static.gate_product",
        )
        return StaticGateProductState(
            multiplication,
            opening,
            state.output_bound * up_bound,
        )

    def begin_product_truncation(
        self,
        state: StaticGateProductState,
        peer: OpeningFrame,
        mask: TruncationMaskShare,
    ) -> ProductTruncationState:
        product = self.runtime.finish_multiply(
            state.multiplication,
            state.opening,
            peer,
            "mlp.static.product_scaled",
        )
        scale = int(np.sqrt(product.scale))
        if scale * scale != product.scale or scale & (scale - 1):
            raise SharedMPCError("static shared MLP product scale is invalid")
        truncation, opening = self.runtime.begin_truncate(
            product,
            mask,
            "mlp.static.product_truncate",
            signed_bound=state.output_bound,
        )
        return ProductTruncationState(
            truncation,
            opening,
            (state.output_bound >> (scale.bit_length() - 1)) + 1,
        )

    def finish(
        self,
        state: ProductTruncationState,
        peer: ValueOpeningFrame,
    ) -> SharedTensor:
        product = self.runtime.finish_truncate(
            state.truncation,
            state.opening,
            peer,
            "mlp.static.product",
        )
        return self.runtime.linear_public(
            product,
            self.weights.down,
            "mlp.static.output",
            signed_bound=state.output_bound,
        )


def clear_mlp_reference(
    hidden: np.ndarray,
    weights: SharedMLPWeights,
    *,
    scale: int,
) -> tuple[np.ndarray, int]:
    values = np.asarray(hidden, dtype=np.uint64)
    gate_weight = np.asarray(weights.gate, dtype=np.int64).view(np.uint64)
    up_weight = np.asarray(weights.up, dtype=np.int64).view(np.uint64)
    down_weight = np.asarray(weights.down, dtype=np.int64).view(np.uint64)
    gate = np.matmul(values, gate_weight.T, dtype=np.uint64)
    up = np.matmul(values, up_weight.T, dtype=np.uint64)
    activated_numerator = np.uint64(2 * scale) * gate + gate * gate
    product = activated_numerator * up
    output = np.matmul(product, down_weight.T, dtype=np.uint64)
    return output, 4 * scale * scale * scale
