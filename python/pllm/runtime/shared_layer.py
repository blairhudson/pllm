"""Party-local reference decoder layer with resident causal attention and exact floors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .shared_attention import NetworkSharedKVAttention, SharedKVAttentionPlan
from .shared_mlp import SharedMLPWeights
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor
from .shared_norm import NetworkSharedRMSNorm, RMSNormApproximation
from .shared_party import NetworkSharedMLP, SharedComputeParty, SharedMLPBounds


@dataclass(frozen=True, slots=True)
class SharedLayerPlan:
    before_attention: RMSNormApproximation
    attention: SharedKVAttentionPlan
    output: PublicQuantizedMatrix
    before_mlp: RMSNormApproximation
    mlp: SharedMLPWeights
    input_bound: int
    capacity: int
    batch_gate_up: bool
    staircase_norm: bool = False

    def __post_init__(self):
        a = self.attention
        width = self.before_attention.weight.size
        if (
            a.projection.coefficients.shape[1] != width
            or self.output.coefficients.shape != (width, a.query_heads * a.width)
            or self.before_mlp.weight.size != width or self.mlp.gate_matrix.coefficients.shape[1] != width
            or self.before_attention.scale != a.scale or self.before_mlp.scale != a.scale
            or type(self.capacity) is not int or not 1 <= self.capacity <= a.probability_scale
            or type(self.input_bound) is not int or self.input_bound <= 0
            or type(self.batch_gate_up) is not bool or type(self.staircase_norm) is not bool
        ):
            raise SharedMPCError("shared layer scales, geometry or bounds disagree")
        if self.batch_gate_up and self.mlp.gate_matrix.scale != self.mlp.up_matrix.scale:
            raise SharedMPCError("batched gate and up need matching scales")

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        a = self.attention
        first = self.before_attention.bounds(self.input_bound, refine_inverse=True)
        normalized = first.weight_product // a.scale + 1
        value = a.projection.output_bound(normalized)
        # Scores are checked in [-1/2, 1/2]. The quadratic weight is at most
        # 13/8; Newton's inverse bound is 2P+2. Charge every visible position.
        probability = (13 * (2 * a.probability_scale + 2)) // 8 + 1
        attended = probability * value * self.capacity // a.probability_scale + 1
        residual = self.input_bound + self.output.output_bound(attended)
        second = self.before_mlp.bounds(residual, refine_inverse=True)
        return normalized, attended, residual, second.weight_product // a.scale + 1

    @property
    def output_bound(self) -> int:
        _, _, residual, normalized = self.bounds
        return residual + SharedMLPBounds.for_weights(self.mlp, normalized, self.attention.scale).output

    def schedule(self, prefix: str, start: int, stop: int, *, batch: int = 1):
        """Ordered floor slots and independent multiplication shapes for one step."""
        if (not prefix or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= self.capacity or type(batch) is not int or batch < 1):
            raise SharedMPCError("invalid shared layer step")
        base = f"{prefix}.{stop}"
        rows = (batch, stop - start)
        shape = (*rows, self.before_attention.weight.size)
        floors, products = [], {}

        def norm(name, approximation, bound):
            floors.extend(approximation.exact_truncation_schedule(
                shape, bound, prefix=name, refine_inverse=True, staircase=self.staircase_norm,
            ))
            products[f"{name}.square"] = products[f"{name}.normalize"] = shape
            if not self.staircase_norm:
                for stage in ("square", "statistic", "update"):
                    products[f"{name}.newton_{stage}"] = (*rows, 1)

        def projection(name, matrix, count=1):
            if matrix.scale > 1:
                floors.append((f"{name}.truncate", (*rows, count * matrix.coefficients.shape[0]),
                               matrix.scale.bit_length() - 1))

        norm(f"{base}.pre", self.before_attention, self.input_bound)
        for op in self.attention.operations(prefix, batch=batch, query_tokens=rows[1], key_tokens=stop):
            if op.shift:
                floors.append((op.operation_id, op.shape, op.shift))
            else:
                products[op.operation_id] = op.shape
        projection(f"{base}.out", self.output)
        norm(f"{base}.post", self.before_mlp, self.bounds[2])
        mlp = f"{base}.mlp"
        if self.batch_gate_up:
            projection(f"{mlp}.gate_up_quantize", self.mlp.gate_matrix, 2)
        else:
            projection(f"{mlp}.gate_quantize", self.mlp.gate_matrix)
            projection(f"{mlp}.up_quantize", self.mlp.up_matrix)
        intermediate = (*rows, self.mlp.gate_matrix.coefficients.shape[0])
        bits = self.attention.scale.bit_length() - 1
        products[f"{mlp}.gate_square"] = products[f"{mlp}.gate_product"] = intermediate
        floors.append((f"{mlp}.activation_truncate", intermediate, bits + 2))
        floors.append((f"{mlp}.product_truncate", intermediate, bits))
        projection(f"{mlp}.down_quantize", self.mlp.down_matrix)
        return floors, products


class NetworkSharedLayer:
    """Fixed batch per party. Retire the whole layer on any failed step."""

    def __init__(self, party: SharedComputeParty, plan: SharedLayerPlan, *, prefix: str, batch: int = 1):
        if type(batch) is not int or batch < 1:
            raise SharedMPCError("invalid shared layer batch")
        self.batch = batch
        if party.truncation_method == "probabilistic":
            raise SharedMPCError("shared layer requires exact truncation")
        self.party, self.plan, self.prefix = party, plan, prefix
        self._busy = False
        self.attention = NetworkSharedKVAttention(
            party, plan.attention, prefix=prefix, maximum_tokens=plan.capacity,
        )

    async def run(self, hidden: SharedTensor, *, position: int) -> SharedTensor:
        if self._busy:
            raise SharedMPCError("shared layer step is in flight")
        self._busy = True
        try:
            plan, party = self.plan, self.party
            if (len(hidden.shape) != 3 or hidden.shape[0] != self.batch
                    or hidden.shape[-1] != plan.before_attention.weight.size
                    or hidden.scale != plan.attention.scale
                    or type(position) is not int or position * self.batch != self.attention.projected_rows
                    or not 0 < hidden.shape[1] <= plan.capacity - position):
                raise SharedMPCError("shared layer sequence, position or scale is invalid")
            base = f"{self.prefix}.{position + hidden.shape[1]}"
            normalized, attended, residual, mlp_bound = plan.bounds
            x = await NetworkSharedRMSNorm(
                party, plan.before_attention, prefix=f"{base}.pre", refine_inverse=True,
                staircase=plan.staircase_norm,
            ).run(hidden, signed_bound=plan.input_bound)
            heads = await self.attention.run(x, position=position, hidden_bound=normalized)
            merged = SharedTensor(
                heads.session_id, f"{base}.merged", heads.party,
                np.ascontiguousarray(heads.values.transpose(0, 2, 1, 3).reshape(self.batch, hidden.shape[1], -1)),
                heads.scale,
            )
            projected, _ = await party.quantized_linear(
                merged, plan.output, f"{base}.out", signed_bound=attended,
            )
            skip = party.runtime.add(hidden, projected, f"{base}.skip")
            x = await NetworkSharedRMSNorm(
                party, plan.before_mlp, prefix=f"{base}.post", refine_inverse=True,
                staircase=plan.staircase_norm,
            ).run(skip, signed_bound=residual)
            delta = await NetworkSharedMLP(party, plan.mlp, prefix=f"{base}.mlp").run(
                x, hidden_bound=mlp_bound, batch_gate_up=plan.batch_gate_up,
            )
            return party.runtime.add(skip, delta, f"{base}.result")
        except BaseException:
            self.attention.cancel()
            raise
        finally:
            self._busy = False
