"""Party-local reference decoder layer with resident causal attention and exact floors."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Literal

import numpy as np

from .shared_adaptive import ADAPTIVE_FLOOR_LIMIT
from .shared_attention import NetworkSharedKVAttention, SharedKVAttentionPlan
from .shared_boolean_comparison import BooleanCarryTruncation, MAX_BOOLEAN_FLOOR_BITS, MAX_BOOLEAN_FLOOR_SHIFT
from .shared_indexed import IntervalIndexedLookup
from .shared_mlp import (
    CARRY_GATE_FUSION, FOLDED_PRODUCT_LOOKUP, PROJECTION_FUSIONS, NetworkGateFusion, SharedMLPBounds, SharedMLPWeights,
    network_mlp_schedule,
)
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor
from .shared_norm import NetworkSharedRMSNorm, RMSNormApproximation
from .shared_norm_fusion import (
    RMSNormLookupMethod, check_norm_lookup_method, uses_joint_tail_lookup, uses_square_lookup,
)
from .shared_party import NetworkSharedMLP, SharedComputeParty
from .shared_periodic import _PeriodicLayer
from .shared_prefix import NetworkSharedPrefixAttention, PREFIX_ROWS
from .shared_qkv_projection import CandidateQKV


_LayerNormLookupMethod = RMSNormLookupMethod | Literal[
    "square_inverse_pre_tail_interval", "square_inverse_post_tail_interval",
]
NormWeightSite = Literal["pre", "post"]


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
    tight_attention_bound: bool = False
    bounded_probability_mass: bool = False
    reuse_attention: bool = False
    compact_norm_staircase: bool = False
    fuse_norm_tail: bool = False
    norm_lookup: _LayerNormLookupMethod | None = None
    gate_fusion: NetworkGateFusion | None = None
    boolean_short_floors: bool = field(default=False, kw_only=True)
    boolean_norm_weight_floors: tuple[NormWeightSite, ...] = field(default=(), kw_only=True)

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
        if type(self.tight_attention_bound) is not bool or (self.tight_attention_bound and not self.staircase_norm):
            raise SharedMPCError("tight attention bound requires staircase normalization")
        if type(self.bounded_probability_mass) is not bool or (
            self.bounded_probability_mass
            and (a.scale < 8 or self.capacity > a.probability_scale // 8 or a.probability_scale > 1 << 52)
        ):
            raise SharedMPCError("bounded probability mass exceeds its fixed-point domain")
        if type(self.reuse_attention) is not bool:
            raise SharedMPCError("reuse_attention must be a boolean")
        if type(self.compact_norm_staircase) is not bool or (self.compact_norm_staircase and not self.staircase_norm):
            raise SharedMPCError("compact RMSNorm staircase requires staircase normalization")
        if type(self.fuse_norm_tail) is not bool:
            raise SharedMPCError("RMSNorm tail fusion flag must be Boolean")
        if type(self.boolean_short_floors) is not bool:
            raise SharedMPCError("short floor circuit flag must be Boolean")
        if self.boolean_norm_weight_floors not in ((), ("pre",), ("post",), ("pre", "post")):
            raise SharedMPCError("short norm floor sites must be an ordered subset of pre and post")
        check_norm_lookup_method(self._norm_lookup("pre"), staircase=self.staircase_norm)
        check_norm_lookup_method(self._norm_lookup("post"), staircase=self.staircase_norm)
        if self.gate_fusion is not None and (type(self.gate_fusion) is not str
                                               or self.gate_fusion not in (
                                                   "dense", "interval", "linearized_projection", CARRY_GATE_FUSION,
                                                    FOLDED_PRODUCT_LOOKUP, *PROJECTION_FUSIONS,
                                               )):
            raise SharedMPCError("unsupported shared layer gate fusion")

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        a = self.attention
        if self.tight_attention_bound:
            normalized = self.before_attention.staircase_output_bound(
                self.input_bound, compact_staircase=self.compact_norm_staircase,
            )
        else:
            first = self.before_attention.bounds(self.input_bound, refine_inverse=True)
            normalized = first.weight_product // a.scale + 1
        value = a.projection.output_bound(normalized)
        if self.bounded_probability_mass:
            # For n visible positions, 5n/8 <= D/S <= 13n/8. With P=probability_scale
            # and n<=P/8, the rounded initializer x<=P/n+1 is in [0,2P/n]
            # and D*x/S<2P. The precision cap keeps binary64 rounding within 1.
            # One update is y=floor(x*(2P-floor(D*x/S))/P).
            # Maximizing the real quadratic gives y<=P*S/D+x/P<=2P/n.
            # Hence D*y/S <= P+13/4 < 2P, so all subsequent updates stay nonnegative.
            # The sum of individually floored probabilities is at most P+3.
            mass = a.probability_scale + 3
            attended = -(-mass * value // a.probability_scale)
        else:
            probability = (13 * (2 * a.probability_scale + 2)) // 8 + 1
            attended = probability * value * self.capacity // a.probability_scale + 1
        residual = self.input_bound + self.output.output_bound(attended)
        second = self.before_mlp.bounds(residual, refine_inverse=True)
        return normalized, attended, residual, second.weight_product // a.scale + 1

    def _norm_lookup(self, site: Literal["pre", "post"]) -> RMSNormLookupMethod | None:
        if self.norm_lookup == "square_inverse_pre_tail_interval":
            return "square_inverse_tail_interval" if site == "pre" else "square_inverse_interval"
        if self.norm_lookup == "square_inverse_post_tail_interval":
            return "square_inverse_tail_interval" if site == "post" else "square_inverse_interval"
        return self.norm_lookup

    @property
    def output_bound(self) -> int:
        _, _, residual, normalized = self.bounds
        return residual + SharedMLPBounds.for_weights(self.mlp, normalized, self.attention.scale).output

    def _mlp_execution_bound(self, residual: int, normalized: int) -> int:
        if self.gate_fusion not in (
            *PROJECTION_FUSIONS, "linearized_projection", CARRY_GATE_FUSION, FOLDED_PRODUCT_LOOKUP,
        ) or not self.staircase_norm:
            return normalized
        staircase_bound = self.before_mlp.staircase_output_bound(
            residual, compact_staircase=self.compact_norm_staircase
            or self.norm_lookup in ("inverse_mean_interval", "inverse_auto_interval"),
        )
        return min(normalized, staircase_bound)

    def schedule(self, prefix: str, start: int, stop: int, *, batch: int = 1, shared_prefix: bool = False,
                 lookups: list | None = None, preprojected_qkv: bool = False, compact_reciprocal: bool = False,
                 _periodic: _PeriodicLayer | None = None, qkv_constants: CandidateQKV | None = None):
        """Ordered floor slots and independent multiplication shapes for one step."""
        if (not prefix or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= self.capacity or type(batch) is not int or batch < 1):
            raise SharedMPCError("invalid shared layer step")
        if type(shared_prefix) is not bool or (shared_prefix and (batch != 2 or stop - start != 2)):
            raise SharedMPCError("shared prefix requires two rows and two branches")
        if shared_prefix and self.attention.contracted_products:
            raise SharedMPCError("contracted attention requires ordinary KV rows")
        if type(preprojected_qkv) is not bool or (
            preprojected_qkv and (not start or (not shared_prefix and stop - start != 1))
        ):
            raise SharedMPCError("preprojected QKV requires a continued prefix or single decode row")
        base = f"{prefix}.{stop}"
        rows = PREFIX_ROWS if shared_prefix else (batch, stop - start)
        floors, products = [], {}

        def floor(name, shape, bits, bound, *, use_boolean=None):
            if use_boolean is None:
                use_boolean = self.boolean_short_floors
            if (
                use_boolean and bits <= MAX_BOOLEAN_FLOOR_SHIFT
                and bound < 1 << (MAX_BOOLEAN_FLOOR_BITS - 1) and 2 * prod(shape) <= ADAPTIVE_FLOOR_LIMIT
            ):
                if lookups is None:
                    raise SharedMPCError("short floor circuit requires a typed lookup schedule")
                lookups.append(BooleanCarryTruncation(name, shape, bits, bound))
            else:
                floors.append((name, shape, bits))

        def norm(site, approximation, bound):
            name = f"{base}.{site}"
            lookup_method = self._norm_lookup(site)
            norm_shape = (*rows, approximation.weight.size)
            weight_bounds = {} if site in self.boolean_norm_weight_floors else None
            shifts = approximation.exact_truncation_schedule(
                norm_shape, bound, prefix=name, refine_inverse=True, staircase=self.staircase_norm,
                compact_staircase=self.compact_norm_staircase, fuse_tail=self.fuse_norm_tail,
                lookup_method=lookup_method, lookups=lookups, weight_floor_bounds=weight_bounds,
            )
            for operation, shape, bits in shifts:
                if weight_bounds and operation in weight_bounds:
                    floor(operation, shape, bits, weight_bounds[operation], use_boolean=True)
                else:
                    floors.append((operation, shape, bits))
            if not uses_square_lookup(lookup_method):
                products[f"{name}.square"] = norm_shape
            if not uses_joint_tail_lookup(lookup_method):
                products[f"{name}.normalize"] = norm_shape
            if not self.staircase_norm:
                for stage in ("square", "statistic", "update"):
                    products[f"{name}.newton_{stage}"] = (*rows, 1)

        normalized, attended, residual, mlp_bound = self.bounds
        if not preprojected_qkv:
            norm("pre", self.before_attention if _periodic is None else _periodic.before_attention,
                 self.input_bound)
        for op in self.attention.operations(
            prefix, batch=batch, query_tokens=stop - start, key_tokens=stop, hidden_bound=normalized,
            reuse_attention=shared_prefix and self.reuse_attention, qkv_rows=rows, qkv_constants=qkv_constants,
            _qkv_input_repeats=_periodic.repeats if _periodic is not None else 1,
        ):
            if op.indexed is not None or op.fusion is not None:
                if lookups is None:
                    raise SharedMPCError("attention requires a typed lookup schedule")
                if op.indexed is not None and compact_reciprocal:
                    lookups.append(IntervalIndexedLookup.from_dense(op.indexed))
                else:
                    lookups.append(op.indexed if op.indexed is not None else op.fusion)
            elif op.shift:
                if op.operation_id.startswith(f"{base}.qkv."):
                    if not preprojected_qkv:
                        bound = self.attention.projection.scaled_bound(normalized) if self.boolean_short_floors else 0
                        floor(op.operation_id, op.shape, op.shift, bound)
                else:
                    floors.append((op.operation_id, op.shape, op.shift))
            else:
                products[op.operation_id] = op.shape if op.contraction is None else op.contraction
        if self.output.scale > 1:
            output = self.output if _periodic is None else _periodic.output
            bound = output.scaled_bound(attended) if self.boolean_short_floors else 0
            floor(f"{base}.out.truncate", (*rows, output.coefficients.shape[0]), output.scale.bit_length() - 1, bound)
        post = self.before_mlp if _periodic is None else _periodic.before_mlp
        norm("post", post, residual)
        projection_floors = [] if self.boolean_short_floors else None
        shifts, pairs, gate = network_mlp_schedule(
            self.mlp if _periodic is None else _periodic.mlp, (*rows, post.weight.size),
            hidden_bound=self._mlp_execution_bound(residual, mlp_bound),
            scale=self.attention.scale, prefix=f"{base}.mlp",
            batch_gate_up=self.batch_gate_up, gate_fusion=self.gate_fusion,
            projection_floors=projection_floors,
        )
        projection_bounds = {name: bound for name, _, _, bound in projection_floors or ()}
        for name, shape, bits in shifts:
            if name in projection_bounds:
                floor(name, shape, bits, projection_bounds[name])
            else:
                floors.append((name, shape, bits))
        products.update(pairs)
        if gate is not None:
            if lookups is None:
                raise SharedMPCError("gate fusion requires a typed lookup schedule")
            lookups.append(gate)
        return floors, products


class NetworkSharedLayer:
    """Fixed batch per party. Retire the whole layer on any failed step."""

    def __init__(
        self, party: SharedComputeParty, plan: SharedLayerPlan, *, prefix: str, batch: int = 1,
        shared_prefix: bool = False, resident_prefix: bool = False, _periodic: _PeriodicLayer | None = None,
    ):
        if type(batch) is not int or batch < 1:
            raise SharedMPCError("invalid shared layer batch")
        if type(shared_prefix) is not bool or (shared_prefix and (batch != 2 or plan.capacity < 2 or not prefix)):
            raise SharedMPCError("shared prefix requires two branches and capacity for two tokens")
        if shared_prefix and plan.attention.contracted_products:
            raise SharedMPCError("contracted attention requires ordinary KV rows")
        if type(resident_prefix) is not bool or (resident_prefix and not shared_prefix):
            raise SharedMPCError("resident prefix requires shared-prefix execution")
        self.batch = batch
        if party.truncation_method == "probabilistic":
            raise SharedMPCError("shared layer requires exact truncation")
        self.party, self.plan, self.prefix = party, plan, prefix
        self._periodic = _periodic
        self._busy = False
        qkv_repeats = _periodic.repeats if _periodic is not None else 1
        if shared_prefix:
            self.attention = NetworkSharedPrefixAttention(
                party, plan.attention, prefix=prefix,
                maximum_tokens=plan.capacity if resident_prefix else None, reuse_attention=plan.reuse_attention,
                _qkv_input_repeats=qkv_repeats,
            )
        else:
            self.attention = NetworkSharedKVAttention(
                party, plan.attention, prefix=prefix, maximum_tokens=plan.capacity, _qkv_input_repeats=qkv_repeats,
            )

    async def run(self, hidden: SharedTensor, *, position: int) -> SharedTensor:
        return await self._run(hidden, position=position)

    async def _norm(
        self, base: str, site: Literal["pre", "post"],
        approximation: RMSNormApproximation, value: SharedTensor, bound: int,
    ) -> SharedTensor:
        plan, periodic = self.plan, self._periodic
        if periodic is not None:
            value = periodic.select(value)
        return await NetworkSharedRMSNorm(
            self.party, approximation, prefix=f"{base}.{site}", refine_inverse=True, staircase=plan.staircase_norm,
            compact_staircase=plan.compact_norm_staircase, fuse_tail=plan.fuse_norm_tail,
            lookup_method=plan._norm_lookup(site),
        ).run(value, signed_bound=bound)

    async def _run(
        self, hidden: SharedTensor, *, position: int, preprojected_qkv: SharedTensor | None = None,
    ) -> SharedTensor:
        if self._busy:
            raise SharedMPCError("shared layer step is in flight")
        self._busy = True
        try:
            plan, party, periodic = self.plan, self.party, self._periodic
            if (len(hidden.shape) != 3
                    or hidden.shape[-1] != plan.before_attention.weight.size
                    or hidden.scale != plan.attention.scale
                    or type(position) is not int):
                raise SharedMPCError("shared layer sequence, position or scale is invalid")
            if isinstance(self.attention, NetworkSharedPrefixAttention):
                if hidden.shape[:2] != PREFIX_ROWS:
                    raise SharedMPCError("shared prefix needs one prompt and two candidate rows")
                self.attention.check_position(position)
                stop = position + 2
            elif (hidden.shape[0] != self.batch or position != self.attention.position
                    or not 0 < hidden.shape[1] <= plan.capacity - position):
                raise SharedMPCError("shared layer sequence, position or scale is invalid")
            else:
                stop = position + hidden.shape[1]
            base = f"{self.prefix}.{stop}"
            normalized, attended, residual, mlp_bound = plan.bounds
            if preprojected_qkv is None:
                pre = plan.before_attention if periodic is None else periodic.before_attention
                x = await self._norm(base, "pre", pre, hidden, plan.input_bound)
                if periodic is not None:
                    x = periodic.expand(x)
                heads = await self.attention.run(x, position=position, hidden_bound=normalized)
            else:
                party.runtime._check(hidden)
                if preprojected_qkv.shape[:2] != hidden.shape[:2]:
                    raise SharedMPCError("preprojected QKV row geometry differs from the residual")
                heads = await self.attention._run(
                    preprojected_qkv, position=position, hidden_bound=normalized, preprojected=True,
                )
            merged = SharedTensor(
                heads.session_id, f"{base}.merged", heads.party,
                np.ascontiguousarray(heads.values.transpose(0, 2, 1, 3).reshape(*hidden.shape[:2], -1)),
                heads.scale,
            )
            projected, _ = await party.quantized_linear(
                merged, plan.output if periodic is None else periodic.output, f"{base}.out", signed_bound=attended,
            )
            if periodic is not None:
                projected = periodic.expand(projected)
            skip = party.runtime.add(hidden, projected, f"{base}.skip")
            post = plan.before_mlp if periodic is None else periodic.before_mlp
            x = await self._norm(base, "post", post, skip, residual)
            mlp = plan.mlp if periodic is None else periodic.mlp
            delta = await NetworkSharedMLP(party, mlp, prefix=f"{base}.mlp").run(
                x, hidden_bound=plan._mlp_execution_bound(residual, mlp_bound),
                batch_gate_up=plan.batch_gate_up, gate_fusion=plan.gate_fusion,
            )
            if periodic is not None:
                delta = periodic.expand(delta)
            return party.runtime.add(skip, delta, f"{base}.result")
        except BaseException:
            self.attention.cancel()
            raise
        finally:
            self._busy = False
