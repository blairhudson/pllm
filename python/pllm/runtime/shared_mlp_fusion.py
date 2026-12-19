"""Opt-in exact MLP floor circuits for batched folded vocabulary layers."""

from __future__ import annotations

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .shared_mlp import CARRY_GATE_FUSION, SharedMLPWeights, _mlp_carry_plan
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor, ring_opening_payload_bytes

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def carry_mlp_vocabulary_plan(plan: VocabularyFeedbackPlan) -> VocabularyFeedbackPlan:
    """Replace eligible projection and product floor masks with Beaver circuits."""
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan

    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("carry MLP vocabulary reduction requires single-opening feedback")
    layers = tuple(
        replace(layer, gate_fusion=CARRY_GATE_FUSION)
        if layer.gate_fusion == "linearized_projection" and layer.batch_gate_up and layer.mlp.up_matrix.scale > 1
        else layer
        for layer in plan.layers
    )
    reduced = replace(plan, layers=layers)
    reduced.graph_fingerprint()
    return reduced


async def run_mlp_with_carry_floors(
    party: SharedComputeParty, weights: SharedMLPWeights, hidden: SharedTensor, *,
    prefix: str, hidden_bound: int, batch_gate_up: bool,
) -> SharedTensor:
    """Execute the registered carry schedule and keep the original down floor."""
    runtime = party.runtime
    try:
        runtime._check(hidden)
        if party.truncation_method == "probabilistic":
            raise SharedMPCError("carry MLP requires exact truncation for its down projection")
        plan = _mlp_carry_plan(
            weights, hidden.shape, hidden_bound=hidden_bound, scale=hidden.scale, prefix=prefix,
            batch_gate_up=batch_gate_up,
        )
        if any(
            prod(shape) > party.max_opening_elements
            or ring_opening_payload_bytes(runtime.session_id, name, runtime.party, shape, multiply=True)
            > party.peer.max_payload_bytes
            for name, shape in plan.products(prefix).items()
        ):
            raise SharedMPCError("carry MLP products exceed peer opening bounds")

        projection = plan.projection
        numerator, _ = await party.quantized_linear(
            hidden, PublicQuantizedMatrix(projection.coefficients, projection.row_multipliers, 1),
            f"{prefix}.gate_up_linearized", signed_bound=hidden_bound,
        )
        numerator = runtime.reinterpret_scale(numerator, hidden.scale * projection.scale, f"{prefix}.gate_up_scaled")
        combined = await plan.projection_floor.run(party, numerator)
        activation, up = (
            SharedTensor(combined.session_id, f"{prefix}.{name}", combined.party,
                         np.ascontiguousarray(values), combined.scale)
            for name, values in zip(("activation", "up"), np.split(combined.values, 2, axis=-1), strict=True)
        )
        product = await party.multiply(activation, up, f"{prefix}.gate_product")
        product = await plan.product_floor.run(party, product)
        output, _ = await party.quantized_linear(
            product, weights.down_matrix, f"{prefix}.down_quantize",
            signed_bound=-(-plan.product_floor.signed_bound // plan.scale),
        )
        return output
    except BaseException as exc:
        party.preprocessing.cancel()
        party.peer.state.abort(f"shared MLP carry floors failed: {type(exc).__name__}")
        raise
