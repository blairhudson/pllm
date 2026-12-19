"""Exact public range reductions for full-head vocabulary feedback."""

from dataclasses import replace

from .shared_mlp import linearized_gate_projection
from .shared_mpc import SharedMPCError
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def width_vocabulary_plan(plan: VocabularyFeedbackPlan, *, batch_folded_gates: bool = False) -> VocabularyFeedbackPlan:
    """Reduce eligible decoder floors after fusion and embedding precomputation.

    Eligibility uses only admitted layer bounds and public weights. The input
    plan retains its full head, layers, and original vocabulary IDs.
    """
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.precompute_embeddings:
        raise SharedMPCError("vocabulary width reductions require precomputed embeddings")
    layers = []
    for layer in plan.layers:
        _, _, residual, mlp_bound = layer.bounds
        hidden_bound = layer._mlp_execution_bound(residual, mlp_bound)
        if (
            layer.gate_fusion == "projection_product"
            and linearized_gate_projection(layer.mlp.gate_matrix, hidden_bound, layer.attention.scale) is not None
        ):
            batch = batch_folded_gates and layer.mlp.gate_matrix.scale == layer.mlp.up_matrix.scale > 1
            layer = replace(layer, gate_fusion="linearized_projection", batch_gate_up=batch)
        layers.append(layer)
    reduced = replace(plan, layers=tuple(layers))
    reduced.graph_fingerprint()
    return reduced
