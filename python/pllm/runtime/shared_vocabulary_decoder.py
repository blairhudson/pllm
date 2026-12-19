"""Opt-in exact round reductions for the serial private vocabulary decoder."""

from dataclasses import replace

from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def fused_vocabulary_plan(plan: VocabularyFeedbackPlan) -> VocabularyFeedbackPlan:
    """Specialize eligible layers without changing their integer outputs.

    The score bound must certify a zero half-square term. The indexed
    reciprocal holds the original four-step Newton result; probability and
    value floors still happen at their original sites. RMSNorm and the gate
    reuse the existing exact floor and public-table implementations.
    """
    layers = tuple(
        replace(
            layer,
            attention=replace(
                layer.attention, score_method="zero_square", reciprocal_method="indexed",
                compact_qkv=True,
            ),
            staircase_norm=True,
            norm_lookup="square_inverse_interval",
            fuse_norm_tail=True,
            gate_fusion="projection_product",
        )
        for layer in plan.layers
    )
    fused = replace(plan, layers=layers)
    # Check every public schedule before the caller commits or issues material.
    fused.graph_fingerprint()
    return fused
