"""Opt-in exact round reductions for the serial private vocabulary decoder."""

from dataclasses import replace

from .shared_mpc import SharedMPCError
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def fused_vocabulary_plan(plan: VocabularyFeedbackPlan, *, validate: bool = True) -> VocabularyFeedbackPlan:
    """Specialize eligible layers without changing their integer outputs.

    The score bound must certify a zero half-square term. The indexed
    reciprocal holds the original four-step Newton result; probability and
    value floors still happen at their original sites. RMSNorm and the gate
    reuse the existing exact floor and public-table implementations. A composing
    caller may defer graph admission until after its final transform.
    """
    if type(validate) is not bool:
        raise SharedMPCError("decoder fusion validation option must be boolean")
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
    if validate:
        fused.graph_fingerprint()
    return fused


def interval_vocabulary_plan(plan: VocabularyFeedbackPlan, *, validate: bool = True) -> VocabularyFeedbackPlan:
    """Fuse the two certified score floors and compact the exact reciprocal tables.

    Compose after ``fused_vocabulary_plan`` and any embedding or gate transforms.
    Both attention changes reuse existing party-local lookups and preserve the
    original public head, token ordering, probability floors and KV updates.
    """
    if type(validate) is not bool:
        raise SharedMPCError("interval decoder validation option must be boolean")
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("interval vocabulary decoding requires single-opening feedback")
    if any(
        layer.attention.score_method not in ("zero_square", "fusion")
        or layer.attention.reciprocal_method not in ("indexed", "indexed_interval")
        or layer.attention.score_fusion_encoding != "interval"
        or layer.attention.probability_method != "floor"
        for layer in plan.layers
    ):
        raise SharedMPCError("interval vocabulary decoding requires fused layers with exact indexed reciprocals")
    layers = tuple(
        replace(layer, attention=replace(layer.attention, score_method="fusion", reciprocal_method="indexed_interval"))
        for layer in plan.layers
    )
    reduced = replace(plan, layers=layers)
    if validate:
        reduced.graph_fingerprint()
    return reduced
