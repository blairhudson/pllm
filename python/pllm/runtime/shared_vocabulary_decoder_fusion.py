"""Opt in to exact ranked normalization tails throughout a vocabulary decoder."""

from dataclasses import replace

from .shared_indexed import IntervalIndexedLookup
from .shared_mpc import SharedMPCError
from .shared_score_fusion import ScoreFloorFusion, _MAX_HMAC_PER_ROLE
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_vocabulary_long import prefix_bound_vocabulary_plan
from .shared_vocabulary_norm_tail import _METHODS


def transform(plan: VocabularyFeedbackPlan) -> VocabularyFeedbackPlan:
    """Compose after interval decoder fusion, keeping all decoder weights and floors."""
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("ranked normalization tails require single-opening vocabulary feedback")
    method = "square_inverse_ranked_tail_interval"
    if any(layer.norm_lookup not in (*_METHODS.values(), method) for layer in plan.layers):
        raise SharedMPCError("ranked normalization tails require square and inverse interval lookups")
    layers = tuple(replace(layer, norm_lookup=method) for layer in plan.layers)
    reduced = replace(prefix_bound_vocabulary_plan(plan), layers=layers)
    _, stages = reduced._graph_binding()
    work = sum(slot.evaluate_hmacs for stage in stages for slot in stage
               if isinstance(slot, (IntervalIndexedLookup, ScoreFloorFusion)))
    if work > _MAX_HMAC_PER_ROLE:
        raise SharedMPCError("ranked normalization tails exceed the aggregate evaluation work limit")
    return reduced
