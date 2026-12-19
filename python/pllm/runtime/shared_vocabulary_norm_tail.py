"""Opt-in exact joint RMSNorm tail lookups for serial vocabulary decoding."""

from dataclasses import replace
from typing import Literal

from .shared_indexed import IntervalIndexedLookup
from .shared_mpc import SharedMPCError
from .shared_score_fusion import ScoreFloorFusion, _MAX_HMAC_PER_ROLE
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


_TailSite = Literal["pre", "post", "both", "none"]
_METHODS = {
    "pre": "square_inverse_pre_tail_interval",
    "post": "square_inverse_post_tail_interval",
    "both": "square_inverse_tail_interval",
    "none": "square_inverse_interval",
}


def joint_norm_tail_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, sites: tuple[_TailSite, ...] | None = None,
) -> VocabularyFeedbackPlan:
    """Replace normalization products and signed floors after square/inverse lookups.

    Compose after ``fused_vocabulary_plan``. Select each layer's sites explicitly
    to fit the existing lookup limits, or omit ``sites`` to transform every norm.
    """
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("joint RMSNorm tails require single-opening vocabulary feedback")
    if any(layer.norm_lookup not in _METHODS.values() for layer in plan.layers):
        raise SharedMPCError("joint RMSNorm tails require square and inverse interval lookups")
    if sites is None:
        sites = ("both",) * len(plan.layers)
    if type(sites) is not tuple or len(sites) != len(plan.layers) or any(
        type(site) is not str or site not in _METHODS for site in sites
    ):
        raise SharedMPCError("joint RMSNorm tail sites must select pre, post, both, or none for each layer")
    layers = tuple(replace(layer, norm_lookup=_METHODS[site]) for layer, site in zip(plan.layers, sites, strict=True))
    reduced = replace(plan, layers=layers)
    _, lookups = reduced._graph_binding()
    work = sum(slot.evaluate_hmacs for stage in lookups for slot in stage
               if isinstance(slot, (IntervalIndexedLookup, ScoreFloorFusion)))
    if work > _MAX_HMAC_PER_ROLE:
        raise SharedMPCError("joint RMSNorm tails exceed the combined interval work limit")
    return reduced
