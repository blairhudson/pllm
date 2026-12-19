"""Compose exact full-head capacity reductions before graph admission."""

from dataclasses import replace

from .shared_attention_capacity import key_reduced_vocabulary_plan
from .shared_mlp_fusion import carry_mlp_vocabulary_plan
from .shared_mpc import SharedMPCError
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_vocabulary_norm_tail import joint_norm_tail_vocabulary_plan
from .shared_vocabulary_split import compact_split_comparison_bound


def capacity_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, compact_splits: bool = False, packed_values: bool = False,
    indexed_probability: bool = False, boolean_layers: tuple[int, ...] = (),
    norm_tail_sites: tuple[str, ...] | None = None, carry_mlp: bool = False, paired_scores: bool = False,
    carry_scores: bool = False, seeded_carry_scores: bool = False, validate: bool = True,
) -> VocabularyFeedbackPlan:
    """Apply requested reductions, optionally deferring intermediate lookup admission."""
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("vocabulary capacity reductions require single opening")
    if any(type(flag) is not bool for flag in (compact_splits, packed_values, indexed_probability, carry_mlp,
                                                paired_scores, carry_scores, seeded_carry_scores, validate)):
        raise SharedMPCError("vocabulary capacity options must be boolean")
    if type(boolean_layers) is not tuple or (boolean_layers and not indexed_probability):
        raise SharedMPCError("Boolean score selectors require indexed probability")
    if sum((paired_scores, carry_scores, seeded_carry_scores)) > 1:
        raise SharedMPCError("choose one long score selector encoding")
    long_scores = paired_scores or carry_scores or seeded_carry_scores
    if compact_splits:
        bound = compact_split_comparison_bound(plan.head_weight, hidden_bound=plan.layers[-1].output_bound)
        if not plan.vocabulary.split_selector_levels or bound is None:
            raise SharedMPCError("compact splits require a certified split comparison prefix")
        plan = replace(plan, vocabulary=replace(plan.vocabulary, split_comparison_bound=bound))
    if carry_mlp:
        plan = carry_mlp_vocabulary_plan(plan)
    if long_scores:
        from .shared_vocabulary_long import long_vocabulary_plan, validate_long_vocabulary_plan

        if not boolean_layers:
            raise SharedMPCError("long score options require Boolean score layers")
        plan = long_vocabulary_plan(
            plan, packed_values=packed_values, boolean_layers=boolean_layers, carry_scores=carry_scores,
            seeded_carry_scores=seeded_carry_scores, validate=False,
        )
    elif packed_values or indexed_probability:
        plan = key_reduced_vocabulary_plan(
            plan, packed_values=packed_values, indexed_probability=indexed_probability, boolean_layers=boolean_layers,
            validate=validate,
        )
    if norm_tail_sites is not None:
        plan = joint_norm_tail_vocabulary_plan(plan, sites=norm_tail_sites)
    if long_scores and validate:
        validate_long_vocabulary_plan(plan)
    return plan
