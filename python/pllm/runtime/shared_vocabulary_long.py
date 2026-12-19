"""Opt-in exact attention capacity reductions for long vocabulary feedback."""

from dataclasses import fields, replace

from .shared_attention import _SERIAL_CARRY_ENCODING, _SERIAL_PAIRED_ENCODING
from .shared_attention_capacity import key_reduced_vocabulary_plan
from .shared_indexed import IntervalIndexedLookup, IntervalOnlyTableRow
from .shared_mpc import SharedMPCError
from .shared_score_fusion import ScoreFloorFusion, _MAX_HMAC_PER_ROLE
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


class _PrefixBoundVocabularyPlan(VocabularyFeedbackPlan):
    """Price the existing indexed evaluator with the committed public trie bound."""

    __slots__ = ()

    def schedule(self, *, lookups=None):
        if lookups is None:
            return super().schedule()
        stages = []
        schedule = super().schedule(lookups=stages)
        lookups.extend(tuple(
            replace(
                slot, prefix_work_bound=True,
                forced_prefix_work_bound=any(isinstance(row, IntervalOnlyTableRow) for row in slot.rows),
            ) if isinstance(slot, IntervalIndexedLookup) else slot
            for slot in stage
        ) for stage in stages)
        return schedule


def prefix_bound_vocabulary_plan(plan: VocabularyFeedbackPlan) -> VocabularyFeedbackPlan:
    """Opt into the tighter indexed bound before running intermediate transforms."""
    if not isinstance(plan, VocabularyFeedbackPlan):
        raise SharedMPCError("indexed prefix work requires a vocabulary feedback plan")
    if isinstance(plan, _PrefixBoundVocabularyPlan):
        return plan
    return _PrefixBoundVocabularyPlan(**{
        field.name: getattr(plan, field.name) for field in fields(VocabularyFeedbackPlan) if field.init
    })


def long_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, boolean_layers: tuple[int, ...] | None = None, packed_values: bool = True,
    carry_scores: bool = False, validate: bool = True,
) -> VocabularyFeedbackPlan:
    """Compose after interval decoder fusion, retaining exact score and probability floors.

    By default every decoder layer uses paired Boolean score selectors on
    continued rows. ``carry_scores`` uses their additive-share carry circuit
    instead; ``boolean_layers`` selects which layers use the chosen circuit.
    When composing further transforms, defer validation until the final graph.
    """
    if type(carry_scores) is not bool or type(validate) is not bool:
        raise SharedMPCError("long vocabulary options must be boolean")
    reduced = key_reduced_vocabulary_plan(
        prefix_bound_vocabulary_plan(plan),
        packed_values=packed_values, indexed_probability=True, boolean_layers=boolean_layers,
        boolean_encoding=_SERIAL_CARRY_ENCODING if carry_scores else _SERIAL_PAIRED_ENCODING,
        validate=False,
    )
    if validate:
        validate_long_vocabulary_plan(reduced)
    return reduced


def validate_long_vocabulary_plan(plan: VocabularyFeedbackPlan) -> None:
    """Bind the final lookup schedules and enforce their combined work limit."""
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("long vocabulary validation requires single-opening vocabulary feedback")
    _, stages = plan._graph_binding()
    work = sum(slot.evaluate_hmacs for stage in stages for slot in stage
               if isinstance(slot, (IntervalIndexedLookup, ScoreFloorFusion)))
    if work > _MAX_HMAC_PER_ROLE:
        raise SharedMPCError("long vocabulary plan exceeds the aggregate evaluation work limit")
