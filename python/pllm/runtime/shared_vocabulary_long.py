"""Opt-in exact attention capacity reductions for long vocabulary feedback."""

from dataclasses import fields, replace

from .shared_attention import _SERIAL_BOOLEAN_ENCODING, _SERIAL_PAIRED_ENCODING
from .shared_attention_capacity import key_reduced_vocabulary_plan
from .shared_indexed import IntervalIndexedLookup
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
            replace(slot, prefix_work_bound=True) if isinstance(slot, IntervalIndexedLookup) else slot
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
) -> VocabularyFeedbackPlan:
    """Compose after interval decoder fusion, retaining exact score and probability floors.

    By default every decoder layer uses paired Boolean score selectors on
    continued rows. Explicit layer indices allow a key/exchange tradeoff.
    Existing wide admission still controls the combined decoder and head.
    """
    reduced = key_reduced_vocabulary_plan(
        prefix_bound_vocabulary_plan(plan),
        packed_values=packed_values, indexed_probability=True, boolean_layers=boolean_layers,
    )
    layers = tuple(
        replace(layer, attention=replace(layer.attention, score_fusion_encoding=_SERIAL_PAIRED_ENCODING))
        if layer.attention.score_fusion_encoding == _SERIAL_BOOLEAN_ENCODING else layer
        for layer in reduced.layers
    )
    reduced = replace(reduced, layers=layers)
    _, stages = reduced._graph_binding()
    work = sum(slot.evaluate_hmacs for stage in stages for slot in stage
               if isinstance(slot, (IntervalIndexedLookup, ScoreFloorFusion)))
    if work > _MAX_HMAC_PER_ROLE:
        raise SharedMPCError("long vocabulary plan exceeds the aggregate evaluation work limit")
    return reduced
