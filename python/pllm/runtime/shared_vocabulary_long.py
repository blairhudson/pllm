"""Opt-in exact attention capacity reductions for long vocabulary feedback."""

from dataclasses import fields, replace

from .shared_attention import _SERIAL_CARRY_ENCODING, _SERIAL_PAIRED_ENCODING, _SERIAL_SEEDED_CARRY_ENCODING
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
    carry_scores: bool = False, seeded_carry_scores: bool = False, validate: bool = True,
) -> VocabularyFeedbackPlan:
    """Compose after interval decoder fusion, retaining exact score and probability floors.

    By default every decoder layer uses paired Boolean score selectors on
    continued rows. ``carry_scores`` uses their additive-share carry circuit
    instead, and ``seeded_carry_scores`` uses the same circuit with seeded
    offline material. ``boolean_layers`` selects which layers use the circuit.
    When composing further transforms, defer validation until the final graph.
    """
    if any(type(flag) is not bool for flag in (carry_scores, seeded_carry_scores, validate)):
        raise SharedMPCError("long vocabulary options must be boolean")
    if carry_scores and seeded_carry_scores:
        raise SharedMPCError("choose either dense or seeded carry score selectors")
    encoding = _SERIAL_CARRY_ENCODING if carry_scores else _SERIAL_PAIRED_ENCODING
    if seeded_carry_scores:
        encoding = _SERIAL_SEEDED_CARRY_ENCODING
    reduced = key_reduced_vocabulary_plan(
        prefix_bound_vocabulary_plan(plan),
        packed_values=packed_values, indexed_probability=True, boolean_layers=boolean_layers,
        boolean_encoding=encoding, validate=False,
    )
    if validate:
        validate_long_vocabulary_plan(reduced)
    return reduced


def validate_long_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, admit: bool = False, step_exchange_target: int | None = None,
    dense_split_tables: bool = False, dense_short_tables: bool = False,
) -> dict | None:
    """Bind final lookup work; optionally validate the entire selected wide allocation.

    Use the same delivery options when issuing the validated plan. A refusal
    raises before any material is issued; a successful full check returns its quote.
    """
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("long vocabulary validation requires single-opening vocabulary feedback")
    if any(type(flag) is not bool for flag in (admit, dense_split_tables, dense_short_tables)):
        raise SharedMPCError("long vocabulary validation options must be boolean")
    if not admit and (step_exchange_target is not None or dense_split_tables or dense_short_tables):
        raise SharedMPCError("wide delivery options require full vocabulary admission validation")
    _, stages = plan._graph_binding()
    work = sum(slot.evaluate_hmacs for stage in stages for slot in stage
                if isinstance(slot, (IntervalIndexedLookup, ScoreFloorFusion)))
    if work > _MAX_HMAC_PER_ROLE:
        raise SharedMPCError("long vocabulary plan exceeds the aggregate evaluation work limit")
    if admit:
        from .shared_graph_scale import quote_vocabulary_graph_scale

        if any(plan.comparison_schedule()):
            raise SharedMPCError("long vocabulary admission requires a single wide preparation schedule")
        quote = quote_vocabulary_graph_scale(
            plan, step_exchange_target=step_exchange_target, dense_split_tables=dense_split_tables,
            dense_short_tables=dense_short_tables,
        )
        if quote["binding"]:
            raise SharedMPCError(f"long vocabulary plan exceeds admission: {', '.join(quote['binding'])}")
        score = [slot for stage in stages for slot in stage if isinstance(slot, ScoreFloorFusion)]
        seeded = [slot for slot in score if slot.seeded_expansion_bytes]
        quote["lookup_evaluate_hmacs_per_party"] = work
        quote["seeded_score_material_per_party"] = dict(
            wire_body_bytes=sum(slot.body_bytes for slot in seeded),
            retained_bytes=sum(slot.body_bytes for slot in seeded),
            shake_output_bytes=sum(slot.seeded_expansion_bytes for slot in seeded),
            expanded_array_bytes=sum(slot.seeded_expanded_bytes for slot in seeded),
            peak_slot_expanded_array_bytes=max((slot.seeded_expanded_bytes for slot in seeded), default=0),
        )
        return quote
    return None
