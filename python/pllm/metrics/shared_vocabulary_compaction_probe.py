"""Local selector material quotes for certified public head compaction."""

from dataclasses import replace
from math import prod
from time import perf_counter

from pllm.runtime.shared_compact_fss import arithmetic_body_bytes
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_feedback import VocabularyFeedbackPlan
from pllm.runtime.shared_vocabulary_transform import compact_vocabulary_plan

from .shared_graph_scale_probe import vocabulary_graph_scale_fixture
from .shared_vocabulary_probe import vocabulary_fixture


def _selector_quote(plan: PrivateVocabularyPlan) -> dict:
    floors, moves = plan.schedule("vocabulary.1")
    comparisons = plan.comparison_slots("vocabulary.1")
    if plan.single_opening:
        keys = sum(
            arithmetic_body_bytes(bits, prod(shape), packed_controls=True)
            for _, shape, bits in floors
        )
        exchanges = len(floors)
    else:
        keys = sum(slot.quote().key_bytes for slot in comparisons)
        exchanges = sum(1 + len(slot.carries()) for slot in comparisons)
    return dict(
        comparison_key_bytes_per_party_per_decision=keys,
        selector_exchanges_per_decision=exchanges + len(moves),
        comparison_lanes_per_decision=plan.candidates - 1,
    )


def quote_vocabulary_compaction(plan: VocabularyFeedbackPlan) -> dict:
    """Quote selector material only; no admission, key issue, or traffic."""
    began = perf_counter()
    compact, certificate = compact_vocabulary_plan(plan)
    elapsed = perf_counter() - began
    result = dict(
        width=plan.head_weight.shape[1], source_candidates=certificate.original_count,
        retained_candidates=len(certificate.retained_ids), padded_candidates=compact.vocabulary.candidates,
        local_compilation_seconds=elapsed,
        single_opening=dict(full=_selector_quote(plan.vocabulary), compact=_selector_quote(compact.vocabulary)),
    )
    if certificate.original_count <= 256:
        # Price the same geometry at the historical radix key rate. Runtime
        # support for mapped records uses the single-opening selector.
        radix = replace(plan.vocabulary, single_opening=False)
        result["historical_radix_geometry"] = dict(
            full=_selector_quote(radix),
            compact=_selector_quote(replace(radix, embeddings=compact.vocabulary.embeddings)),
        )
    return result


def run_vocabulary_compaction_quote() -> dict:
    plans = [
        vocabulary_fixture(count, decisions=16, single_opening=True)[0]
        for count in (256, 512, 1024)
    ]
    wide, _ = vocabulary_graph_scale_fixture(width=16, decisions=1, candidates=256)
    wide_selector = replace(wide.vocabulary, algorithm="radix_fss", single_opening=True)
    plans.append(replace(wide, vocabulary=wide_selector))
    return dict(
        schema="pllm.shared_vocabulary_compaction_quote.v1",
        scope="local public compilation and selector schedule quotes; no material issue or transport",
        cases=[quote_vocabulary_compaction(plan) for plan in plans],
    )
