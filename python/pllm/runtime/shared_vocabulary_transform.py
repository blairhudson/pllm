"""Public output-head transformations for resident private feedback."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .shared_mpc import SharedMPCError
from .shared_vocabulary_compaction import VocabularyCompaction, compile_vocabulary_compaction
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def compact_vocabulary_plan(
    plan: VocabularyFeedbackPlan,
) -> tuple[VocabularyFeedbackPlan, VocabularyCompaction]:
    """Certify the complete head, then project all public records in original tie order."""
    vocabulary = plan.vocabulary
    if not vocabulary.single_opening or vocabulary.original_ids is not None:
        raise SharedMPCError("head compaction requires an unmapped single-opening vocabulary")
    certificate = compile_vocabulary_compaction(plan.head_weight)
    certificate.verify(plan.head_weight)
    ids = np.asarray(certificate.padded_ids, dtype=np.intp)
    compact = replace(
        vocabulary, embeddings=vocabulary.embeddings[ids],
        original_ids=certificate.padded_ids, original_count=vocabulary.candidates,
    )
    # Rebuild any precomputed projections from the same retained embedding rows.
    return replace(plan, vocabulary=compact, head_weight=plan.head_weight[ids]), certificate
