"""Replace exact binary vocabulary floors with packed Boolean carry comparisons."""

from dataclasses import replace

from .shared_mpc import SharedMPCError
from .shared_vocabulary import PrivateVocabularyPlan
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def boolean_vocabulary_plan(plan: VocabularyFeedbackPlan, *, levels: int) -> VocabularyFeedbackPlan:
    """Replace a prefix of the public split-selector levels without changing records or weights."""
    if (
        not isinstance(plan, VocabularyFeedbackPlan) or type(plan.vocabulary) is not PrivateVocabularyPlan
        or not plan.vocabulary.single_opening or type(levels) is not int
        or not 0 <= levels <= plan.vocabulary.split_selector_levels
    ):
        raise SharedMPCError("Boolean vocabulary transform requires a single-opening binary split prefix")
    if levels == plan.vocabulary.boolean_selector_levels:
        return plan
    return replace(plan, vocabulary=replace(plan.vocabulary, boolean_selector_levels=levels))
