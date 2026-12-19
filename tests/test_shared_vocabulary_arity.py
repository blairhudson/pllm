"""Mixed-arity schedule admission and real two-party signed/tie parity."""

from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_vocabulary_arity_probe import (
    _response_fixture,
    measure_arity_selection_local,
    quote_arity_response,
)
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_arity import MixedArityVocabularyPlan, mixed_arity_vocabulary_plan


def test_schedule_and_feedback_binding():
    baseline = _response_fixture()
    plan = mixed_arity_vocabulary_plan(baseline, (2, 2, 2, 2, 2, 8), split_selector_levels=3)
    assert plan.graph_fingerprint() != baseline.graph_fingerprint()
    continued, final = plan._selector(1), plan._selector(plan.decisions)
    assert continued.projected_embeddings is not None and final.projected_embeddings is None
    for selection in (continued, final):
        floors, products = selection.schedule("vocabulary.1")
        assert floors[-2:] == [("vocabulary.1.5.compare", (1, 28), 16), ("vocabulary.1.5.rank", (1, 7), 3)]
        assert products["vocabulary.1.5.move"] == (1, 256)
    assert plan.packed_split_operations() == frozenset(
        f"vocabulary.{stop}.{level}.compare" for stop in range(1, 17) for level in range(3)
    )
    for changes in (
        {"arities": (2,) * 7}, {"arities": (4.,) * 4}, {"arities": (4,) * 4, "split_selector_levels": 5},
        {"compressed_moves": True}, {"parallel_winner_moves": True},
    ):
        with pytest.raises(SharedMPCError, match="mixed arity"):
            replace(final, **changes)


@pytest.mark.parametrize("split_exchanges", [3, 2])
def test_full_response_quote_counts_decoder_tradeoff_and_caps(split_exchanges):
    baseline = _response_fixture()
    binary = quote_arity_response(baseline, None, 2, split_exchanges)
    late8 = quote_arity_response(baseline, (2, 2, 2, 2, 2, 8), 2, split_exchanges)
    late16 = quote_arity_response(baseline, (2, 2, 2, 2, 16), 2, split_exchanges)
    assert binary["binding"] == late8["binding"] == []
    assert binary["selector_exchanges"] - late8["selector_exchanges"] == 16 * 3
    assert binary["peak_continuation_exchanges"] - late8["peak_continuation_exchanges"] == 1
    assert late8["key_bytes"] <= 2 << 20 and late8["body_bytes"] <= 8 << 20
    assert late16["binding"] == ["key_bytes"]
    assert late16["ledger"] == "minimum_key"
    assert late16["peak_continuation_exchanges"] is None and late16["key_bytes"] > 2 << 20


def test_split_rank_group_admits_64_continuation_exchanges():
    quote = quote_arity_response(_response_fixture(), (2, 2, 2, 4, 8), 4, 2, continuation_limit=64)
    assert quote["binding"] == quote["continuation_limit"]["binding"] == []
    assert quote["peak_continuation_exchanges"] == 64
    assert quote["key_bytes"] == 2_094_627


@pytest.mark.asyncio
@pytest.mark.parametrize(("arity", "width", "winners", "split", "two"), [
    ((4,), 2, (0, 1, 2, 3), 0, False),
    ((4, 2), 2, (1, 6), 1, True),
    ((2, 4), 2, (7,), 1, False),
    ((2, 2, 8), 16, (13, 31), 2, False),
    ((2, 16), 16, (9, 25), 1, True),
    ((32,), 16, (31,), 1, True),
])
async def test_signed_extrema_stable_ties_and_moved_rows(arity, width, winners, split, two):
    count = int(np.prod(arity))
    values = np.arange(count * width, dtype=np.int64).reshape(count, width)
    values[winners[0], :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    projected = np.concatenate((values[:, ::-1], values), axis=1)
    # Repeated original IDs remain stable by roster order, including the
    # distinct moved embedding/projection of the first row on a tie.
    ids = tuple(100 + i // 2 for i in range(count))
    plan = MixedArityVocabularyPlan(
        values, 32767, 256, algorithm="radix_fss", single_opening=True, projected_embeddings=projected,
        arities=arity, original_ids=ids, original_count=128, split_selector_levels=split,
        packed_split_two_exchange=two,
    )
    logits = np.full((1, count), -plan.logit_bound, dtype=np.int64)
    if len(winners) < count:
        logits[0, list(winners)] = plan.logit_bound
    result = await measure_arity_selection_local(plan, logits)
    assert result["token"] == ids[winners[0]]
    assert result["inventories_depleted"] and result["projected_embedding_sha256"]
