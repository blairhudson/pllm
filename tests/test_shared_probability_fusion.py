import asyncio
from dataclasses import replace
from itertools import accumulate, pairwise

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import (
    combined_graph_scale_plan,
    graph_scale_fixture,
    integrated_graph_scale_plan,
)
from pllm.runtime.shared_attention_reuse import PrefixAttentionRows
from pllm.runtime.shared_indexed import IndexedTableRow, IntervalIndexedLookup, _IndexedShare, _issue_shares
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_probability import IndexedProbability
from pllm.runtime.shared_reciprocal import build_indexed_reciprocal
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
from test_shared_indexed import _local, _newton
from test_shared_score_fusion import stock


def _probability(keys):
    reciprocal = build_indexed_reciprocal(
        operation_id="inverse", batch=2, heads=2, query_tokens=2, key_tokens=keys,
        scale=256, probability_scale=65536, offset_min=-4, offset_max=2, exponential_bound=258,
        reuse_attention=True,
    )
    return IndexedProbability.from_reciprocal(
        reciprocal, alphabet=tuple(range(252, 259)), prefix="attention", positions=PrefixAttentionRows(keys),
    )


@pytest.mark.parametrize("keys", (2, 24, 48))
def test_probability_columns_match_each_individually_floored_probability(keys):
    slot = _probability(keys).lookup
    for ordinal, count in enumerate((keys - 1, keys, keys)):
        row = slot.rows[ordinal]
        columns = (row, *(column[ordinal] for column in slot.additional_columns))
        for offset, deltas in enumerate(zip(*(column.values for column in columns), strict=True)):
            denominator = row.origin + offset
            inverse = _newton(denominator, count, 256, 65536)
            assert tuple(accumulate(deltas)) == tuple(exp * inverse // 256 for exp in range(252, 259))
    assert IntervalIndexedLookup.from_dense(slot) is slot
    assert slot.output_shape == (1, 2, 3, 7) and slot.elements == 6


@pytest.mark.asyncio
async def test_vector_consumes_one_mask_per_row_and_binds_all_columns():
    slot = _probability(48).lookup
    counts = (47, 48, 48)
    values = np.array([[count * 252 for count in counts], [count * 258 for count in counts]])[None, ..., None]
    async with _local(slot) as (dealer, parties, stocks):
        for inventory in stocks:
            issued = inventory._shares[slot.operation_id]
            packed = issued.pack()
            assert len(packed) == slot.body_bytes
            cursor = 0

            def take(size):
                nonlocal cursor
                start, cursor = cursor, cursor + size
                return memoryview(packed)[start:cursor]

            decoded = _IndexedShare.read(take, slot)
            assert cursor == slot.body_bytes
            inventory._shares[slot.operation_id] = decoded
        shares = dealer.split(values, "denominator", scale=slot.input_scale)
        outputs = await asyncio.gather(*(
            party.lookup_indexed(share, slot) for party, share in zip(parties, shares, strict=True)
        ))
        expected = np.empty(slot.output_shape, dtype=np.int64)
        for head, head_values in enumerate(values[0, ..., 0]):
            for index, (denominator, count) in enumerate(zip(head_values, counts, strict=True)):
                inv = _newton(int(denominator), count, 256, 65536)
                levels = [exp * inv // 256 for exp in range(252, 259)]
                expected[0, head, index] = [levels[0], *(b - a for a, b in pairwise(levels))]
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(p.runtime.stats.opened_elements == slot.elements and p.peer.stats.sent_frames == 1
                   and p.preprocessing.remaining == 0 for p in parties)

    first_column, *rest = slot.additional_columns
    row, *other_rows = first_column
    changed_row = replace(row, values=(row.values[0] + 1, *row.values[1:]))
    changed = replace(slot, additional_columns=((changed_row, *other_rows), *rest))
    async with _local(slot) as (dealer, parties, _):
        share, _ = dealer.split(values, "denominator", scale=slot.input_scale)
        with pytest.raises(SharedMPCError, match="differs from admission"):
            await parties[0].lookup_indexed(share, changed)
        assert parties[0].peer.stats.sent_frames == 0 and parties[0].preprocessing.remaining == 0


def test_vector_dense_singleton_columns_are_independently_shared():
    slot = IntervalIndexedLookup(
        "vector", (1, 1, 1, 1), 16, 64, (IndexedTableRow(10, (8,)),),
        additional_columns=((IndexedTableRow(10, (-12,)),),),
    )
    first, second = _issue_shares(slot, "dense-vector")
    zero = np.zeros(slot.shape, dtype=np.uint64)
    result = first.evaluate(slot, 0, zero) + second.evaluate(slot, 1, zero)
    np.testing.assert_array_equal(result.view(np.int64), [[[[8, -12]]]])
    assert len(first.pack()) == len(second.pack()) == slot.body_bytes == 24


def test_probability_refuses_an_alphabet_outside_the_admitted_denominator():
    reciprocal = build_indexed_reciprocal(
        operation_id="inverse", batch=2, heads=2, query_tokens=2, key_tokens=4,
        scale=256, probability_scale=65536, offset_min=-4, offset_max=2, exponential_bound=258,
        reuse_attention=True,
    )
    with pytest.raises(SharedMPCError, match="exceeds the admitted denominator range"):
        IndexedProbability.from_reciprocal(
            reciprocal, alphabet=(252, 259), prefix="attention", positions=PrefixAttentionRows(4),
        )


@pytest.mark.asyncio
async def test_score_and_threshold_outputs_use_same_masked_frame_and_keep_padding_zero():
    slot = ScoreFloorFusion(
        "score", (1, 2, 3, 4), 256, 181, 1058, reuse_rows=True, selector_outputs=True,
    )
    dealer, inventories, parties = stock(slot)
    raw = np.resize([-1058, -256, 0, 512, 768, 1058], slot.shape)
    raw[..., 0, -1] = -(1 << 63)
    shares = ReferenceDealer(dealer.session_id).split(raw, "qk", scale=256)
    try:
        answers = await asyncio.gather(*(
            party.evaluate_with_selectors(slot, value) for party, value in zip(parties, shares, strict=True)
        ))
        scores, indicators = zip(*answers, strict=True)
        expected = 256 + (raw // 256) * 181 // 256
        expected[..., 0, -1] = 0
        np.testing.assert_array_equal(reconstruct(*scores).view(np.int64), expected)
        thresholds = np.arange(253, 259)
        assert slot.score_alphabet == (252, *thresholds)
        np.testing.assert_array_equal(reconstruct(*indicators), expected[..., None] >= thresholds)
        assert all(s.scale == 1 and not s.values[..., 0, -1, :].any() for s in indicators)
        assert all(p.peer.stats.sent_frames == 1 for p in parties)
        assert all(stock.remaining == 0 for stock in inventories)
        with pytest.raises(SharedMPCError, match="consumed"):
            await parties[0].evaluate_with_selectors(slot, shares[0])
    finally:
        for party in parties:
            await party.peer.close()


@pytest.mark.parametrize(("decisions", "encoding"), [(48, "interval"), (48, "boolean_feedback"),
                                                        (64, "boolean_feedback")])
def test_schedule_removes_only_second_layer_probability_truncation(decisions, encoding):
    baseline, _ = graph_scale_fixture(width=4, decisions=decisions)
    baseline = integrated_graph_scale_plan(combined_graph_scale_plan(baseline))
    first, second = baseline.feedback.layers
    variant = replace(baseline, feedback=replace(baseline.feedback, layers=(
        first, replace(second, attention=replace(second.attention, probability_method="indexed_vector",
                                                 score_fusion_encoding=encoding)),
    )))
    lookups = []
    stages = variant.schedule(lookup_stages=lookups)
    assert all(any(name.startswith("layer0.") and "probability_truncate" in name for name, *_ in floors)
               for floors, _ in stages)
    assert not any(name.startswith("layer1.") and "probability_truncate" in name
                   for floors, _ in stages for name, *_ in floors)
    for index, ((_, products), step) in enumerate(zip(stages, lookups, strict=True), start=1):
        key_tokens = index * 2
        prefix = f"layer1.{key_tokens}.attention"
        assert products[f"{prefix}.probability_select"] == (1, 2, key_tokens * 3 - 1, 6)
        lookup, = (slot for slot in step if slot.operation_id == f"{prefix}.probability_indexed")
        assert lookup.output_shape == (1, 2, 3, 7)
        score, = (slot for slot in step if slot.operation_id == f"{prefix}.score_fusion")
        assert score.selector_outputs
        expected_encoding = "boolean_selectors" if encoding == "boolean_feedback" and key_tokens > 2 else "interval"
        assert score.encoding == expected_encoding
