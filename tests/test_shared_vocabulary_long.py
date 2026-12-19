import asyncio
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle
from pllm.runtime import shared_score_fusion_interval as interval
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_indexed import (
    IndexedLookupSchedule, IndexedTableRow, IntervalIndexedLookup, IntervalOnlyTableRow, _issue_shares,
)
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_long import long_vocabulary_plan, prefix_bound_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from test_shared_score_compression import stock
from test_shared_vocabulary_norm_tail import _execute_local


def _wide_vector():
    rows = (
        IndexedTableRow(-70, tuple((i // 2) % 5 - 2 for i in range(59))),
        IndexedTableRow(90, tuple((i // 3) % 7 for i in range(34))),
        IndexedTableRow(900, (42,)),
    )
    negated = tuple(IndexedTableRow(row.origin, tuple(-value for value in row.values)) for row in rows)
    constant = tuple(IndexedTableRow(row.origin, (1,) * len(row.values)) for row in rows)
    return IntervalIndexedLookup(
        "vector", (2, 3, 3, 1), 1, 1, rows, additional_columns=(rows, negated, constant),
    )


def _verify_vector_outputs(slot, shares):
    mask = np.asarray([row.domain - 1 for row in slot.rows], dtype=np.uint64)[:, None]
    shift = (shares[0].shift + shares[1].shift) & mask
    for opening in range(int(mask.max()) + 1):
        query = np.full(slot.shape, opening, dtype=np.uint64) & mask
        first, second = (share.evaluate(slot, i, query) for i, share in enumerate(shares))
        offset = ((query - shift) & mask)[..., 0]
        for row_i, row in enumerate(slot.rows):
            columns = slot._row_columns(row_i)
            padded = [column.values + (0,) * (row.domain - len(row.values)) for column in columns]
            expected = np.asarray(padded, dtype=np.int64)[:, offset[..., row_i]].transpose(1, 2, 0)
            np.testing.assert_array_equal((first + second)[..., row_i, :].view(np.int64), expected)


def test_prefix_bound_accounts_for_all_rows_lanes_columns_and_cyclic_padding(monkeypatch):
    slot = _wide_vector()
    tighter = replace(slot, prefix_work_bound=True)
    assert tuple(changes is None for changes in tighter._changes) == (False, False, True)
    assert tighter.key_bytes == slot.key_bytes
    assert tighter.body_bytes == slot.body_bytes
    assert tighter.fingerprint == slot.fingerprint
    assert tighter.evaluate_hmacs == 5_958 < slot.evaluate_hmacs
    repeated = (tuple(replace(tighter, operation_id=f"repeat{i}") for i in range(1_343)),)
    assert sum(row.evaluate_hmacs for row in repeated[0]) > 8_000_000
    with pytest.raises(SharedMPCError, match="aggregate evaluation work"):
        IndexedLookupSchedule("0" * 64, repeated)
    current = IndexedLookupSchedule("0" * 64, ((tighter,),))
    legacy = IndexedLookupSchedule("0" * 64, ((slot,),))
    assert current.graph_digest != legacy.graph_digest
    forced_row = IntervalOnlyTableRow(0, tuple(range(127)))
    forced = IntervalIndexedLookup("forced", (2, 3, 1, 1), 1, 1, (forced_row,))
    assert replace(forced, prefix_work_bound=True).evaluate_hmacs == forced.evaluate_hmacs

    shares = _issue_shares(tighter, "local")
    counts = defaultdict(int)
    stretch, leaf = interval._stretch, interval._ring_leaf

    def count_stretch(seed):
        counts["stretch"] += 2
        return stretch(seed)

    def count_leaf(seed, ring):
        counts["leaf"] += 1
        return leaf(seed, ring)

    monkeypatch.setattr(interval, "_stretch", count_stretch)
    monkeypatch.setattr(interval, "_ring_leaf", count_leaf)
    evaluate = type(shares[0]).evaluate

    def checked_evaluate(share, slot, party, queries):
        counts.clear()
        result = evaluate(share, slot, party, queries)
        assert 0 < sum(counts.values()) <= slot.evaluate_hmacs
        return result

    monkeypatch.setattr(type(shares[0]), "evaluate", checked_evaluate)
    _verify_vector_outputs(tighter, shares)


def test_native_prefix_bound_preserves_reference_outputs_when_installed():
    try:
        native = NativeScoreExecutor(threads=1)
    except SharedMPCError:
        pytest.skip("native score executor unavailable")
    slot = replace(_wide_vector(), prefix_work_bound=True)
    with native.activate():
        _verify_vector_outputs(slot, _issue_shares(slot, "native"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("scale", "coefficient", "raw_bound"), [
    (8, 3, 1), (64, 45, 260), (256, 90, 3200), (256, 90, 4232),
])
async def test_paired_score_conversion_preserves_all_certified_raw_values(scale, coefficient, raw_bound):
    values = np.arange(-raw_bound, raw_bound + 1, dtype=np.int64)
    lanes = min(1_024, values.size)
    padded = np.pad(values, (0, (-values.size) % lanes), mode="edge").reshape(-1, 1, 1, 1, lanes)
    slots = tuple(
        ScoreFloorFusion(f"score{i}", raw.shape, scale, coefficient, raw_bound,
                         encoding="boolean_paired_selectors", selector_outputs=True)
        for i, raw in enumerate(padded)
    )
    # Independent small sessions also keep the session opening and material caps in force.
    for slot, raw in zip(slots, padded, strict=True):
        await _verify_paired_slot(slot, raw)


async def _verify_paired_slot(slot, raw):
    legacy = replace(slot, encoding="boolean_selectors")
    assert slot.fingerprint != legacy.fingerprint
    assert slot.key_bytes <= legacy.key_bytes
    assert slot.boolean_opening_bits <= legacy.boolean_opening_bits
    assert slot.opened_elements == legacy.opened_elements
    dealer, inventories, parties = stock(slot)
    shares = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=slot.scale)
    try:
        answers = await asyncio.gather(*(p.evaluate_with_selectors(slot, v) for p, v in zip(parties, shares, strict=True)))
        outputs, indicators = zip(*answers, strict=True)
        expected = slot.scale + (raw // slot.scale) * slot.coefficient // slot.scale
        np.testing.assert_array_equal(reconstruct(*outputs), expected)
        np.testing.assert_array_equal(reconstruct(*indicators), expected[..., None] >= slot.score_alphabet[1:])
        assert all(inv.ready_bytes == (0, 0) and inv.consumed_bytes == (slot.key_bytes, slot.body_bytes)
                   for inv in inventories)
        assert all(p.peer.stats.sent_frames == slot.exchanges for p in parties)
    finally:
        await asyncio.gather(*(p.peer.close() for p in parties))


def _long_plans():
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=32, candidates=256, single_opening=True)
    fused = replace(fused_vocabulary_plan(prefix_bound_vocabulary_plan(original)), precompute_embeddings=True)
    plan = interval_vocabulary_plan(width_vocabulary_plan(fused, batch_folded_gates=True))
    plan = replace(plan, vocabulary=replace(plan.vocabulary, split_selector_levels=8, packed_split_two_exchange=True))
    plan = capacity_vocabulary_plan(plan, compact_splits=True)
    return original, long_vocabulary_plan(plan), prompt


def test_long_full_vocabulary_quote_uses_unchanged_caps():
    original, paired, _ = _long_plans()
    plan = boolean_vocabulary_plan(paired, levels=2)
    assert plan.decisions == 32 and plan.vocabulary.candidates == 256
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)
    assert quote_vocabulary_graph_scale(boolean_vocabulary_plan(paired, levels=1))["binding"] == ["floor_elements"]
    quote = quote_vocabulary_graph_scale(plan)
    assert quote["status"] == "quoted"
    assert quote["allocated"]["total"]["floor_elements"] == 16_181
    assert all(quote["allocated"]["total"][name] <= limit for name, limit in quote["limits"].items())


@pytest.mark.asyncio
async def test_long_full_vocabulary_matches_original_in_local_sdk_execution():
    original, paired, prompt = _long_plans()
    plan = boolean_vocabulary_plan(paired, levels=2)
    _, _, _ = await _execute_local(plan, prompt, tuple(_feedback_oracle(original, prompt)))
