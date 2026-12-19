import asyncio
import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_arity_probe import _response_fixture
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_adaptive import AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_vocabulary_arity import MixedArityVocabularyPlan, mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import interval_vocabulary_plan
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_vocabulary_single import _graph_digest
from test_shared_wide_truncation import _parties


def _transform(plan):
    plan = mixed_arity_vocabulary_plan(
        plan, (2, 2, 8, 8), split_selector_levels=2, split_level_indices=(0, 2),
        packed_split_two_exchange=True, indexed_ranks=True, affine_moves=True,
    )
    return capacity_vocabulary_plan(plan, compact_splits=True)


def _fast_decoder(*, packed_values):
    return capacity_vocabulary_plan(
        interval_vocabulary_plan(_response_fixture()), indexed_probability=True,
        packed_values=packed_values, norm_tail_sites=("both", "none"),
    )


def _prepare(schedule, lookup_stages, digest, split, *, target=None):
    stages = []
    for floors, products in schedule:
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, products, carries))
    lookups = CycleLookups.bind(digest, lookup_stages, stages)
    wide_steps = [(slots, products) for slots, products, _ in stages]
    allocation = GlobalFloorSchedule.from_wide_steps(
        wide_steps, lookups=lookups, wide_arithmetic=True,
        packed_split_operations=split, packed_split_two_exchange=True,
    )
    elements, keys, body = lookups.residual
    with adaptive_comparison_policy(AdaptiveComparisonPolicy(step_exchange_target=target), global_schedule=allocation):
        prepared = prepare_wide_steps(
            uuid4().hex, lookups.graph_digest, wide_steps, opened_element_budget=elements,
            max_key_bytes_per_party=keys, max_material_body_bytes_per_party=body, wide_arithmetic=True,
            adaptive_comparisons=True, pack_short_controls=True, pack_wide_controls=True, for_delivery=True,
            packed_split_operations=split, packed_split_two_exchange=True,
        )
    packets = packetize_wide_preparation(prepared, lookups=lookups)
    count = sum(map(len, lookup_stages))
    rounds = prepared.dependent_duplex_rounds + sum(slot.exchanges for stage in lookup_stages for slot in stage)
    try:
        for role, packet in enumerate(packets):
            packet.stage(prepared.admission.session_id, role)
            packet.prepare_offline()
        prepared = replace(
            prepared, inventories=tuple(packet.take_inventory() for packet in packets),
            inventory_entries_per_party=prepared.inventory_entries_per_party + count, dependent_duplex_rounds=rounds,
        )
    finally:
        for packet in packets:
            packet.cancel()
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    return prepared, parties, lookups


def test_sparse_arity_admission_and_fast50_tradeoff():
    fast = _fast_decoder(packed_values=False)
    plan = _transform(fast)
    np.testing.assert_array_equal(plan.head_weight, fast.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, fast.vocabulary.embeddings)
    assert plan.graph_fingerprint() != fast.graph_fingerprint()
    assert plan.vocabulary.split_comparison_bound == 15_288
    assert plan.packed_split_operations() == frozenset(
        f"vocabulary.{stop}.{level}.compare" for stop in range(1, 17) for level in (0, 2)
    )
    continued, final = plan._selector(1), plan._selector(plan.decisions)
    floors, moves = continued.schedule("vocabulary.1")
    assert [bits for _, _, bits in floors] == [14, 16, 14, 16]
    assert moves["vocabulary.1.3.move"] == (1, 248)
    assert final.schedule("vocabulary.16")[1]["vocabulary.16.3.move"] == (1, 119)
    assert [slot.shape for slot in continued.winner_move_lookup_slots("vocabulary.1")] == [
        (1, 1, 56, 1), (1, 1, 7, 1),
    ]
    for indices in ((0,), (0, 0), (2, 0), (0, 4), (False, 2)):
        with pytest.raises(SharedMPCError, match="split stages"):
            replace(continued, split_level_indices=indices)
    with pytest.raises(SharedMPCError, match="does not cover"):
        replace(plan, vocabulary=replace(plan.vocabulary, split_comparison_bound=15_287))

    ordinary = quote_vocabulary_graph_scale(plan)
    assert ordinary["binding"] == ["key_bytes"]
    assert ordinary["minimum_key"]["total"]["key_bytes"] == 2_098_027

    plan = _transform(_fast_decoder(packed_values=True))
    assert quote_vocabulary_graph_scale(plan, step_exchange_target=48)["binding"] == ["fixed_exchanges"]
    quoted = quote_vocabulary_graph_scale(plan, step_exchange_target=57)
    assert quoted["binding"] == []
    allocated = quoted["allocated"]
    assert max(allocated["exchanges_by_step"]) == 57
    selector = [cost for name, cost in allocated["by_operation"].items() if name.startswith("vocabulary.")]
    assert tuple(sum(cost[key] for cost in selector) for key in (
        "exchanges", "key_bytes", "floor_elements", "body_bytes",
    )) == (12 * 16, 1_211_648, 8_112, 1_897_576)


@pytest.mark.asyncio
@pytest.mark.parametrize("winning_rows", [(0, 255), (39, 63, 253), (255,)])
async def test_sparse_arity_signed_extrema_preserve_roster_ties_and_projected_rows(winning_rows):
    rows = np.arange(256 * 16, dtype=np.int64).reshape(256, 16)
    rows[winning_rows[0], :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    projection = np.concatenate((rows, -rows, rows[:, ::-1]), axis=1)
    original_ids = tuple(i // 2 for i in range(256))
    plan = MixedArityVocabularyPlan(
        rows, 8191, 256, algorithm="radix_fss", projected_embeddings=projection, single_opening=True,
        original_ids=original_ids, original_count=128, arities=(2, 2, 8, 8), split_selector_levels=2,
        split_level_indices=(0, 2), split_comparison_bound=16_382, packed_split_two_exchange=True,
        indexed_ranks=True, affine_moves=True,
    )
    operation = "vocabulary.1"
    prepared, parties, _ = _prepare(
        [plan.schedule(operation)], [plan.winner_move_lookup_slots(operation)], _graph_digest(plan),
        frozenset({f"{operation}.0.compare", f"{operation}.2.compare"}),
    )
    logits = np.full((1, 256), -plan.logit_bound, dtype=np.int64)
    logits[0, list(winning_rows)] = plan.logit_bound
    shares = prepared.dealer.split(logits, "logits")
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(plan.select(party, share, operation))
                     for party, share in zip(parties, shares, strict=True)]
        left, right = (task.result() for task in tasks)
        winner = winning_rows[0]
        assert (left.token.value + right.token.value) % (1 << 64) == original_ids[winner]
        for actual, expected in (
            (reconstruct(left.embedding, right.embedding), rows),
            (reconstruct(left.projected_embedding, right.projected_embedding), projection),
        ):
            np.testing.assert_array_equal(actual.view(np.int64), expected[None, winner:winner + 1])
        assert all(party.peer.stats.sent_frames == party.peer.stats.received_frames == 12 for party in parties)
        assert all(party.preprocessing.remaining == 0 for party in parties)
        with pytest.raises(SharedMPCError):
            await plan.select(parties[0], shares[0], operation)
        assert parties[0].peer.stats.sent_frames == 12
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
async def test_sparse_arity_full_feedback_matches_original_token_embedding_and_kv():
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = _transform(_fast_decoder(packed_values=True))
    expected = tuple(_feedback_oracle(original, prompt))
    lookup_stages = []
    schedules = plan.schedule(lookups=lookup_stages)
    prepared, parties, lookups = _prepare(
        schedules, lookup_stages, hashlib.sha256(plan.graph().encode()).hexdigest(),
        plan.packed_split_operations(), target=57,
    )
    execution = _VocabularyFeedbackExecution(plan, expected)
    try:
        assert lookups.graph_digest == plan.graph_fingerprint()
        quoted = quote_vocabulary_graph_scale(plan, step_exchange_target=57)["allocated"]
        admission = prepared.admission
        assert admission.per_party_key_bytes + lookups.key_bytes == quoted["total"]["key_bytes"]
        assert admission.per_party_material_body_bytes + lookups.body_bytes == quoted["total"]["body_bytes"]
        inputs = prepared.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index, rounds in enumerate(quoted["exchanges_by_step"]):
            before = tuple(party.peer.stats.sent_frames for party in parties)
            tokens = await execution.execute(parties, index, inputs)
            execution.verify(index, tokens)
            assert tuple(party.peer.stats.sent_frames - start for party, start in zip(parties, before)) == (rounds,) * 2
            inputs = (None, None)
        assert all(party.preprocessing.remaining == 0 for party in parties)
    finally:
        execution.cancel()
        for party in parties:
            await party.close()
