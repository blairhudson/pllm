import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_layer_probe import _oracle
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle, vocabulary_fixture
from pllm.runtime.shared_adaptive import ADAPTIVE_KEY_LIMIT, AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_indexed import IndexedLookup, IndexedPartyInventory, issue_indexed_slot
from pllm.runtime.shared_mpc import reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_output import SharedOutputHeadParty
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan
from pllm.runtime.shared_wide import prepare_wide_steps

from test_shared_wide_truncation import _parties


def _fixture():
    plan, prompt = vocabulary_fixture(256, decisions=16, single_opening=True)
    return replace(plan, precompute_embeddings=True), prompt


def _bind(plan):
    lookups = []
    schedules = plan.schedule(lookups=lookups)
    stages = []
    for floors, products in schedules:
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, products, carries))
    base = hashlib.sha256(plan.graph().encode()).hexdigest()
    return schedules, stages, CycleLookups.bind(base, lookups, stages)


def test_fused_decoder_schedule_binds_typed_lookups_and_preserves_embedding_precompute():
    baseline, _ = _fixture()
    plan = fused_vocabulary_plan(baseline)
    legacy_lookups = []
    assert baseline.schedule(lookups=legacy_lookups) == baseline.schedule()
    assert not any(legacy_lookups)
    assert baseline.graph_fingerprint() == hashlib.sha256(baseline.graph().encode()).hexdigest()
    assert plan.vocabulary is baseline.vocabulary
    np.testing.assert_array_equal(plan._continued_selection.projected_embeddings,
                                  baseline._continued_selection.projected_embeddings)

    schedules, _, lookups = _bind(plan)
    assert schedules == plan.schedule()
    assert lookups.graph_digest == plan.graph_fingerprint() != baseline.graph_fingerprint()
    assert all(isinstance(slot, IndexedLookup) for stage in lookups.stages for slot in stage)
    assert not any(plan.comparison_schedule())
    for position, ((floors, products), stage) in enumerate(zip(schedules, lookups.stages, strict=True)):
        attention = tuple(name for name, _, _ in floors if name.startswith("layer0."))
        layer0_lookups = tuple(slot.operation_id for slot in stage if slot.operation_id.startswith("layer0."))
        assert any(".qkv." in name for name in attention) == (position == 0)
        assert any(".pre." in name for name in layer0_lookups) == (position == 0)
        decoder_floors = sum(name.startswith("layer") for name, _, _ in floors)
        decoder_products = sum(name.startswith("layer") for name in products)
        assert decoder_floors + decoder_products + sum(slot.exchanges for slot in stage) == (
            49 if position == 0 else 43
        )


@pytest.mark.asyncio
async def test_fused_decoder_exact_logits_tokens_embeddings_and_kv(monkeypatch):
    baseline, prompt = _fixture()
    plan = fused_vocabulary_plan(baseline)
    _, stages, lookups = _bind(plan)
    wide_stages = [(floors, products) for floors, products, _ in stages]
    global_schedule = GlobalFloorSchedule.from_wide_steps(wide_stages, lookups=lookups, wide_arithmetic=True)
    opened, keys, body = lookups.residual
    with adaptive_comparison_policy(AdaptiveComparisonPolicy(), global_schedule=global_schedule):
        prepared = prepare_wide_steps(
            uuid4().hex, lookups.graph_digest, wide_stages,
            adaptive_comparisons=True, wide_arithmetic=True, pack_short_controls=True, pack_wide_controls=True,
            opened_element_budget=opened, max_key_bytes_per_party=keys, max_material_body_bytes_per_party=body,
        )
    lookup_count = sum(map(len, lookups.stages))
    indexed = tuple(IndexedPartyInventory(prepared.admission, party, lookups.indexed) for party in (0, 1))
    expected = tuple(_feedback_oracle(baseline, prompt))
    execution = _VocabularyFeedbackExecution(plan, expected)
    parties = ()
    shares_by_generation = {}
    frames_at_head = {}
    project = SharedOutputHeadParty.project

    def capture(head, hidden, generation_id, *, signed_bound):
        logits = project(head, hidden, generation_id, signed_bound=signed_bound)
        shares_by_generation.setdefault(generation_id, []).append(logits)
        frames_at_head[generation_id, head.runtime.party] = parties[head.runtime.party].peer.stats.sent_frames
        return logits

    monkeypatch.setattr(SharedOutputHeadParty, "project", capture)
    try:
        assert prepared.admission.per_party_key_bytes + lookups.key_bytes <= ADAPTIVE_KEY_LIMIT
        for stage in lookups.stages:
            for slot in stage:
                issue_indexed_slot(slot, indexed)
        for inventory, holder in zip(prepared.inventories, indexed, strict=True):
            holder.seal()
            inventory._bind_indexed(holder)
        parties = _parties(
            replace(prepared, inventory_entries_per_party=prepared.inventory_entries_per_party + lookup_count),
            maximum_operations=prepared.dependent_duplex_rounds + lookup_count,
            elements=16_384, max_payload_bytes=128 << 10,
        )
        inputs = prepared.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        prefix = prompt
        decoder_frames = []
        for position, (_, embedding, _) in enumerate(expected):
            generation = f"vocabulary.{position + 1}"
            before = tuple(party.peer.stats.sent_frames for party in parties)
            tokens = await execution.execute(parties, position, inputs)
            verified = execution.verify(position, tokens)
            assert verified["projected_rows_by_layer"] == (1, position + 1)
            hidden = prefix
            for layer in baseline.layers:
                hidden, _, _ = _oracle(layer, hidden, check_decode=False)
            expected_logits = hidden[:, -1, :] @ baseline.head_weight.astype(np.int64).T
            actual = reconstruct(*shares_by_generation.pop(generation)).view(np.int64)
            np.testing.assert_array_equal(actual, expected_logits)
            left, right = (frames_at_head.pop((generation, role)) - sent for role, sent in enumerate(before))
            assert left == right
            decoder_frames.append(left)
            expected_frames = prepared.steps[position].rounds + sum(slot.exchanges for slot in lookups.stages[position])
            assert all(party.peer.stats.sent_frames - sent == expected_frames
                       for party, sent in zip(parties, before, strict=True))
            prefix = np.concatenate((prefix, embedding), axis=1)
            inputs = None, None
        assert max(decoder_frames[1:]) <= 50
        assert all(inventory.remaining == 0 for inventory in prepared.inventories)
    finally:
        execution.cancel()
        for inventory in (*prepared.inventories, *indexed):
            inventory.cancel()
        for party in parties:
            await party.close()
