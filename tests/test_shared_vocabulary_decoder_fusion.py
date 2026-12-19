import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_norm_fusion import _ranked_tail_rows, _tail_row
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder_fusion import transform
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

from test_shared_wide_truncation import _parties


@pytest.mark.parametrize("bound", (80, 82, 90, 92))
def test_ranked_tail_preserves_both_floors_for_every_input_and_inverse(bound):
    scale = 256
    low, high = -13, 256
    for weight in (0, 224, 240, 256, -240):
        linear, original = _tail_row(scale, bound, low, high, weight)
        ranks, ranked, stride = _ranked_tail_rows(original, 2 * bound + 1)
        assert len(ranked.values) <= len(original.values)
        for x in range(-bound, bound + 1):
            for inverse in range(low, high + 1):
                index = ranks.values[x + bound] + (inverse - low) * stride
                assert ranked.values[index] + linear * x == (x * inverse // scale) * weight // scale


@pytest.mark.asyncio
async def test_ranked_fast50_full_head_feedback_uses_32_decoder_exchanges():
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    baseline = width_vocabulary_plan(
        replace(fused_vocabulary_plan(original), precompute_embeddings=True), batch_folded_gates=True,
    )
    baseline = mixed_arity_vocabulary_plan(
        interval_vocabulary_plan(baseline), (2, 2, 4, 16), split_selector_levels=4, packed_split_two_exchange=True,
    )
    baseline = capacity_vocabulary_plan(
        baseline, compact_splits=True, indexed_probability=True, norm_tail_sites=("both", "none"),
    )
    plan = transform(baseline)
    assert plan.vocabulary is baseline.vocabulary
    assert plan.graph_fingerprint() != baseline.graph_fingerprint()
    assert transform(plan).graph_fingerprint() == plan.graph_fingerprint()
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)

    baseline_quote = quote_vocabulary_graph_scale(baseline)
    assert baseline_quote["allocated"]["exchanges_by_step"] == [50] * 16
    quote = quote_vocabulary_graph_scale(plan, step_exchange_target=46, continuation_exchange_limit=46)
    assert quote["binding"] == []
    assert quote["allocated"]["exchanges_by_step"] == [46] * 16
    total = quote["allocated"]["total"]
    assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (13_741, 2_071_527, 3_335_327)

    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = _wide_schedule(plan, digest)
    issued, steps = _issue_wide_steps(
        digest, schedule, packed_split_operations=plan.packed_split_operations(),
        packed_split_two_exchange=plan.packed_split_two_exchange, step_exchange_target=46,
    )
    assert all(step["decoder_exchanges"] == 32 and step["selector_exchanges"] == 14 for step in steps)
    for field in ("key_bytes", "body_bytes"):
        assert sum(step["material_per_party"][field] for step in steps) == total[field]

    packets = packetize_wide_preparation(issued, lookups=schedule[1])
    inventories = []
    parties = []
    execution = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(original, prompt)))
    try:
        for party, packet in enumerate(packets):
            packet.stage(issued.admission.session_id, party)
            packet.prepare_offline()
            inventories.append(packet.take_inventory())
        entries = sum(step["inventory_entries"] for step in steps)
        parties = _parties(
            replace(issued, inventories=tuple(inventories), inventory_entries_per_party=entries),
            maximum_operations=total["exchanges"], elements=16_384, max_payload_bytes=128 << 10,
        )
        inputs = issued.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index in range(plan.decisions):
            before = tuple(party.peer.stats.sent_frames for party in parties)
            execution.verify(index, await execution.execute(parties, index, inputs))
            assert tuple(party.peer.stats.sent_frames - start for party, start in zip(parties, before)) == (46, 46)
            inputs = (None, None)
        assert all(inventory.remaining == 0 for inventory in inventories)
    finally:
        execution.cancel()
        for party in parties:
            await party.close()
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
