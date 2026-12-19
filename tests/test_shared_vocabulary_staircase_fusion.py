import hashlib
from dataclasses import replace

import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mlp import FOLDED_PRODUCT_LOOKUP
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_fusion import _staircase_tail_row
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder_fusion import transform
from pllm.runtime.shared_vocabulary_long import prefix_bound_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

from test_shared_wide_truncation import _parties


def _compressed_response(decisions):
    original, _ = vocabulary_graph_scale_fixture(width=16, decisions=decisions, candidates=256, single_opening=True)
    plan = fused_vocabulary_plan(prefix_bound_vocabulary_plan(original))
    plan = replace(
        plan, precompute_embeddings=True,
        vocabulary=replace(plan.vocabulary, compressed_moves=True, split_selector_levels=8, packed_split_two_exchange=True),
    )
    plan = interval_vocabulary_plan(width_vocabulary_plan(plan, batch_folded_gates=True))
    return capacity_vocabulary_plan(
        plan, compact_splits=True, packed_values=True, indexed_probability=True, boolean_layers=(0, 1), carry_scores=True,
    )


def test_long_response_refuses_64_even_after_score_compression():
    # The intermediate interval-score graph already exceeds its budget at 64.
    # Resize the transformed fixture to price the final carry schedule directly.
    plan = _compressed_response(44)
    extended = replace(plan, decisions=64, layers=tuple(replace(layer, capacity=64) for layer in plan.layers))
    quote = quote_vocabulary_graph_scale(
        boolean_vocabulary_plan(extended, levels=8), dense_split_tables=True, dense_short_tables=True,
    )
    assert quote["status"] == "refused"
    assert set(quote["binding"]) == {"floor_elements", "key_bytes", "body_bytes"}
    total = quote["minimum_key"]["total"]
    assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (24_057, 3_137_612, 10_674_164)


@pytest.mark.parametrize("decisions", (44, 45))
def test_selective_ranked_tail_long_response_boundary(decisions):
    plan = _compressed_response(decisions)
    for indices in ((), (True,), (-1,), (2,), (0, 0)):
        with pytest.raises(SharedMPCError, match="distinct valid decoder indices"):
            transform(plan, norm_layers=indices)
    reduced = transform(plan, norm_layers=(0,))
    assert reduced.layers[1].norm_lookup == plan.layers[1].norm_lookup
    assert reduced.graph_fingerprint() != plan.graph_fingerprint()
    quote = quote_vocabulary_graph_scale(
        boolean_vocabulary_plan(reduced, levels=8), dense_split_tables=True, dense_short_tables=True,
    )
    if decisions == 45:
        assert "floor_elements" in quote["binding"]
        assert quote["minimum_key"]["total"]["floor_elements"] == 16_564
    else:
        assert quote["binding"] == []
        total = quote["allocated"]["total"]
        assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (16_197, 2_096_296, 6_101_792)


@pytest.mark.parametrize("weight", (-240, 0, 224))
def test_staircase_tail_preserves_signed_floors_at_every_sum_code(weight):
    scale, bound = 256, 16
    inverses = (256, 256, 239, 239, 239, 17, 17, -3)
    linear, rank, tail = _staircase_tail_row(scale, bound, inverses, weight)
    for x in range(-bound, bound + 1):
        block = rank.values[x + bound] * len(inverses)
        for index, inverse in enumerate(inverses):
            assert tail.values[block + index] + linear * x == (x * inverse // scale) * weight // scale


@pytest.mark.asyncio
async def test_staircase_and_folded_product_execute_full_vocabulary_feedback():
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = width_vocabulary_plan(
        replace(fused_vocabulary_plan(original), precompute_embeddings=True), batch_folded_gates=True,
    )
    plan = mixed_arity_vocabulary_plan(
        interval_vocabulary_plan(plan), (2, 2, 4, 16),
        split_selector_levels=4, packed_split_two_exchange=True, affine_moves=True,
    )
    plan = capacity_vocabulary_plan(plan, compact_splits=True, indexed_probability=True)
    plan = transform(plan, staircase_tail=True, folded_product=True)
    assert plan.layers[-1].gate_fusion == FOLDED_PRODUCT_LOOKUP
    assert transform(plan, staircase_tail=True, folded_product=True).graph_fingerprint() == plan.graph_fingerprint()

    target = 42
    legacy = quote_vocabulary_graph_scale(plan, step_exchange_target=target)
    assert legacy["binding"] == ["key_bytes"]
    quote = quote_vocabulary_graph_scale(plan, step_exchange_target=target, dense_split_tables=True)
    assert quote["binding"] == []
    assert quote["allocated"]["exchanges_by_step"] == [target] * plan.decisions
    total = quote["allocated"]["total"]
    assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (13_692, 1_665_726, 3_160_734)

    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = _wide_schedule(plan, digest)
    issued, steps = _issue_wide_steps(
        digest, schedule, packed_split_operations=plan.packed_split_operations(),
        packed_split_two_exchange=plan.packed_split_two_exchange, step_exchange_target=target, dense_split_tables=True,
    )
    assert [(step["decoder_exchanges"], step["selector_exchanges"]) for step in steps[1:]] == [(28, 14)] * 15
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
        parties = _parties(
            replace(issued, inventories=tuple(inventories),
                    inventory_entries_per_party=sum(step["inventory_entries"] for step in steps)),
            maximum_operations=total["exchanges"], elements=16_384, max_payload_bytes=128 << 10,
        )
        inputs = issued.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index in range(plan.decisions):
            before = tuple(party.peer.stats.sent_frames for party in parties)
            execution.verify(index, await execution.execute(parties, index, inputs))
            assert tuple(party.peer.stats.sent_frames - start for party, start in zip(parties, before)) == (target, target)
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
