"""Full width-16, 2,048-row exact vocabulary capacity on local peers."""

import asyncio
import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime import shared_wide
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import SessionStatus
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_domains import compile_vocabulary_domains
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

from test_shared_vocabulary_boolean import _deliver, _expand
from test_shared_vocabulary_single import _OPERATION, _plan
from test_shared_wide_truncation import _parties


def test_difference_domains_include_extreme_rows_across_full_head():
    head = np.zeros((2048, 16), dtype=np.int8)
    head[0] = -128
    head[-1] = 127
    domains = compile_vocabulary_domains(head, hidden_bound=2)
    assert tuple(map(len, domains.levels)) == (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
    assert domains.levels[0] == (4096, *([1] * 1022), 4064)
    assert domains.levels[-1] == (8160,)
    with pytest.raises(SharedMPCError, match="4–2048"):
        compile_vocabulary_domains(np.tile(head, (2, 1)), hidden_bound=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("winners", [(1019, 1020, 2047), (2047,)])
async def test_compressed_2048_row_selector_keeps_first_tie_and_consumes_material_once(winners):
    winner = winners[0]
    embeddings = _plan(2048).embeddings
    plan = _plan(
        2048, projected_embeddings=-embeddings, compressed_moves=True, split_selector_levels=11,
        packed_split_two_exchange=True, boolean_selector_levels=2,
    )
    scores = np.full((1, plan.candidates), -plan.logit_bound, dtype=np.int64)
    scores[0, list(winners)] = plan.logit_bound
    floors, products = plan.schedule(_OPERATION)
    prepared = _deliver(
        floors, products, plan.boolean_comparison_slots(_OPERATION),
        split=frozenset(name for name, _, _ in floors),
    )
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    try:
        shares = prepared.dealer.split(scores, "scores")
        left, right = await asyncio.gather(
            *(plan.select(party, share, _OPERATION) for party, share in zip(parties, shares, strict=True))
        )
        peer = parties[0].peer.state
        token = reconstruct_token(
            left.token, right.token, vocabulary_size=plan.candidates,
            expected_commitment_digest=bytes.fromhex(peer.commitment.digest), expected_channel_id=peer.channel_id,
            expected_generation_id=_OPERATION, consumed_generation_ids=set(),
        )
        assert token == winner
        expected = embeddings[None, winner:winner + 1]
        np.testing.assert_array_equal(reconstruct(left.embedding, right.embedding).view(np.int64), expected)
        np.testing.assert_array_equal(
            reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64), -expected,
        )
        for party, share in zip(parties, shares, strict=True):
            assert party.preprocessing.remaining == 0
            with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                await plan.select(party, share, _OPERATION)
            assert party.peer.stats.sent_frames == prepared.dependent_duplex_rounds
            assert party.peer.state.status is SessionStatus.ABORTED
    finally:
        await asyncio.gather(*(party.close() for party in parties))


@pytest.mark.asyncio
async def test_full_2048_by_16_stock_matches_integer_oracle_and_admission(monkeypatch):
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=2048, single_opening=True)
    vocabulary = replace(
        original.vocabulary, compressed_moves=True, split_selector_levels=11, packed_split_two_exchange=True,
    )
    fused = replace(fused_vocabulary_plan(original), vocabulary=vocabulary, precompute_embeddings=True)
    compact = capacity_vocabulary_plan(
        interval_vocabulary_plan(width_vocabulary_plan(fused, batch_folded_gates=True)),
        compact_splits=True, packed_values=True, indexed_probability=True, boolean_layers=(0,),
    )
    insufficient = boolean_vocabulary_plan(compact, levels=1)
    refused = quote_vocabulary_graph_scale(insufficient)
    assert refused["binding"] == ["floor_elements", "key_bytes"]
    assert refused["minimum_key"]["total"]["floor_elements"] == 22_965

    def unexpected_issue(*args, **kwargs):
        pytest.fail("over-budget vocabulary reached material issue")

    digest = hashlib.sha256(insufficient.graph().encode()).hexdigest()
    with monkeypatch.context() as guard:
        guard.setattr(shared_wide, "_issue_step", unexpected_issue)
        with pytest.raises(SharedMPCError, match="aggregate opening budget exceeded"):
            _issue_wide_steps(
                digest, _wide_schedule(insufficient, digest),
                packed_split_operations=insufficient.packed_split_operations(), packed_split_two_exchange=True,
            )

    plan = boolean_vocabulary_plan(compact, levels=2)
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)
    assert plan.vocabulary.split_comparison_bound == 15_456
    assert plan.vocabulary.original_ids is None and plan.vocabulary.original_count is None
    quote = quote_vocabulary_graph_scale(plan)
    assert quote["status"] == "quoted"
    total = quote["allocated"]["total"]
    assert total["floor_elements"] == 14_773
    assert total["key_bytes"] <= 2 << 20
    assert total["body_bytes"] <= 8 << 20
    assert quote["maximum_ring_opening_payload_bytes"] <= 128 << 10
    assert quote["maximum_ring_opening_elements"] <= 16_384

    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = _wide_schedule(plan, digest)
    comparisons = schedule[1].boolean.slots
    assert [slot.shape for slot in comparisons] == [(1024, 1), (512, 1)] * 16
    lanes = 16 * (1024 + 512)
    assert sum(slot.conversion_bits for slot in comparisons) == lanes
    assert sum(slot.and_gates for slot in comparisons) == lanes * 39
    issued, steps = _issue_wide_steps(
        digest, schedule, packed_split_operations=plan.packed_split_operations(), packed_split_two_exchange=True,
    )
    assert issued.admission.graph_digest == plan.graph_fingerprint()
    assert [step["dependent_duplex_rounds"] for step in steps] == quote["allocated"]["exchanges_by_step"]
    for step_field, quote_field in (("masks", "floor_elements"), ("key_bytes", "key_bytes"), ("body_bytes", "body_bytes")):
        assert sum(step["material_per_party"][step_field] for step in steps) == total[quote_field]

    expected = tuple(_feedback_oracle(original, prompt))
    prepared = _expand(issued, schedule[1])
    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    execution = _VocabularyFeedbackExecution(plan, expected)
    try:
        prompt_shares = prepared.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index, step in enumerate(steps):
            inputs = prompt_shares if index == 0 else (None, None)
            before = [(party.peer.stats.sent_frames, party.runtime.stats.opened_elements) for party in parties]
            execution.verify(index, await execution.execute(parties, index, inputs))
            material = step["material_per_party"]
            ring_words = material["masks"] + 2 * (material["core_triples"] + material["carry_triples"])
            for party, (frames, words) in zip(parties, before, strict=True):
                assert party.peer.stats.sent_frames - frames == step["dependent_duplex_rounds"]
                assert party.runtime.stats.opened_elements - words == ring_words
        assert len(execution.consumed) == plan.decisions
        for party in parties:
            assert party.preprocessing.remaining == 0
            assert party.peer.stats.sent_frames == total["exchanges"]
            assert party.runtime.stats.opened_elements == total["ring_words"]
        await asyncio.gather(*(party.peer.close() for party in parties))
        assert all(party.peer.state.status is SessionStatus.CLOSED for party in parties)
    finally:
        execution.cancel()
        await asyncio.gather(*(party.close() for party in parties))
