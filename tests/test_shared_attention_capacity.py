"""Opt-in serial attention capacity, admission, and exact integer parity."""

import asyncio
import hashlib
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_score_fusion_probe import _peers
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_packets, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_attention_capacity import key_reduced_vocabulary_plan
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_score_fusion import ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import WideComputeParty


def _plans(decisions, *, candidates=256, mixed=False):
    original, prompt = vocabulary_graph_scale_fixture(
        width=16, decisions=decisions, candidates=candidates, single_opening=True,
    )
    fused = replace(fused_vocabulary_plan(original), precompute_embeddings=True)
    plan = interval_vocabulary_plan(width_vocabulary_plan(fused, batch_folded_gates=True))
    if mixed:
        plan = mixed_arity_vocabulary_plan(
            plan, (2, 2, 2, 4, 8), split_selector_levels=5, packed_split_two_exchange=True,
        )
    return original, plan, prompt


def test_attention_quotes_keep_full_head_and_admit_24_decisions():
    _, sixteen, _ = _plans(16, mixed=True)
    reduced = key_reduced_vocabulary_plan(sixteen)
    assert reduced.graph_fingerprint() != sixteen.graph_fingerprint()
    assert reduced.vocabulary is sixteen.vocabulary
    np.testing.assert_array_equal(reduced.head_weight, sixteen.head_weight)
    assert reduced.head_weight.shape == (256, 16)
    old = quote_vocabulary_graph_scale(sixteen)
    new = quote_vocabulary_graph_scale(reduced)
    assert old["status"] == new["status"] == "quoted"
    baseline = old["allocated"]
    peak = max(baseline["exchanges_by_step"][1:])
    trial = quote_vocabulary_graph_scale(key_reduced_vocabulary_plan(sixteen, boolean_layers=()),
                                        continuation_exchange_limit=peak)
    assert trial["continuation_limit"]["binding"] == []
    selector = sum(cost["key_bytes"] for name, cost in baseline["by_operation"].items()
                   if name.startswith("vocabulary."))
    original_keys = baseline["total"]["key_bytes"] - selector
    reduced_keys = trial["continuation_limit"]["minimum_key_total"]["key_bytes"] - selector
    assert reduced_keys * 4 <= original_keys * 3

    _, twenty_four, _ = _plans(24)
    twenty_four = replace(twenty_four, vocabulary=replace(
        twenty_four.vocabulary, split_selector_levels=8, packed_split_two_exchange=True,
    ))
    baseline_quote = quote_vocabulary_graph_scale(twenty_four)
    capacity_quote = quote_vocabulary_graph_scale(key_reduced_vocabulary_plan(twenty_four, boolean_layers=(0,)))
    assert baseline_quote["status"] == "refused"
    assert capacity_quote["status"] == "quoted"
    assert baseline_quote["minimum_key"]["total"]["floor_elements"] > 16_384
    assert capacity_quote["minimum_key"]["total"]["floor_elements"] <= 16_384
    assert capacity_quote["allocated"]["total"]["key_bytes"] <= 2 << 20


def test_single_decision_needs_no_packed_value_inventory():
    _, baseline, _ = _plans(1, candidates=32)
    plan = key_reduced_vocabulary_plan(baseline)
    assert not plan.packed_split_operations()
    assert not plan.packed_split_two_exchange
    assert quote_vocabulary_graph_scale(plan)["status"] == "quoted"


@pytest.mark.asyncio
async def test_boolean_score_selectors_cover_signed_uint16_cycle_boundaries():
    scale, coefficient, bound = 512, 128, 32_767
    boundaries = np.arange(-63, 64, dtype=np.int64) * scale
    raw = np.concatenate(([-bound, bound], boundaries - 1, boundaries, boundaries + 1)).reshape(1, 1, 1, -1)
    slot = ScoreFloorFusion(
        "score", raw.shape, scale, coefficient, bound, encoding="boolean_selectors", selector_outputs=True,
    )
    assert slot.bits == 16
    with pytest.raises(SharedMPCError, match="cyclic domain limit"):
        replace(slot, raw_bound=bound + 1)
    with pytest.raises(SharedMPCError, match="point or bit-conversion limit"):
        replace(slot, encoding="packed_point")
    with pytest.raises(SharedMPCError, match="bit-conversion limit"):
        replace(slot, shape=(1, 1, 1, 1024))
    schedule = ScoreFusionSchedule("0" * 64, ((slot,),))
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    peers = _peers(dealer.session_id, dealer.graph_digest, dealer.schedule_digest, slot.exchanges)
    inventories = dealer.issue()
    try:
        parties = tuple(
            ScoreFusionParty(PartyRuntime(dealer.session_id, role), peer, inventory, max_opening_elements=16_384)
            for role, (peer, inventory) in enumerate(zip(peers, inventories, strict=True))
        )
        shares = ReferenceDealer(dealer.session_id).split(raw, "raw", scale=scale)
        results = await asyncio.gather(*(party.evaluate_with_selectors(slot, share)
                                         for party, share in zip(parties, shares, strict=True)))
        scores, selectors = zip(*results, strict=True)
        expected = scale + (raw // scale) * coefficient // scale
        np.testing.assert_array_equal(reconstruct(*scores), expected)
        np.testing.assert_array_equal(reconstruct(*selectors), expected[..., None] >= slot.score_alphabet[1:])
        assert all(inventory.ready_bytes == (0, 0) for inventory in inventories)
    finally:
        await asyncio.gather(*(peer.close() for peer in peers))


@pytest.mark.asyncio
@pytest.mark.parametrize("bind_packed_values", [False, True])
async def test_delivered_attention_plan_oracle_and_preflight(bind_packed_values):
    original, baseline, prompt = _plans(5, candidates=32)
    plan = key_reduced_vocabulary_plan(baseline, boolean_layers=(0,))
    packed = plan.packed_split_operations()
    assert plan.packed_split_two_exchange
    assert len(packed) == 8
    assert "layer0.1.attention.value_truncate" not in packed
    base_digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    admission, packets, steps = _issue_wide_packets(
        base_digest, _wide_schedule(plan, base_digest),
        packed_split_operations=packed if bind_packed_values else frozenset(), packed_split_two_exchange=bind_packed_values,
    )
    execution = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(original, prompt)))
    parties, inventories = [], []
    frames = sum(step["dependent_duplex_rounds"] for step in steps)
    entries = sum(step["inventory_entries"] for step in steps)
    fingerprints = ("a" * 64, "b" * 64)
    commitment = SharedSessionCommitment(
        admission.session_id, "attention-capacity-test", base_digest, admission.graph_digest, base_digest,
        fingerprints, frames, admission.schedule_digest,
    )
    queues = asyncio.Queue(), asyncio.Queue()
    try:
        assert admission.graph_digest == plan.graph_fingerprint()
        for role, packet in enumerate(packets):
            packet.stage(admission.session_id, role)
            packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            runtime = PartyRuntime(admission.session_id, role, burn_ledger=PreprocessingBurnLedger(capacity=entries))
            peer = SharedPeerConnection(
                SharedSessionState(commitment, party=role), _LocalSocket(queues[role], queues[1 - role]),
                max_payload_bytes=128 << 10, authenticated_peer_fingerprint=fingerprints[1 - role], timeout_seconds=5,
            )
            parties.append(WideComputeParty(runtime, peer, inventory, max_opening_elements=16_384))
        if not bind_packed_values:
            for party in parties:
                with pytest.raises(SharedMPCError, match="packed attention value floor differs from admission"):
                    NetworkVocabularyFeedback(party, plan)
                assert party.peer.state.status is SessionStatus.ABORTED
                assert party.peer.stats.sent_frames == party.runtime.stats.opened_elements == 0
            assert all(inventory.remaining == 0 for inventory in inventories)
            return
        await asyncio.gather(*(party.peer.handshake() for party in parties))
        inputs = ReferenceDealer(admission.session_id).split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for position, step in enumerate(steps):
            before = [(party.peer.stats.sent_frames, party.runtime.stats.opened_elements) for party in parties]
            tokens = await execution.execute(parties, position, inputs if position == 0 else (None, None))
            execution.verify(position, tokens)
            material = step["material_per_party"]
            expected_openings = material["masks"] + 2 * (material["core_triples"] + material["carry_triples"])
            for party, (sent, opened) in zip(parties, before, strict=True):
                assert party.peer.stats.sent_frames - sent == step["dependent_duplex_rounds"]
                assert party.runtime.stats.opened_elements - opened == expected_openings
        assert all(inventory.remaining == 0 for inventory in inventories)
    finally:
        execution.cancel()
        await asyncio.gather(*(party.peer.close() for party in parties))
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
