"""Full-head interval decoder scheduling and delivered execution."""

import asyncio
import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_packets, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import WideComputeParty


def _full_head_plans(two_exchange):
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    vocabulary = replace(original.vocabulary, split_selector_levels=3, packed_split_two_exchange=two_exchange)
    fused = replace(fused_vocabulary_plan(original), precompute_embeddings=True, vocabulary=vocabulary)
    baseline = width_vocabulary_plan(fused, batch_folded_gates=True)
    return original, baseline, interval_vocabulary_plan(baseline), prompt


@pytest.mark.parametrize("two_exchange", [False, True])
def test_interval_decoder_reduces_peak_with_full_head_and_same_selector(two_exchange):
    _, baseline, reduced, _ = _full_head_plans(two_exchange)
    assert baseline.graph_fingerprint() != reduced.graph_fingerprint()
    assert reduced.vocabulary is baseline.vocabulary
    np.testing.assert_array_equal(reduced.head_weight, baseline.head_weight)
    assert reduced.head_weight.shape == (256, 16)

    selector_exchanges = 16 + 3 * (1 if two_exchange else 2)
    for plan, expected_peak in ((baseline, 48), (reduced, 43)):
        quote = quote_vocabulary_graph_scale(plan)
        assert quote["status"] == "quoted"
        ledger = quote["allocated"]
        assert ledger["total"]["key_bytes"] <= 2 << 20
        assert max(ledger["exchanges_by_step"][1:]) - selector_exchanges == expected_peak


@pytest.mark.asyncio
async def test_interval_decoder_local_execution_matches_oracle_and_admitted_schedule():
    original, _, plan, prompt = _full_head_plans(True)
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    admission, packets, steps = _issue_wide_packets(
        digest, _wide_schedule(plan, digest),
        packed_split_operations=plan.packed_split_operations(), packed_split_two_exchange=True,
    )
    inventories = []
    parties = []
    execution = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(original, prompt)))
    try:
        assert admission.graph_digest == plan.graph_fingerprint()
        entries = sum(step["inventory_entries"] for step in steps)
        frames = sum(step["dependent_duplex_rounds"] for step in steps)
        names = ("a" * 64, "b" * 64)
        commitment = SharedSessionCommitment(
            admission.session_id, "interval-vocabulary-test", digest, admission.graph_digest, digest,
            names, frames, admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        for index, packet in enumerate(packets):
            packet.stage(admission.session_id, index)
            packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            runtime = PartyRuntime(admission.session_id, index, burn_ledger=PreprocessingBurnLedger(capacity=entries))
            peer = SharedPeerConnection(
                SharedSessionState(commitment, party=index), _LocalSocket(queues[index], queues[1 - index]),
                max_payload_bytes=128 << 10, authenticated_peer_fingerprint=names[1 - index], timeout_seconds=5,
            )
            parties.append(WideComputeParty(runtime, peer, inventory, max_opening_elements=16_384))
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
        assert max(step["decoder_exchanges"] for step in steps[1:]) == 43
        assert [inventory.remaining for inventory in inventories] == [0, 0]
        await asyncio.gather(*(party.peer.close() for party in parties))
        assert all(party.peer.state.status is SessionStatus.CLOSED for party in parties)
    finally:
        execution.cancel()
        await asyncio.gather(*(party.peer.close() for party in parties))
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
