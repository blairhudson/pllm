"""Exact joint tails over typed lookup material and committed decoder steps."""

import asyncio
import hashlib
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_packets, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_indexed import (
    IndexedLookup, IndexedLookupSchedule, IndexedTableRow, IntervalIndexedLookup, IntervalOnlyTableRow,
)
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_fusion import _NormTailLookup
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_norm_tail import joint_norm_tail_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import WideComputeParty


def _plans(decisions):
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=decisions, candidates=256, single_opening=True)
    fused = replace(fused_vocabulary_plan(original), precompute_embeddings=True)
    baseline = interval_vocabulary_plan(width_vocabulary_plan(fused, batch_folded_gates=True))
    arities = (2, 2, 2, 4, 8) if decisions == 16 else (2,) * 8
    plan = mixed_arity_vocabulary_plan(baseline, arities, split_selector_levels=len(arities))
    plan = replace(plan, vocabulary=replace(plan.vocabulary, packed_split_two_exchange=True))
    return original, plan, prompt


def test_interval_only_rows_reject_dense_and_unbounded_work():
    values = tuple(range(1 << 12))
    with pytest.raises(SharedMPCError, match="row is invalid"):
        IndexedTableRow(0, values)
    row = IntervalOnlyTableRow(0, values)
    with pytest.raises(SharedMPCError, match="requires an interval lookup"):
        IndexedLookup("dense", (1, 1, 1, 1), 1, 1, (row,))
    with pytest.raises(SharedMPCError, match="row is invalid"):
        IntervalOnlyTableRow(0, (0,) * ((1 << 16) + 1))
    # Force the interval implementation even where an ordinary row would use dense keys.
    small = IntervalOnlyTableRow(0, (1, 2))
    forced = IntervalIndexedLookup("forced", (1, 1, 1, 1), 1, 1, (small,))
    dense = IntervalIndexedLookup("forced", (1, 1, 1, 1), 1, 1, (IndexedTableRow(0, small.values),))
    assert forced.evaluate_hmacs > 0 and dense.evaluate_hmacs == 0
    assert forced.fingerprint != dense.fingerprint
    slot = IntervalIndexedLookup("interval", (1, 128, 1, 1), 1, 1, (row,))
    with pytest.raises(SharedMPCError, match="aggregate evaluation work"):
        IndexedLookupSchedule("a" * 64, ((slot,),))


def test_joint_domain_edges_preserve_both_signed_floors():
    weights = (-257, 255, -128)
    bound, low, high, scale = 127, -128, 128, 256
    shape = (2, 3, len(weights))
    tail = _NormTailLookup.compile(shape, scale, bound, low, high, weights, "norm")
    assert tail.slot.shape == (1, 6, 3, 1)
    assert tail.inverse_origin == low
    for row, weight, linear in zip(tail.slot.rows, weights, tail.linear, strict=True):
        assert row.domain == 1 << 16 and row.origin == -bound and tail.stride == 2 * bound + 1
        for x in range(-bound, bound + 1):
            for inverse in range(low, high + 1):
                offset = x + (inverse - low) * tail.stride - row.origin
                assert row.values[offset] + linear * x == (x * inverse // scale) * weight // scale
    with pytest.raises(SharedMPCError, match="joint tail exceeds the interval domain"):
        _NormTailLookup.compile(shape, scale, bound, low, high + 1, weights, "norm")


def test_selective_tail_updates_only_enabled_norm_slots():
    original, baseline, _ = _plans(16)
    with pytest.raises(SharedMPCError, match="require square and inverse"):
        joint_norm_tail_vocabulary_plan(original)
    with pytest.raises(SharedMPCError, match="aggregate evaluation work"):
        joint_norm_tail_vocabulary_plan(baseline)
    with pytest.raises(SharedMPCError, match="for each layer"):
        joint_norm_tail_vocabulary_plan(baseline, sites=("post",))
    assert joint_norm_tail_vocabulary_plan(baseline, sites=("none", "none")).graph() == baseline.graph()
    plan = joint_norm_tail_vocabulary_plan(baseline, sites=("both", "none"))
    assert plan.graph_fingerprint() != baseline.graph_fingerprint()
    assert plan.vocabulary is baseline.vocabulary and plan.layers[1] == baseline.layers[1]
    assert plan.layers[0].attention is baseline.layers[0].attention
    lookups = []
    schedule = plan.schedule(lookups=lookups)
    for index, ((floors, products), slots) in enumerate(zip(schedule, lookups, strict=True), start=1):
        actual = [slot.operation_id for slot in slots if slot.operation_id.endswith(".tail_lookup")]
        assert actual == ([f"layer0.{index}.pre.tail_lookup"] if index == 1 else []) + [
            f"layer0.{index}.post.tail_lookup",
        ]
        for name in actual:
            norm = name.removesuffix(".tail_lookup")
            assert f"{norm}.normalize" not in products
            assert not any(name.startswith(f"{norm}.normalize_truncate") or name.startswith(f"{norm}.weight")
                           for name, _, _ in floors)

    before = quote_vocabulary_graph_scale(baseline)["allocated"]
    after = quote_vocabulary_graph_scale(plan)["allocated"]
    assert max(before["exchanges_by_step"][1:]) == 60
    assert max(after["exchanges_by_step"][1:]) == 58  # 17 selector + 41 decoder
    assert before["total"]["floor_elements"] - after["total"]["floor_elements"] == 136


def test_24_decisions_reject_tail_when_aggregate_work_exceeds_admission():
    _, baseline, _ = _plans(24)
    with pytest.raises(SharedMPCError, match="aggregate evaluation work"):
        joint_norm_tail_vocabulary_plan(baseline, sites=("post", "none"))


async def _execute_local(plan, prompt, expected):
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    started = perf_counter()
    admission, packets, steps = _issue_wide_packets(
        digest, _wide_schedule(plan, digest),
        packed_split_operations=plan.packed_split_operations(), packed_split_two_exchange=True,
    )
    issue_seconds = perf_counter() - started
    inventories = []
    parties = []
    execution = _VocabularyFeedbackExecution(plan, expected)
    try:
        assert admission.graph_digest == plan.graph_fingerprint()
        names = ("a" * 64, "b" * 64)
        entries = sum(step["inventory_entries"] for step in steps)
        commitment = SharedSessionCommitment(
            admission.session_id, "joint-tail-local-test", digest, admission.graph_digest, digest,
            names, sum(step["dependent_duplex_rounds"] for step in steps), admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        for i, packet in enumerate(packets):
            packet.stage(admission.session_id, i)
            packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            peer = SharedPeerConnection(
                SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
                max_payload_bytes=128 << 10, authenticated_peer_fingerprint=names[1 - i], timeout_seconds=15,
            )
            runtime = PartyRuntime(admission.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=entries))
            parties.append(WideComputeParty(runtime, peer, inventory, max_opening_elements=16_384))
        await asyncio.gather(*(party.peer.handshake() for party in parties))
        inputs = ReferenceDealer(admission.session_id).split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        started = perf_counter()
        for position, step in enumerate(steps):
            sent = [party.peer.stats.sent_frames for party in parties]
            tokens = await execution.execute(parties, position, inputs if position == 0 else (None, None))
            execution.verify(position, tokens)
            for party, before in zip(parties, sent, strict=True):
                assert party.peer.stats.sent_frames - before == step["dependent_duplex_rounds"]
        online_seconds = perf_counter() - started
        assert [inventory.remaining for inventory in inventories] == [0, 0]
        await asyncio.gather(*(party.peer.close() for party in parties))
        assert all(party.peer.state.status is SessionStatus.CLOSED for party in parties)
        return max(step["decoder_exchanges"] for step in steps[1:]), issue_seconds, online_seconds
    finally:
        execution.cancel()
        await asyncio.gather(*(party.peer.close() for party in parties))
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
async def test_joint_tail_native_delivery_matches_original_token_embedding_and_resident_kv():
    from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
    from pllm.runtime.shared_dpf_native import native_point_preparation

    original, baseline, prompt = _plans(16)
    plan = joint_norm_tail_vocabulary_plan(baseline, sites=("both", "none"))
    expected = tuple(_feedback_oracle(original, prompt))
    with ExitStack() as stack:
        stack.enter_context(native_point_preparation(threads=4))
        stack.enter_context(NativeArithmeticExecutor(threads=4).activate())
        stack.enter_context(NativeScoreExecutor(threads=4).activate())
        for arm, peak in ((baseline, 43), (plan, 41)):
            exchanges, issue, online = await _execute_local(arm, prompt, expected)
            assert exchanges == peak
            print(f"local decoder peak={exchanges}: issue={issue:.3f}s online={online:.3f}s")
