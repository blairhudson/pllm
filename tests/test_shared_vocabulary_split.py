"""Certified compact selector geometry, delivery, and signed tie parity."""

from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_arity_probe import measure_arity_selection_local
from pllm.runtime import shared_wide
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_vocabulary_arity import MixedArityVocabularyPlan
from pllm.runtime.shared_vocabulary_split import compact_split_comparison_bound, verify_split_comparison_bound

from test_shared_wide_truncation import _digest, _parties, _truncate


@pytest.mark.parametrize(("candidates", "expected_bound"), [(256, 15_288), (512, 14_448)])
def test_full_head_certificate_covers_wider_logit_box(candidates, expected_bound):
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=candidates, single_opening=True)
    vocabulary = replace(plan.vocabulary, split_selector_levels=1, split_comparison_bound=expected_bound)
    original = replace(vocabulary, split_comparison_bound=None)
    hidden_bound = plan.layers[-1].output_bound
    assert 2 * vocabulary.logit_bound >= 1 << 14
    assert compact_split_comparison_bound(plan.head_weight, hidden_bound=hidden_bound) == expected_bound
    certified = replace(plan, vocabulary=vocabulary, precompute_embeddings=True)
    assert vocabulary.schedule("vocabulary.1")[0][0][2] == 14
    assert original.schedule("vocabulary.1")[0][0][2] == 16
    assert certified._selector(1).split_comparison_bound == expected_bound
    assert vocabulary.graph_fields()["split_comparison_bound"] == expected_bound
    assert certified.graph_fingerprint() != replace(certified, vocabulary=original).graph_fingerprint()
    with pytest.raises(SharedMPCError, match="does not cover"):
        replace(certified, vocabulary=replace(vocabulary, split_comparison_bound=expected_bound - 1))


def test_compact_split_falls_back_at_positive_floor_boundary():
    head = np.array([[-128], [0], [0], [0]], dtype=np.int8)
    assert compact_split_comparison_bound(head, hidden_bound=127) == 16_256
    assert compact_split_comparison_bound(head, hidden_bound=128) is None


def test_512_head_with_wider_difference_keeps_wide_slots():
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=512, single_opening=True)
    head = plan.head_weight.copy()
    head[0:2] = 0
    head[0:2, 0] = [-128, 127]
    hidden_bound = plan.layers[-1].output_bound
    bound = compact_split_comparison_bound(head, hidden_bound=hidden_bound)
    assert bound is None
    vocabulary = replace(
        plan.vocabulary, split_selector_levels=9, packed_split_two_exchange=True,
        logit_bound=max(plan.vocabulary.logit_bound, 128 * hidden_bound), split_comparison_bound=bound,
    )
    fallback = replace(plan, head_weight=head, vocabulary=vocabulary)
    assert all(bits == 16 for _, _, bits in fallback.vocabulary.schedule("vocabulary.1")[0])
    with pytest.raises(SharedMPCError, match="does not cover"):
        verify_split_comparison_bound(
            replace(vocabulary, split_comparison_bound=16_383), head, hidden_bound=hidden_bound,
        )


def test_global_geometry_only_replaces_named_compact_floors():
    slots, _ = exact_probe_schedule((("compact", (2,), 14), ("tree", (2,), 14), ("wide", (2,), 16)), "hybrid_tree")
    names = frozenset({"compact"})
    geometry = GlobalFloorSchedule.from_wide_steps(
        [(slots, {})], wide_arithmetic=True, packed_split_operations=names, packed_split_two_exchange=True,
    )
    assert geometry.stages[0].short_floors == ()
    prepared = shared_wide.prepare_wide_steps(
        uuid4().hex, _digest("geometry"), [(slots, {})], wide_arithmetic=True,
        packed_split_operations=names, packed_split_two_exchange=True,
    )
    try:
        assert geometry.stages[0].fixed_exchanges == prepared.dependent_duplex_rounds
        assert [slot.low_bits for slot in prepared.admission.slots] == [7, 8, 0]
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("two_exchange", [False, True])
async def test_delivered_compact_split_exact_floor_and_accounting(monkeypatch, two_exchange):
    # Force equal, increasing and decreasing high digits; force high zero
    # and max, and exercise the low-digit borrow under high-digit equality.
    words = ((128, 127), (127, 128), (0, 127), (127, 0), (0, 0), (16_383, 16_382))
    inputs = np.array([opened - mask for mask, opened in words] + [-16_383, 16_383], dtype=np.int64)
    masks = shared_wide._random_ring(inputs.shape).copy()
    for lane, (word, _) in enumerate(words):
        masks[lane] = (0xFFFFFFFFFFFFC000 if lane % 2 else 0x8000000000000000) | word
    random_ring = shared_wide._random_ring
    monkeypatch.setattr(shared_wide, "_random_ring", lambda shape: masks if shape == inputs.shape else random_ring(shape))
    slots, _ = exact_probe_schedule((("floor", inputs.shape, 14),), "hybrid_tree")
    prepared = shared_wide.prepare_wide_steps(
        uuid4().hex, _digest("graph"), [(slots, {})], wide_arithmetic=True, for_delivery=True,
        packed_split_operations=frozenset({"floor"}), packed_split_two_exchange=two_exchange,
    )
    assert prepared.admission.slots[0].low_bits == 7
    keys = 96 * inputs.size
    body = (155 if two_exchange else 171) * inputs.size
    assert prepared.admission.per_party_key_bytes == keys
    assert prepared.admission.per_party_material_body_bytes == body
    assert prepared.expanded_prefix_bytes_per_party == 48 * inputs.size
    packets = packetize_wide_preparation(prepared)
    inventories = []
    parties = []
    try:
        for role, packet in enumerate(packets):
            async def transfer(record):
                assert len(record) == body + packet.encoded.envelope_bytes
                return bytes(record)

            await packet.deliver(prepared.admission.session_id, role, transfer)
            ready = packet.prepare_offline()
            assert ready.array_bytes == body - keys
            assert ready.point_key_body_bytes == 0
            assert ready.comparison_table_bytes == 48 * inputs.size
            inventories.append(packet.take_inventory())
        parties = _parties(replace(prepared, inventories=tuple(inventories)))
        shares = prepared.dealer.split(inputs, "input", scale=1 << 14)
        outputs = await _truncate(parties, shares, "floor", 14, bound=16_383)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), inputs // (1 << 14))
        rounds = 2 if two_exchange else 3
        assert all(p.peer.stats.sent_frames == p.peer.stats.received_frames == rounds for p in parties)
        assert all(inventory.remaining == 0 for inventory in inventories)
    finally:
        for party in parties:
            await party.close()
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
async def test_mixed_arity_compact_split_preserves_earlier_tie_and_records():
    rows = np.arange(16, dtype=np.int64).reshape(8, 2)
    projected = np.concatenate((rows[:, ::-1], -rows), axis=1)
    baseline = MixedArityVocabularyPlan(
        rows, 8192, 256, algorithm="radix_fss", single_opening=True, projected_embeddings=projected,
        arities=(2, 4), split_selector_levels=2, packed_split_two_exchange=True,
    )
    compact = replace(baseline, split_comparison_bound=16_383)
    logits = np.full((1, 8), -8192, dtype=np.int64)
    logits[0, [3, 7]] = 8191
    wide = await measure_arity_selection_local(baseline, logits)
    narrow = await measure_arity_selection_local(compact, logits)
    assert wide["token"] == narrow["token"] == 3
    assert wide["projected_embedding_sha256"] == narrow["projected_embedding_sha256"]
    assert wide["dependent_duplex_rounds"] == narrow["dependent_duplex_rounds"]
    assert wide["key_bytes_per_party"] - narrow["key_bytes_per_party"] == 10 * (147 - 96)
    assert narrow["inventories_depleted"]
