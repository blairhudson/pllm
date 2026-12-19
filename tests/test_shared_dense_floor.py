"""Local exact floors with dense dealer material and one-use delivery."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _execute_row, _prepare_row, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle
from pllm.runtime import shared_wide
from pllm.runtime.shared_adaptive import AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_compact_prep import _Cursor, _Layout
from pllm.runtime.shared_cycle_wide import _decode_wide_body, _encode_seeded_wide_bodies
from pllm.runtime.shared_dense_floor import _dense_boolean_keys, dense_boolean_key_bytes
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder_fusion import transform as ranked_norm_tails
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import (
    DENSE_SPLIT_TWO_EXCHANGE_METHOD,
    WidePreprocessingInventory,
    _DENSE_BOOLEAN,
    _DENSE_PRODUCTS,
    _split_payload_bytes,
    dense_split_widths,
    packed_split_body_bytes,
    packed_split_key_bytes,
    prepare_wide_steps,
)

from test_shared_packed_split import _deliver
from test_shared_seeded_wide_refill import local_refill  # noqa: F401
from test_shared_wide_truncation import _digest, _parties, _truncate


def _prepare(floors, *, core=None, **options):
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    split = frozenset(name for name, _, bits in floors if bits in (14, 16))
    return prepare_wide_steps(
        uuid4().hex, _digest("graph"), [(slots, core or {})], wide_arithmetic=True,
        packed_split_operations=split, packed_split_two_exchange=bool(split), dense_split_tables=bool(split),
        **options,
    )


def test_dense_tables_sample_independent_full_shares_and_burn_queries(monkeypatch):
    from pllm.runtime import shared_dense_floor

    samples = iter((b"\xa2\x10", b"\x34\x42", b"\xfe\xc8"))
    sizes = []

    def sample(size):
        sizes.append(size)
        return next(samples)

    monkeypatch.setattr(shared_dense_floor.secrets, "token_bytes", sample)
    first, second = _dense_boolean_keys("session", "less", 9, 4)
    equality = _dense_boolean_keys("session", "equal", 9, 4, equality=True)
    replacement = _dense_boolean_keys("next", "less", 9, 4)
    assert sizes == [2, 2, 2]
    assert first._body == b"\xa2\x10"
    assert equality[0]._body == b"\x34\x42"
    assert replacement[0]._body == b"\xfe\xc8"
    assert first.less_than_share(8) ^ second.less_than_share(8) == 1
    assert equality[0].less_than_share(9) ^ equality[1].less_than_share(9) == 1
    assert all(key.expanded_bytes == 0 for key in (first, second, *equality))
    with pytest.raises(SharedMPCError, match="unavailable"):
        first.less_than_share(8)
    with pytest.raises(SharedMPCError, match="query"):
        replacement[0].less_than_share(16)
    replacement[1].cancel()
    assert all(key.expanded_bytes == 0 for key in replacement)


@pytest.mark.asyncio
@pytest.mark.parametrize("bits,key_bytes", ((14, 16), (16, 24)))
@pytest.mark.parametrize("delivery", (False, True))
async def test_dense_split_exact_all_masked_bit_patterns_and_limb_boundaries(monkeypatch, bits, key_bytes, delivery):
    low, middle, _ = dense_split_widths(bits)
    endpoints = (0, 1, (1 << low) - 1, 1 << low, 1 << (low + middle), (1 << bits) - 1)
    cases = list(product(endpoints, endpoints, range(32)))
    bound = (1 << 62) - 1
    values = np.array([opened - mask for mask, opened, _ in cases] + [-bound, bound], dtype=np.int64)
    random_ring = shared_wide._random_ring
    ring_masks = random_ring(values.shape).copy()
    choices = np.zeros((*values.shape, 5), dtype=np.uint64)
    for lane, (mask, _, pattern) in enumerate(cases):
        ring_masks[lane] = (0xFFFFFFFFFFFF0000 if lane % 2 else 0x8000000000000000) | mask
        choices[lane] = [(pattern >> index) & 1 for index in range(5)]
    forced = iter((ring_masks, choices))

    def take_ring(shape):
        result = next(forced, None)
        if result is not None:
            assert result.shape == shape
            return result
        return random_ring(shape)

    with monkeypatch.context() as patch:
        patch.setattr(shared_wide, "_random_ring", take_ring)
        issued = _prepare((("floor", values.shape, bits),), for_delivery=delivery)
    prepared = await _deliver(issued) if delivery else issued
    assert prepared.admission.slots[0].method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
    assert prepared.admission.slots[0].low_bits == low
    assert prepared.admission.per_party_key_bytes == key_bytes * values.size
    assert prepared.admission.per_party_material_body_bytes == (109 + key_bytes) * values.size
    assert prepared.admission.total_opened_elements == values.size
    assert prepared.dependent_duplex_rounds == 2
    assert prepared.expanded_prefix_bytes_per_party == 0
    assert prepared.carry_triples_per_party == 0
    left, right = (inventory._wide_masks["floor"] for inventory in prepared.inventories)
    expected_products = np.stack([np.prod(choices[..., indices], axis=-1) for indices in _DENSE_PRODUCTS], axis=-1)
    np.testing.assert_array_equal(left.product_share + right.product_share, expected_products)
    limit = _split_payload_bytes(
        prepared.admission.session_id, "floor", 0, values.shape, two_exchange=True, dense_tables=True,
    )
    parties = _parties(prepared, elements=values.size, max_payload_bytes=limit)
    shares = prepared.dealer.split(values, "input", scale=1 << bits)
    try:
        outputs = await _truncate(parties, shares, "floor", bits)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // (1 << bits))
        assert all(party.peer.stats.sent_frames == 2 for party in parties)
        assert all(party.preprocessing.remaining == 0 for party in parties)
        assert all(key.expanded_bytes == 0 for mask in (left, right) for key in mask.keys)
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            prepared.inventories[0]._take_wide("floor", values.shape, bits)
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
async def test_dense_short_and_split_roundtrip_seeded_layout():
    values = np.array([-65537, -257, -1, 0, 255, 256, 65535], dtype=np.int64)
    floors = (("short", values.shape, 8), ("split", values.shape, 14))
    core = {"square": values.shape}
    with adaptive_comparison_policy(AdaptiveComparisonPolicy(key_target_bytes=1)):
        issued = _prepare(floors, core=core, for_delivery=True, adaptive_comparisons=True, dense_short_tables=True)
    admission = issued.admission
    assert tuple(slot.method for slot in admission.slots) == (_DENSE_BOOLEAN, DENSE_SPLIT_TWO_EXCHANGE_METHOD)
    assert admission.per_party_key_bytes == values.size * (
        dense_boolean_key_bytes(8) + packed_split_key_bytes(1, bits=14, dense_tables=True)
    )
    layout = _Layout(admission, tuple(core.items()), bytes(32))
    stock = issued.inventories[0].exact_admission
    (first, second), logical_bytes = _encode_seeded_wide_bodies(issued.inventories, layout, admission.slots)
    assert logical_bytes == admission.per_party_material_body_bytes
    inventories = []
    for role, encoded in enumerate((first, second)):
        inventory = WidePreprocessingInventory(admission, role, capacity=issued.inventory_entries_per_party)
        cursor = _Cursor(memoryview(encoded))
        ready, discarded = _decode_wide_body(
            cursor, inventory, admission.slots, layout.triples, issued.dealer.opened_element_budget, seeded_layout=layout,
        )
        inventory._bind_wide(stock)
        assert not cursor.remaining
        assert not discarded
        assert ready.comparison_table_bytes == 0
        assert ready.point_key_body_bytes == admission.per_party_key_bytes
        assert ready.body_bytes == admission.per_party_material_body_bytes
        inventories.append(inventory)
    for inventory in issued.inventories:
        inventory.cancel()
    prepared = replace(issued, inventories=tuple(inventories))
    parties = _parties(prepared)
    try:
        for name, _, bits in floors:
            shares = prepared.dealer.split(values, "input", scale=1 << bits)
            outputs = await _truncate(parties, shares, name, bits)
            np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // (1 << bits))
        assert [party.peer.stats.sent_frames for party in parties] == [4, 4]
        assert [inventory.remaining for inventory in inventories] == [1, 1]
        replay, _ = prepared.dealer.split(values, "again", scale=256)
        with pytest.raises(SharedMPCError, match="comparison material is incomplete"):
            await parties[0].truncate(replay, "short", bits=8, signed_bound=1 << 20)
        assert parties[0].peer.stats.sent_frames == 4
        assert inventories[0].remaining == 0
    finally:
        for party in parties:
            await party.close()
    assert all(inventory.remaining == 0 for inventory in inventories)


def test_dense_split_keeps_bounds_and_commits_distinct_layout(monkeypatch):
    floors = (("floor", (2,), 14),)
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    options = dict(wide_arithmetic=True, packed_split_operations=frozenset({"floor"}), packed_split_two_exchange=True)
    session, graph = uuid4().hex, _digest("graph")
    first = prepare_wide_steps(session, graph, [(slots, {})], **options)
    dense = prepare_wide_steps(session, graph, [(slots, {})], dense_split_tables=True, **options)
    geometry = GlobalFloorSchedule.from_wide_steps([(slots, {})], dense_split_tables=True, **options)
    try:
        assert first.admission.schedule_digest != dense.admission.schedule_digest
        assert first.dependent_duplex_rounds == dense.dependent_duplex_rounds == geometry.stages[0].fixed_exchanges
        assert dense.admission.per_party_material_body_bytes == packed_split_body_bytes(
            2, bits=14, two_exchange=True, dense_tables=True,
        )
    finally:
        for inventory in (*first.inventories, *dense.inventories):
            inventory.cancel()

    def forbidden(*args, **kwargs):
        pytest.fail("dense material issued before admission")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden)
    for limits, message in (
        ({"max_key_bytes_per_party": 31}, "material budget"),
        ({"max_material_body_bytes_per_party": 249}, "material budget"),
        ({"opened_element_budget": 1}, "opening budget"),
    ):
        with pytest.raises(SharedMPCError, match=message):
            _prepare(floors, **limits)


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_refill")
async def test_dense_tables_keep_full_affine46_parity_and_reduce_admitted_keys():
    baseline, prompt = vocabulary_graph_scale_fixture(width=16, candidates=256, decisions=16, single_opening=True)
    vocabulary = replace(baseline.vocabulary, split_selector_levels=4, packed_split_two_exchange=True)
    plan = replace(fused_vocabulary_plan(baseline), precompute_embeddings=True, vocabulary=vocabulary)
    plan = interval_vocabulary_plan(width_vocabulary_plan(plan, batch_folded_gates=True))
    plan = mixed_arity_vocabulary_plan(
        plan, (2, 2, 4, 16), split_selector_levels=4, packed_split_two_exchange=True, affine_moves=True,
    )
    plan = ranked_norm_tails(capacity_vocabulary_plan(plan, compact_splits=True, indexed_probability=True))

    stock = quote_vocabulary_graph_scale(plan, step_exchange_target=46)
    options = dict(step_exchange_target=46, dense_split_tables=True, dense_short_tables=True)
    dense = quote_vocabulary_graph_scale(plan, **options)
    assert stock["status"] == dense["status"] == "quoted"
    before, after = (quote["allocated"]["total"] for quote in (stock, dense))
    assert before["key_bytes"] == 2_071_527
    assert 4 * after["key_bytes"] <= 3 * before["key_bytes"]
    assert after["exchanges"] == before["exchanges"] == 16 * 46
    assert after["floor_elements"] == before["floor_elements"]

    digest = sha256(plan.graph().encode()).hexdigest()
    schedule = digest, *_wide_schedule(plan, digest)
    link = LinkConditions(latency_ms=15)
    prepared, fill = await _prepare_row(
        link, plan, prompt, schedule, 0, stream_refill=True, seeded_refill=True, **options,
    )
    expected = tuple(_feedback_oracle(baseline, prompt))
    response = await _execute_row(link, plan, expected, prepared)
    assert fill["key_bytes_per_party"] == after["key_bytes"]
    assert fill["material_body_bytes_per_party"] == after["body_bytes"]
    assert response["dependent_duplex_rounds"] == after["exchanges"]
    assert all(step["dependent_duplex_rounds"] == 46 for step in response["steps"])
    assert response["depleted_entries_by_party"] == [0, 0]
    assert response["peers_closed"]
