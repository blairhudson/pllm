"""Adaptive exact-floor allocation, admission, and delivered inventory."""

from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_context_probe import reuse_prefix_attention
from pllm.metrics.shared_sustained_probe import measure_sustained_arm, sustained_fixture
from pllm.runtime import shared_wide
from pllm.runtime.shared_adaptive import AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_compact_fss import arithmetic_key_bytes, packed_point_key_bytes
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import SessionStatus

from test_shared_wide_truncation import _parties, _truncate


def _prepare(floors, *, core=None, **limits):
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    return shared_wide.prepare_wide_steps(
        uuid4().hex, "a" * 64, [(slots, core or {})], adaptive_comparisons=True, **limits,
    )


def _methods(prepared):
    try:
        return {slot.operation_id: slot.method for slot in prepared.admission.slots}
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()


def test_adaptive_prices_cpu_delivery_and_hard_storage_separately():
    floors = (("cheap_bytes", (1,), 8), ("cheap_compute", (1,), 9))
    packed = sum(packed_point_key_bytes(bits) for *_, bits in floors)
    one_promotion = packed + arithmetic_key_bytes(9) - packed_point_key_bytes(9)
    policy = AdaptiveComparisonPolicy(compact_cpu_ns=(
        1, 1, 1, 1, 1, 1, 1, 20_000_000, 1, 1,
    ))
    with adaptive_comparison_policy(policy):
        methods = _methods(_prepare(floors, max_key_bytes_per_party=one_promotion))
    assert methods == {"cheap_bytes": shared_wide._PACKED, "cheap_compute": shared_wide._COMPACT}

    with adaptive_comparison_policy(replace(policy, dealer_upload_bytes_per_second=1_000)):
        assert set(_methods(_prepare(floors)).values()) == {shared_wide._PACKED}

    # Each role needs 33 mask bytes per packed lane, 24 per arithmetic lane.
    body = packed + 2 * 33
    assert set(_methods(_prepare(floors, max_material_body_bytes_per_party=body)).values()) == {shared_wide._PACKED}
    # The cost scope reset; admission can now choose both direct encodings.
    assert set(_methods(_prepare(floors)).values()) == {shared_wide._COMPACT}


def test_adaptive_can_leave_budget_unused_when_large_direct_floor_costs_more():
    # Plenty of key bytes for DCF, but CPU plus transfer on 600 lanes costs
    # more than the single exchange it would save.
    method = _methods(_prepare((("large", (600,), 7),)))
    assert method["large"] == shared_wide._PACKED


@pytest.mark.parametrize(("floors", "core", "limits", "message"), [
    ((("over_opening", (16_385,), 1),), {}, {"opened_element_budget": 20_000}, "opening budget"),
    ((("over_keys", (5000,), 16),), {}, {"max_key_bytes_per_party": 4 << 20}, "material budget"),
    ((("floor", (1,), 1),), {"over_body": (350_000,)}, {"max_material_body_bytes_per_party": 9 << 20},
     "material budget"),
    ((("floor", (8,), 7),), {}, {"max_key_bytes_per_party": 8 * packed_point_key_bytes(7) - 1}, "material budget"),
    ((("floor", (8,), 7),), {}, {"max_material_body_bytes_per_party": 8 * (packed_point_key_bytes(7) + 33) - 1},
     "material budget"),
])
def test_adaptive_rejects_before_any_issuance(monkeypatch, floors, core, limits, message):
    def forbidden(*args, **kwargs):
        pytest.fail("adaptive issued material before admission")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden)
    with pytest.raises(SharedMPCError, match=message):
        _prepare(floors, core=core, **limits)


@pytest.mark.asyncio
async def test_adaptive_delivery_and_replay_with_dense_compact_packed_and_wide():
    floors = (("dense", (2,), 2), ("compact", (4,), 8), ("packed", (32,), 7), ("wide", (2,), 16))
    prepared = _prepare(floors, max_key_bytes_per_party=3000, for_delivery=True)
    assert {slot.operation_id: slot.method for slot in prepared.admission.slots} == {
        "dense": shared_wide._DIRECT, "compact": shared_wide._COMPACT,
        "packed": shared_wide._PACKED, "wide": shared_wide.WIDE_TRUNCATION_METHOD,
    }
    packets = packetize_wide_preparation(prepared)
    assert all(not inventory.remaining for inventory in prepared.inventories)
    inventories = []
    for party, packet in enumerate(packets):
        packet.stage(prepared.admission.session_id, party)
        ready = packet.prepare_offline()
        (step,) = prepared.steps
        assert ready.array_bytes + ready.point_key_body_bytes + step.packed_point_key_bytes == step.material.body_bytes
        assert ready.comparison_table_bytes == step.expanded_prefix_bytes
        inventories.append(packet.take_inventory())
    parties = _parties(replace(prepared, inventories=tuple(inventories)))
    for name, shape, bits in floors:
        clear = np.resize(np.array([-(1 << bits) - 1, -1, 0, (1 << bits) + 1], dtype=np.int64), shape)
        shares = prepared.dealer.split(clear, "input", scale=1 << bits)
        result = await _truncate(parties, shares, name, bits)
        np.testing.assert_array_equal(reconstruct(*result).view(np.int64), clear // (1 << bits))
    assert all(not p.preprocessing.remaining for p in parties)
    assert all(p.peer.stats.sent_frames == prepared.dependent_duplex_rounds for p in parties)
    replay = prepared.dealer.split([-1] * 4, "input", scale=256)
    for party, share in zip(parties, replay, strict=True):
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await party.truncate(share, "compact", bits=8, signed_bound=2)
        assert party.peer.state.status is SessionStatus.ABORTED


@pytest.mark.asyncio
async def test_sustained_adaptive_matches_every_compact_token_and_kv_prefix():
    plan, prompt = sustained_fixture(decisions=2, score_method="zero_square", reciprocal_method="lookup")
    plan = reuse_prefix_attention(plan)
    link = LinkConditions(latency_ms=0.5)
    compact = await measure_sustained_arm(link, plan, prompt, truncation="compact")
    adaptive = await measure_sustained_arm(link, plan, prompt, truncation="adaptive")
    assert adaptive["tokens"] == compact["tokens"] == [0, 1]
    assert adaptive["kv_sha256_by_decision"] == compact["kv_sha256_by_decision"]
    assert adaptive["dependent_duplex_rounds"] < compact["dependent_duplex_rounds"]
