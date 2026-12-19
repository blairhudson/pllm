"""Issued and delivered reference coverage for correlated split-byte floors."""

import asyncio
from dataclasses import replace
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime import shared_wide
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import PeerFrame, SessionStatus
from pllm.runtime.shared_wide import (
    PACKED_SPLIT_METHOD,
    PACKED_SPLIT_TWO_EXCHANGE_METHOD,
    _split_payload_bytes,
    packed_split_body_bytes,
    packed_split_key_bytes,
    prepare_wide_steps,
)

from test_shared_vocabulary_single import _OPERATION, _graph_digest, _plan
from test_shared_wide_truncation import _digest, _parties, _truncate


def _prepare(shape, *, two_exchange=True, for_delivery=False, unused=False, **limits):
    floors = (("floor", shape, 16),)
    if unused:
        floors += (("unused", shape, 16),)
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    return prepare_wide_steps(
        uuid4().hex, _digest("graph"), [(slots, {})], wide_arithmetic=True,
        packed_split_operations=frozenset(name for name, _, _ in floors),
        packed_split_two_exchange=two_exchange, for_delivery=for_delivery, **limits,
    )


async def _deliver(issued):
    packets = packetize_wide_preparation(issued)
    holders = []
    try:
        for role, packet in enumerate(packets):
            transferred = []

            async def transfer(record):
                transferred.append(len(record))
                return memoryview(record).tobytes()

            await packet.deliver(issued.admission.session_id, role, transfer)
            ready = packet.prepare_offline()
            assert transferred == [packet.encoded.encoded_bytes]
            assert transferred[0] - packet.encoded.envelope_bytes == issued.admission.per_party_material_body_bytes
            assert ready.array_bytes == issued.admission.per_party_material_body_bytes - issued.admission.per_party_key_bytes
            assert ready.point_key_body_bytes + ready.comparison_table_bytes == (
                issued.admission.per_party_key_bytes - sum(step.packed_point_key_bytes for step in issued.steps)
                + issued.expanded_prefix_bytes_per_party
            )
            holders.append(packet.take_inventory())
            with pytest.raises(SharedMPCError, match="not READY or was consumed"):
                packet.take_inventory()
        assert all(inventory.remaining == 0 for inventory in issued.inventories)
        return replace(issued, inventories=tuple(holders))
    except BaseException:
        for holder in holders:
            holder.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("for_delivery", (False, True))
@pytest.mark.parametrize("two_exchange", (False, True))
async def test_packed_split_floor_for_forced_borrows_wraps_and_signed_boundaries(
    monkeypatch, for_delivery, two_exchange,
):
    # Pair each limb boundary with every combination of independent daBit masks.
    endpoints = (0, 1, 255, 256, 32768, 65534, 65535)
    low_words = list(product(endpoints, endpoints, range(8)))
    bound = (1 << 62) - 1
    values = np.array([opened - mask for mask, opened, _ in low_words] + [
        -bound, -65537, -65536, -1, 0, 65535, 65536, bound,
    ], dtype=np.int64).reshape(2, -1)
    random_ring = shared_wide._random_ring
    chosen = random_ring(values.shape).copy()
    for lane, (low, _, _) in enumerate(low_words):
        chosen.flat[lane] = (0xFFFFFFFFFFFF0000 if lane % 2 else 0x8000000000000000) | low
    assert {int(r) + int(x) + (1 << 62) >= 1 << 64 for r, x in zip(chosen.flat, values.flat, strict=True)} == {
        True, False,
    }
    masks = np.zeros((*values.shape, 3), dtype=np.uint64)
    for row, (_, _, pattern) in zip(masks.reshape(-1, 3), low_words):
        row[:] = [(pattern >> bit) & 1 for bit in range(3)]
    forced = iter((chosen, masks))

    def next_ring(shape):
        result = next(forced, None)
        assert result is None or result.shape == shape
        return random_ring(shape) if result is None else result

    with monkeypatch.context() as patch:
        patch.setattr(shared_wide, "_random_ring", next_ring)
        issued = _prepare(values.shape, two_exchange=two_exchange, for_delivery=for_delivery)
    prepared = await _deliver(issued) if for_delivery else issued
    method = PACKED_SPLIT_TWO_EXCHANGE_METHOD if two_exchange else PACKED_SPLIT_METHOD
    assert prepared.admission.slots[0].method == method
    assert prepared.admission.total_opened_elements == values.size
    assert prepared.admission.per_party_key_bytes == packed_split_key_bytes(values.size) == 147 * values.size
    assert prepared.admission.per_party_material_body_bytes == packed_split_body_bytes(
        values.size, two_exchange=two_exchange,
    ) == (206 if two_exchange else 222) * values.size
    assert prepared.inventory_entries_per_party == (1 if two_exchange else 2)
    assert prepared.dependent_duplex_rounds == (2 if two_exchange else 3)
    assert prepared.fss_keys_per_party == 3 * values.size
    assert prepared.expanded_prefix_bytes_per_party == 96 * values.size
    assert prepared.carry_triples_per_party == (0 if two_exchange else values.size)
    if two_exchange:
        left, right = (inventory._wide_masks["floor"] for inventory in prepared.inventories)
        np.testing.assert_array_equal(left.product_share + right.product_share, masks[..., 0] * masks[..., 2])
        assert all(not inventory._triples for inventory in prepared.inventories)
        limit = _split_payload_bytes(prepared.admission.session_id, "floor", 0, values.shape, two_exchange=True)
        assert limit < _split_payload_bytes(prepared.admission.session_id, "floor", 0, values.shape)
    else:
        limit = _split_payload_bytes(prepared.admission.session_id, "floor", 0, values.shape)
    parties = _parties(prepared, elements=values.size, max_payload_bytes=limit)
    shares = prepared.dealer.split(values, "input", scale=1 << 22)
    try:
        outputs = await _truncate(parties, shares, "floor", 16)
        expected = np.array([int(value) // 65536 for value in values.flat]).reshape(values.shape)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(output.scale == 64 for output in outputs)
        for party in parties:
            assert party.peer.stats.sent_frames == party.peer.stats.received_frames == prepared.dependent_duplex_rounds
            assert party.runtime.stats.multiplication_rounds == int(not two_exchange)
            assert party.runtime.stats.opened_elements == values.size * (1 if two_exchange else 3)
            assert party.preprocessing.remaining == 0
    finally:
        for party in parties:
            await party.close()


def test_packed_split_mode_binds_schedule_and_global_fixed_geometry():
    slots, _ = exact_probe_schedule([("floor", (2,), 16), ("arithmetic", (2,), 16)], "hybrid_tree")
    stages = [(slots, {})]
    kwargs = dict(wide_arithmetic=True, packed_split_operations=frozenset({"floor"}))
    session, graph = uuid4().hex, _digest("graph")
    issued = []
    try:
        for two_exchange in (False, True):
            geometry = GlobalFloorSchedule.from_wide_steps(stages, packed_split_two_exchange=two_exchange, **kwargs)
            prepared = prepare_wide_steps(session, graph, stages, packed_split_two_exchange=two_exchange, **kwargs)
            issued.append(prepared)
            assert prepared.dependent_duplex_rounds == geometry.stages[0].fixed_exchanges == (3 if two_exchange else 4)
        assert issued[0].admission.schedule_digest != issued[1].admission.schedule_digest
        assert issued[0].admission.slots[1] == issued[1].admission.slots[1]
    finally:
        for prepared in issued:
            for inventory in prepared.inventories:
                inventory.cancel()


def test_packed_split_admission_refuses_invalid_selection_and_tight_budgets(monkeypatch):
    def forbidden_issue(*args, **kwargs):
        pytest.fail("material issued before admission")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden_issue)
    for limits, message in [
        ({"max_key_bytes_per_party": 146}, "material budget"),
        ({"max_material_body_bytes_per_party": 205}, "material budget"),
        ({"opened_element_budget": 1}, "opening budget"),
    ]:
        with pytest.raises(SharedMPCError, match=message):
            _prepare((2,) if "opened_element_budget" in limits else (1,), **limits)
    slots, _ = exact_probe_schedule([("floor", (1,), 16)], "hybrid_tree")
    for kwargs, message in [
        ({}, "invalid split-byte step schedule"),
        ({"wide_arithmetic": True, "packed_split_operations": frozenset({"other"})}, "scheduled 14- or 16-bit floors"),
    ]:
        with pytest.raises(SharedMPCError, match=message):
            prepare_wide_steps(uuid4().hex, _digest("graph"), [(slots, {})], packed_split_two_exchange=True, **kwargs)
    with pytest.raises(SharedMPCError, match="colliding opening identifiers"):
        prepare_wide_steps(
            uuid4().hex, _digest("graph"), [(slots, {"floor.wide.compose": (1,)})],
            wide_arithmetic=True, packed_split_operations=frozenset({"floor"}), packed_split_two_exchange=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ("padding", "replay", "operation-budget", "payload-budget", "cancel"))
async def test_packed_split_failure_burns_active_and_unused_material(failure):
    issued = _prepare((1,), for_delivery=True, unused=True)
    prepared = await _deliver(issued)
    limit = _split_payload_bytes(prepared.admission.session_id, "floor", 0, (1,), two_exchange=True)
    keys = [key for inventory in prepared.inventories for mask in inventory._wide_masks.values() for key in mask.keys]

    def tamper(payload):
        if failure == "padding" and b"truncate.wide.bits" in payload:
            frame = PeerFrame.unpack(payload, max_payload_bytes=limit)
            return replace(frame, payload=b"\x80").pack()
        return payload

    parties = _parties(
        prepared, tamper=tamper, maximum_operations=1 if failure == "operation-budget" else 4,
        max_payload_bytes=limit - 1 if failure == "payload-budget" else limit,
    )
    shares = prepared.dealer.split([-1], "input", scale=65536)
    try:
        if failure == "padding":
            # Inject malformed input independently at both holders. With no
            # third exchange the sender cannot learn how its frame arrived.
            socket = parties[1].peer.socket
            send = socket.send

            async def malformed(payload):
                await send(tamper(payload))

            socket.send = malformed
            with pytest.raises(ExceptionGroup) as exc:
                await _truncate(parties, shares, "floor", 16)
            assert any("comparison opening or key" in str(error) for error in exc.value.exceptions)
        elif failure == "cancel":
            entered = asyncio.Event()
            socket = parties[0].peer.socket
            send = socket.send

            async def blocked(payload):
                if b"truncate.wide.bits" in payload:
                    entered.set()
                    await asyncio.Future()
                await send(payload)

            socket.send = blocked
            operation = asyncio.create_task(_truncate(parties, shares, "floor", 16))
            await asyncio.wait_for(entered.wait(), timeout=1)
            operation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await operation
        else:
            if failure == "replay":
                await _truncate(parties, shares, "floor", 16)
            message = "unavailable or consumed" if failure == "replay" else "peer opening or operation limit"
            frames = 2 if failure == "replay" else 0
            for party, share in zip(parties, shares, strict=True):
                with pytest.raises(SharedMPCError, match=message):
                    await party.truncate(share, "floor", bits=16, signed_bound=10)
                assert party.peer.stats.sent_frames == frames
                if frames == 0:
                    assert party.peer.socket.uploaded_bytes == 0
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(inventory.remaining == 0 and not inventory._in_flight for inventory in prepared.inventories)
        assert all(key.expanded_bytes == 0 for key in keys)
    finally:
        for party in parties:
            await party.close()


@pytest.mark.asyncio
async def test_delivered_two_exchange_selector_keeps_tie_order_and_rejects_mode_mismatch():
    projected = np.arange(8, dtype=np.int64).reshape(4, 2)
    plan = _plan(4, 2, split_selector_levels=1, packed_split_two_exchange=True, projected_embeddings=projected)
    legacy = replace(plan, packed_split_two_exchange=False)
    assert "packed_split_two_exchange" not in legacy.graph_fields()
    assert _graph_digest(plan) != _graph_digest(legacy)
    with pytest.raises(SharedMPCError, match="requires split selector levels"):
        replace(plan, split_selector_levels=0)
    floors, moves = plan.schedule(_OPERATION)
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    issued = prepare_wide_steps(
        uuid4().hex, _graph_digest(plan), [(slots, moves)], wide_arithmetic=True,
        packed_split_operations=frozenset({slots[0].operation_id}),
        packed_split_two_exchange=True, for_delivery=True,
    )
    prepared = await _deliver(issued)
    parties = _parties(prepared)
    assert prepared.dependent_duplex_rounds == 5
    try:
        for party in parties:
            with pytest.raises(SharedMPCError, match="split comparison differs from admission"):
                legacy.check_single_opening(party, _OPERATION)
            assert party.peer.socket.uploaded_bytes == 0
        shares = prepared.dealer.split([[-plan.logit_bound, plan.logit_bound, -1, plan.logit_bound]], "logits")
        left, right = await asyncio.gather(*(plan.select(party, share, _OPERATION)
                                           for party, share in zip(parties, shares, strict=True)))
        state = parties[0].peer.state
        assert reconstruct_token(
            left.token, right.token, vocabulary_size=plan.candidates, expected_channel_id=state.channel_id,
            expected_commitment_digest=bytes.fromhex(state.commitment.digest),
            expected_generation_id=_OPERATION, consumed_generation_ids=set(),
        ) == 1
        np.testing.assert_array_equal(reconstruct(left.embedding, right.embedding).view(np.int64),
                                      plan.embeddings[None, 1:2])
        np.testing.assert_array_equal(reconstruct(left.projected_embedding, right.projected_embedding).view(np.int64),
                                      projected[None, 1:2])
        assert all(party.peer.stats.sent_frames == 5 and party.preprocessing.remaining == 0 for party in parties)
    finally:
        for party in parties:
            await party.close()
