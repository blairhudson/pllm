"""Byte-exact representation, packed delivery, and short-floor admission."""

import hashlib
import secrets
from contextlib import nullcontext
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from pllm.runtime import shared_wide
from pllm.runtime.shared_adaptive import AdaptiveComparisonPolicy, adaptive_comparison_policy
from pllm.runtime.shared_compact_fss import (
    ArithmeticComparisons, arithmetic_key_bytes, issue_arithmetic_comparisons,
)
from pllm.runtime.shared_compact_prep import _Cursor, _DIGEST_BYTES, _HEADER
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_floor_pack import pack_floor_keys, packed_floor_key_bytes, unpack_floor_keys
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule

from test_shared_wide_truncation import _parties, _truncate


@pytest.mark.parametrize("bits", range(1, 11))
def test_lossless_roundtrip_and_unchanged_comparison_for_every_query(bits):
    queries = np.arange(1 << bits, dtype=np.uint64)
    points = np.roll(queries, 1)
    for party, key in enumerate(issue_arithmetic_comparisons(points, bits)):
        raw = key._take_body()
        packed = pack_floor_keys(raw, bits, len(points))
        assert len(packed) == len(raw) - (len(points) * bits * 3) // 4
        assert unpack_floor_keys(packed, bits, len(points)) == raw
        cursor = _Cursor(memoryview(packed))
        holder = ArithmeticComparisons.read_delivery(cursor.take, bits, len(points), party, packed_controls=True)
        assert not cursor.remaining
        expected = ArithmeticComparisons(raw, bits, party).compare_once(queries)
        np.testing.assert_array_equal(holder.compare_once(queries), expected)
        with pytest.raises(SharedMPCError, match="incomplete"):
            holder.compare_once(queries)


@pytest.mark.parametrize("lanes", [1, 2, 3, 7, 257])
def test_tail_padding_and_every_non_control_byte(lanes):
    bits = 5
    raw = bytearray(secrets.token_bytes(lanes * arithmetic_key_bytes(bits)))
    for lane in range(lanes):
        for level in range(bits):
            index = lane * arithmetic_key_bytes(bits) + 40 + 25 * level
            raw[index] &= 3
    packed = pack_floor_keys(bytes(raw), bits, lanes)
    assert len(packed) == 144 * lanes + (5 * lanes + 3) // 4
    assert unpack_floor_keys(packed, bits, lanes) == raw
    for malformed in (packed[:-1], packed + b"\0", packed[:-1] + bytes([packed[-1] | 0x80])):
        with pytest.raises(SharedMPCError, match="length|padding"):
            unpack_floor_keys(malformed, bits, lanes)
    raw[40] = 4
    with pytest.raises(SharedMPCError, match="control word"):
        pack_floor_keys(bytes(raw), bits, lanes)


def _prepare(shape, *, packed, bits=5, session=None, **limits):
    slots, _ = exact_probe_schedule((("floor", shape, bits),), "hybrid_tree")
    stages = [(slots, {})]
    wide = bits == 16
    with adaptive_comparison_policy(
        AdaptiveComparisonPolicy(), global_schedule=GlobalFloorSchedule.from_wide_steps(stages, wide_arithmetic=wide),
    ):
        return shared_wide.prepare_wide_steps(
            session or uuid4().hex, hashlib.sha256(b"floor-pack-test").hexdigest(), stages,
            adaptive_comparisons=True, wide_arithmetic=wide, pack_short_controls=packed and not wide,
            pack_wide_controls=packed and wide, for_delivery=True, **limits,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("bits", [5, 16])
async def test_delivery_at_packed_cap_executes_signed_floor_and_burns(native, bits):
    divisor = 1 << bits
    values = np.array(
        [-(1 << 62) + 1, -divisor - 1, -divisor, -1, 0, divisor - 1, divisor, (1 << 62) - 1],
        dtype=np.int64,
    )
    keys = packed_floor_key_bytes(bits, values.size)
    body = keys + values.nbytes * 3
    limits = dict(max_key_bytes_per_party=keys, max_material_body_bytes_per_party=body)
    if bits == 16:
        with pytest.raises(SharedMPCError, match="material budget"):
            _prepare(values.shape, bits=bits, packed=False, **limits)
    else:
        control = _prepare(values.shape, bits=bits, packed=False, **limits)
        assert control.dependent_duplex_rounds == 2
        for inventory in control.inventories:
            inventory.cancel()
    with NativeArithmeticExecutor(threads=2).activate() if native else nullcontext():
        issued = _prepare(values.shape, bits=bits, packed=True, **limits)
        assert issued.dependent_duplex_rounds == 1
        assert issued.admission.per_party_key_bytes == issued.steps[0].material.key_bytes == keys
        assert issued.admission.per_party_material_body_bytes == issued.steps[0].material.body_bytes == body
        dealer_keys = tuple(inventory._direct["floor"]._comparison_table for inventory in issued.inventories)
        assert all(key.nbytes == keys for key in dealer_keys)
        packets = packetize_wide_preparation(issued)
        assert all(key.nbytes == 0 for key in dealer_keys)
        inventories = []
        for party, packet in enumerate(packets):
            async def deliver(record):
                assert len(record) == body + _HEADER.size + _DIGEST_BYTES
                return record

            await packet.deliver(issued.admission.session_id, party, deliver)
            footprint = packet.prepare_offline()
            assert footprint.body_bytes == body
            assert footprint.point_key_body_bytes == keys
            assert footprint.comparison_table_bytes == 0
            inventories.append(packet.take_inventory())
            with pytest.raises(SharedMPCError, match="consumed"):
                packet.take_inventory()
        records = tuple(inventory._direct["floor"]._comparison_table for inventory in inventories)
        ready = replace(issued, inventories=tuple(inventories))
        parties = _parties(ready)
        shares = issued.dealer.split(values, "input", scale=divisor)
        outputs = await _truncate(parties, shares, "floor", bits)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), values // divisor)
        assert all(p.peer.stats.sent_frames == 1 and p.preprocessing.remaining == 0 for p in parties)
        assert all(key.nbytes == 0 for key in records)
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await parties[0].truncate(shares[0], "floor", bits=bits, signed_bound=(1 << 62) - 1)
        await parties[1].close()


@pytest.mark.parametrize("bits", [5, 16])
def test_pack_changes_commitment_even_with_identical_exchange_schedule(bits):
    session = uuid4().hex
    limits = dict(max_key_bytes_per_party=7 * arithmetic_key_bytes(bits))
    legacy = _prepare((7,), bits=bits, packed=False, session=session, **limits)
    packed = _prepare((7,), bits=bits, packed=True, session=session, **limits)
    try:
        assert legacy.dependent_duplex_rounds == packed.dependent_duplex_rounds == 1
        assert legacy.admission.schedule_digest != packed.admission.schedule_digest
        assert legacy.admission.slots[0].method != packed.admission.slots[0].method
        assert legacy.admission.per_party_key_bytes - packed.admission.per_party_key_bytes == 7 * bits * 3 // 4
    finally:
        for inventory in (*legacy.inventories, *packed.inventories):
            inventory.cancel()


@pytest.mark.parametrize(("shape", "limits", "error"), [
    ((16_385,), {}, "opening budget"),
    ((1,), {"max_key_bytes_per_party": 1}, "material budget"),
    ((1,), {"max_material_body_bytes_per_party": 1}, "material budget"),
])
def test_packed_schedule_refuses_before_issuance(monkeypatch, shape, limits, error):
    def forbidden(*args, **kwargs):
        pytest.fail("issued a short floor before admission")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden)
    with pytest.raises(SharedMPCError, match=error):
        _prepare(shape, packed=True, **limits)
