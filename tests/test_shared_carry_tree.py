"""Balanced borrow reduction over authenticated, party-local MPC sessions."""

import asyncio
import hashlib
from math import prod

import numpy as np
import pytest

from pllm.runtime.shared_mpc import (
    PartyRuntime,
    PreprocessingBurnLedger,
    ReferenceDealer,
    SharedMPCError,
    reconstruct,
    ring_opening_payload_bytes,
)
from pllm.runtime.shared_norm import RMSNormApproximation
from pllm.runtime.shared_norm_probe import (
    _LocalSocket,
    exact_probe_schedule,
    prepare_exact_probe,
    run_shared_norm_probe,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import (
    SessionStatus,
    SharedPeerConnection,
    SharedSessionCommitment,
    SharedSessionState,
)


TREE = "fss_lowbits_tree_highbits"
SERIAL = "fss_lowbits_exact_highbits"


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _plan(shape, bits, method="hybrid_tree"):
    slots, carries = exact_probe_schedule((("floor", shape, bits),), method)
    dealer = ReferenceDealer("tree", opened_element_budget=prod(shape))
    return dealer, slots, carries


async def _setup(values, bits, method="hybrid_tree", *, max_elements=4096, max_payload=128 << 10):
    dealer, slots, carries = _plan(values.shape, bits, method)
    graph = _digest("graph")
    admission = dealer.admit_exact_session(graph, slots)
    entries = 1 + len(carries)
    inventories = tuple(LocalPreprocessingInventory("tree", party, capacity=entries) for party in (0, 1))
    issued = prepare_exact_probe(dealer, inventories, slots, {}, carries)
    for inventory in inventories:
        inventory.bind_exact_admission(admission)
    inputs = dealer.split(values, "input", scale=2 << bits)
    q0, q1 = asyncio.Queue(), asyncio.Queue()
    sockets = _LocalSocket(q0, q1), _LocalSocket(q1, q0)
    fingerprints = _digest("zero"), _digest("one")
    commitment = SharedSessionCommitment(
        "tree", "model", _digest("model"), graph, _digest("scale"), fingerprints,
        entries + 1, schedule_digest=admission.schedule_digest,
    )
    parties = tuple(
        SharedComputeParty(
            PartyRuntime("tree", i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
            SharedPeerConnection(
                SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=max_payload,
                authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=2,
            ),
            inventories[i], max_opening_elements=max_elements,
            truncation=TREE if method == "hybrid_tree" else SERIAL,
        )
        for i in (0, 1)
    )
    return parties, inputs, carries, issued, admission


async def _truncate(parties, inputs, bits, *, signed_bound=(1 << 62) - 1, return_exceptions=False):
    return await asyncio.gather(
        *(party.truncate(value, "floor", bits=bits, signed_bound=signed_bound)
          for party, value in zip(parties, inputs, strict=True)),
        return_exceptions=return_exceptions,
    )


@pytest.mark.parametrize(("bits", "lane_batches"), [
    (10, ()), (11, (2, 1)), (15, (4, 3, 1)), (16, (4, 3, 1, 1)), (19, (6, 5, 1, 1)),
    (62, (27, 27, 13, 5, 3, 1)),
])
def test_tree_signed_floors_and_wire_accounting(bits, lane_batches):
    async def run():
        divisor = 1 << bits
        gap = (1 << 62) - 1
        values = np.array([
            -gap, -min(divisor + 1, gap), -min(divisor, gap), -(divisor - 1), -1,
            0, 1, divisor - 1, min(divisor, gap), min(divisor + 1, gap), gap, -19, 17, -256, 255,
        ], dtype=np.int64).reshape(3, 5)
        parties, inputs, carries, issued, admission = await _setup(values, bits)
        try:
            assert tuple(carries) == tuple(f"floor.carry.tree.{i}" for i in range(len(lane_batches)))
            assert tuple(carries.values()) == tuple((lanes, *values.shape) for lanes in lane_batches)
            assert admission.slots[0].method == ("fss" if bits <= 10 else "hybrid_tree")
            masks = [party.preprocessing._fss_masks["floor"] for party in parties]
            results = await _truncate(parties, inputs, bits)
            assert all(value.scale == 2 for value in results)
            np.testing.assert_array_equal(reconstruct(*results).view(np.int64), values // divisor)

            lanes = values.size
            products = lanes * sum(lane_batches)
            low = bits if bits <= 10 else 8
            key_bytes = lanes * (17 + 17 * low)
            body_bytes = key_bytes + lanes * (33 + 8 * (bits - low)) + 24 * products
            assert admission.total_opened_elements == lanes  # Mask openings only.
            assert admission.per_party_material_body_bytes == body_bytes
            for party, material, mask in zip(parties, issued, masks, strict=True):
                assert material.carry_triples == products
                assert material.body_bytes == body_bytes
                assert material.key_bytes == key_bytes == admission.per_party_key_bytes
                assert party.preprocessing.remaining == 0
                assert all(key.expanded_bytes == 0 for key in mask.comparison_keys)
                assert party.peer.stats.sent_frames == party.peer.stats.received_frames == 2 + len(lane_batches)
                stats = party.runtime.stats
                assert stats.multiplication_rounds == len(lane_batches)
                assert stats.opened_elements == lanes + 2 * products
                inner_bytes = ring_opening_payload_bytes(
                    "tree", "floor", party.runtime.party, values.shape, multiply=False,
                ) + (lanes + 7) // 8 + sum(
                    ring_opening_payload_bytes("tree", name, party.runtime.party, dims, multiply=True)
                    for name, dims in carries.items()
                )
                assert stats.uploaded_bytes == stats.downloaded_bytes == inner_bytes
                assert party.peer.stats.uploaded_bytes > inner_bytes
            if bits == 16:
                errors = await _truncate(parties, inputs, bits, return_exceptions=True)
                assert all(isinstance(exc, SharedMPCError) and "incomplete" in str(exc) for exc in errors)
                assert all(p.peer.state.status is SessionStatus.ABORTED for p in parties)
                assert all(p.peer.stats.sent_frames == 6 for p in parties)
        finally:
            await asyncio.gather(*(party.peer.close() for party in parties))

    asyncio.run(run())


def test_tree_schedule_admits_exact_material_and_rejects_serial_binding():
    dealer, slots, carries = _plan((5,), 16)
    _, serial = exact_probe_schedule((("floor", (5,), 16),), "hybrid")
    graph = _digest("graph")
    body = 5 * (153 + 33 + 8 * 8 + 24 * 9)
    with pytest.raises(SharedMPCError, match="material body budget"):
        dealer.admit_exact_session(graph, slots, max_material_body_bytes_per_party=body - 1)
    admission = dealer.admit_exact_session(graph, slots, max_material_body_bytes_per_party=body)
    assert admission.per_party_material_body_bytes == body
    other = ReferenceDealer(dealer.session_id, opened_element_budget=5)
    serial_slots, _ = exact_probe_schedule((("floor", (5,), 16),), "hybrid")
    assert other.admit_exact_session(graph, serial_slots).schedule_digest != admission.schedule_digest
    with pytest.raises(SharedMPCError, match="admitted slot"):
        dealer.fss_truncation_masks((5,), "floor", bits=16, low_bits=8)
    inventories = tuple(LocalPreprocessingInventory("tree", i, capacity=9) for i in (0, 1))
    with pytest.raises(SharedMPCError, match="prepared tree carry schedule"):
        prepare_exact_probe(dealer, inventories, slots, {}, serial)
    assert all(inventory.remaining == 0 for inventory in inventories)
    masks = dealer.fss_truncation_masks((5,), "floor", bits=16, low_bits=8, carry_tree=True)
    inventory = inventories[0]
    inventory.add_fss_truncation("floor", masks[0])
    name, dims = next(iter(carries.items()))
    inventory.add_triple(name, dealer.multiplication_triples(dims[1:], name)[0])
    with pytest.raises(SharedMPCError, match="high-bit carry material"):
        inventory.bind_exact_admission(admission)
    assert inventory.exact_admission is None
    inventory.cancel()
    assert all(key.expanded_bytes == 0 for key in masks[0].comparison_keys)


def test_rmsnorm_probe_matches_serial_hybrid_with_one_fewer_exchange():
    async def run():
        rows = np.array([[-256, 255, 247, -242, 253, -249, 256, -239]], dtype=np.int64)
        config = RMSNormApproximation(
            weight=np.array([298, -173, 361, 0, 92, 306, -249, 180], dtype=np.int64),
            intercept=384, slope=-128, epsilon=128, scale=256,
            minimum_statistic=128, maximum_statistic=400, maximum_sampled_relative_error=0.12,
        )
        serial, tree = [
            await run_shared_norm_probe(rows, config, signed_bound=256, truncation=method, refine_inverse=True)
            for method in ("hybrid", "hybrid_tree")
        ]
        assert serial.exact_matches == tree.exact_matches == rows.size
        assert serial.rmse == tree.rmse
        assert serial.shift_widths == tree.shift_widths
        assert tree.shift_methods == ("fss", "hybrid_tree", *("fss",) * 6)
        assert tree.carry_triples_per_party == serial.carry_triples_per_party == 3
        assert tree.material_body_bytes_per_party == serial.material_body_bytes_per_party
        assert tree.dependent_rounds == serial.dependent_rounds - 1
        assert tree.material_entries_per_party == serial.material_entries_per_party - 1

    asyncio.run(run())


@pytest.mark.parametrize(("max_elements", "max_payload", "signed_bound", "message"), [
    (19, 4096, 2**61, "opening exceeds"),
    (128, ring_opening_payload_bytes("tree", "floor.carry.tree.0", 0, (4, 5), multiply=True) - 1,
     2**61, "opening exceeds"),
    (128, 4096, 2**62, "strict signed gap"),
])
def test_tree_preflight_burns_invalid_session_before_any_online_frame(
    max_elements, max_payload, signed_bound, message,
):
    async def run():
        parties, inputs, _, _, _ = await _setup(
            np.arange(5, dtype=np.int64), 16, max_elements=max_elements, max_payload=max_payload,
        )
        try:
            with pytest.raises(SharedMPCError, match="differs from tree session admission"):
                p = parties[0]
                SharedComputeParty(p.runtime, p.peer, p.preprocessing, max_opening_elements=128, truncation=SERIAL)
            errors = await _truncate(parties, inputs, 16, signed_bound=signed_bound, return_exceptions=True)
            assert all(isinstance(exc, SharedMPCError) and message in str(exc) for exc in errors)
            assert all(p.peer.state.status is SessionStatus.ABORTED for p in parties)
            assert all(p.peer.stats.sent_frames == p.runtime.stats.opened_elements == 0 for p in parties)
            assert all(p.preprocessing.remaining == 0 for p in parties)
        finally:
            await asyncio.gather(*(party.peer.close() for party in parties))

    asyncio.run(run())


def test_tree_mid_reduction_rejects_bad_opening_and_burns_unused_levels(monkeypatch):
    async def run():
        parties, inputs, _, _, _ = await _setup(np.arange(5, dtype=np.int64), 16)
        try:
            masks = [p.preprocessing._fss_masks["floor"] for p in parties]
            exchange = SharedPeerConnection.exchange

            async def corrupt(peer, kind, name, payload):
                reply = await exchange(peer, kind, name, payload)
                return b"" if name == "floor.carry.tree.1" else reply

            monkeypatch.setattr(SharedPeerConnection, "exchange", corrupt)
            errors = await _truncate(parties, inputs, 16, return_exceptions=True)
            assert all(isinstance(exc, SharedMPCError) and "opening frame" in str(exc) for exc in errors)
            for party, mask in zip(parties, masks, strict=True):
                assert party.peer.state.status is SessionStatus.ABORTED
                assert party.peer.stats.sent_frames == 4
                assert party.runtime.stats.multiplication_rounds == 1
                assert party.preprocessing.remaining == 0
                assert all(key.expanded_bytes == 0 for key in mask.comparison_keys)
                with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                    party.preprocessing.take_multiplication("tree", "floor.carry.tree.3", (1, 5), party.runtime.party)
        finally:
            await asyncio.gather(*(party.peer.close() for party in parties))

    asyncio.run(run())
