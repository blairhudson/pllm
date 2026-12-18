import asyncio
from itertools import product
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_gate_fusion_probe import run_shared_gate_fusion_probe
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_gate_fusion import gate_activation_slot
from pllm.runtime.shared_indexed import IndexedLookupSchedule, IndexedPartyInventory, issue_indexed_slot
from pllm.runtime.shared_mlp import network_mlp_schedule
from pllm.runtime.shared_mpc import ExactSessionAdmission, PartyRuntime, PublicQuantizedMatrix, ReferenceDealer
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket
from pllm.runtime.shared_party import LocalPreprocessingInventory, NetworkSharedMLP, SharedComputeParty
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState


@pytest.mark.parametrize("method", ["dense", "interval"])
def test_fixture_projection_extrema_and_entire_raw_to_activation_domain(method):
    plan, _ = sustained_fixture(decisions=32)
    for layer, (raw_bound, low, high) in zip(plan.feedback.layers, [(1578, -99, 98), (1848, -58, 57)], strict=True):
        matrix = layer.mlp.gate_matrix
        hidden_bound, scale = layer.bounds[-1], layer.attention.scale
        slot = gate_activation_slot(matrix, (1, 3, 4), hidden_bound=hidden_bound, scale=scale, prefix="mlp",
                                    method=method)
        row = slot.rows[0]
        # Both extrema are attained at signed corners; no sample-based clipping.
        corners = np.asarray(list(product((-hidden_bound, hidden_bound), repeat=4)))
        raw_corners = (corners @ matrix.coefficients.T) * matrix.row_multipliers
        assert (raw_corners.min(), raw_corners.max()) == (-raw_bound, raw_bound)
        assert (row.origin, row.origin + len(row.values) - 1) == (low, high)
        assert len(row.values) <= row.domain
        for raw in range(-raw_bound, raw_bound + 1):
            gate = raw // matrix.scale
            assert row.values[gate - row.origin] == (gate**2 + 2 * scale * gate) // (4 * scale)
        assert row.values[-1 - low] == -1
        assert row.values[-low] == 0


@pytest.mark.parametrize("method", ["dense", "interval"])
@pytest.mark.asyncio
async def test_delivered_lookup_all_signed_codes_and_replay(method):
    # Asymmetric interval, nonunit row multiplier, domain padded with unused codes.
    matrix = PublicQuantizedMatrix(np.array([[-1, 1]], dtype=np.int8), np.array([3]), 4)
    values = np.arange(-20, 20, dtype=np.int64)
    slot = gate_activation_slot(matrix, (len(values), 2), hidden_bound=13, scale=64, prefix="mlp", method=method)
    assert len(slot.rows[0].values) == len(values)
    assert slot.rows[0].origin == values[0]
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384 - slot.elements)
    schedule = IndexedLookupSchedule("a" * 64, ((slot,),))
    schedule.residual_budget(opened_elements=16_384, key_bytes=2 << 20, body_bytes=8 << 20)
    admission = ExactSessionAdmission(dealer.session_id, schedule.graph_digest, "0" * 64, 0, 0, ())
    indexed = tuple(IndexedPartyInventory(admission, i, schedule) for i in (0, 1))
    issue_indexed_slot(slot, indexed)
    names = ("a" * 64, "b" * 64)
    commitment = SharedSessionCommitment(dealer.session_id, "gate-fusion-test", names[0], schedule.graph_digest,
                                         names[0], names, 2, admission.schedule_digest)
    queues = asyncio.Queue(), asyncio.Queue()
    parties = []
    for i, source in enumerate(indexed):
        source.seal()
        stock = LocalPreprocessingInventory(dealer.session_id, i, capacity=2)
        stock.bind_exact_admission(admission)
        stock._bind_indexed(source)
        peer = SharedPeerConnection(
            SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
            max_payload_bytes=128 << 10, authenticated_peer_fingerprint=names[1 - i], timeout_seconds=3,
        )
        parties.append(SharedComputeParty(PartyRuntime(dealer.session_id, i), peer, stock,
                                         max_opening_elements=16_384, truncation="fss"))
    try:
        shares = dealer.split(values.reshape(slot.shape), "gate", scale=64)
        outputs = await asyncio.gather(*(party.lookup_indexed(share, slot) for party, share in zip(parties, shares)))
        expected = np.array([(int(g)**2 + 128 * int(g)) // 256 for g in values], dtype=np.int64)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64).reshape(-1), expected)
        assert all(o.scale == 64 for o in outputs)
        assert all(p.runtime.stats.opened_elements == values.size for p in parties)
        assert all(p.peer.stats.sent_frames == p.peer.stats.received_frames == 1 for p in parties)
        assert all(p.preprocessing.remaining == 0 for p in parties)
        # The complete MLP refuses before opening gate/up if the slot has burned.
        layer = sustained_fixture(decisions=2)[0].feedback.layers[0]
        hidden, _ = dealer.split(np.zeros((1, 3, 4), np.int64), "input", scale=layer.attention.scale)
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await NetworkSharedMLP(parties[0], layer.mlp, prefix="mlp").run(
                hidden, hidden_bound=layer.bounds[-1], batch_gate_up=True, gate_fusion=method,
            )
        assert parties[0].peer.state.status is SessionStatus.ABORTED
        assert parties[0].peer.stats.sent_frames == 1
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()


def test_schedule_reuses_packed_projection_and_enforces_domain_and_budget():
    layer = sustained_fixture(decisions=16)[0].feedback.layers[0]
    options = dict(hidden_bound=layer.bounds[-1], scale=layer.attention.scale, prefix="mlp", batch_gate_up=True)
    baseline, core, empty = network_mlp_schedule(layer.mlp, (1, 3, 4), **options)
    fused, fused_core, slot = network_mlp_schedule(layer.mlp, (1, 3, 4), gate_fusion="dense", **options)
    assert empty is None
    assert fused == [op for op in baseline if op[0] != "mlp.activation_truncate"]
    assert list(fused_core) == ["mlp.gate_product"]
    assert core["mlp.gate_square"] == fused_core["mlp.gate_product"] == (1, 3, 6)
    assert slot.elements == 18
    with pytest.raises(SharedMPCError, match="domain limit"):
        gate_activation_slot(PublicQuantizedMatrix.unit(np.array([[1]], dtype=np.int8)), (1, 1),
                             hidden_bound=512, scale=1024, prefix="mlp", method="dense")
    for rows in (1000, 2731):
        with pytest.raises(SharedMPCError, match="aggregate|too large"):
            _, _, oversized = network_mlp_schedule(layer.mlp, (rows, 4), gate_fusion="dense", **options)
            CycleLookups.bind("0" * 64, [(oversized,)], [((), {}, {})])


@pytest.mark.asyncio
async def test_matched_mlp_kernels_open_exactly_the_admitted_schedule():
    report = await run_shared_gate_fusion_probe(decisions=2)
    baseline, dense, interval = report["arms"]
    assert len({arm["outputs_sha256"] for arm in report["arms"]}) == 1
    assert [arm["peer_exchanges_by_pair"] for arm in report["arms"]] == [[12], [10], [10]]
    assert dense["opened_ring_elements_per_party"] == interval["opened_ring_elements_per_party"]
    assert baseline["opened_ring_elements_per_party"] - interval["opened_ring_elements_per_party"] == 72
    assert baseline["floor_and_lookup_elements"] == interval["floor_and_lookup_elements"]
    assert interval["key_bytes_per_party"] < baseline["key_bytes_per_party"] < dense["key_bytes_per_party"]
