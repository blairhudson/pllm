import asyncio
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.runtime.shared_carry_floor import CarryFloor
from pllm.runtime.shared_mlp import CARRY_GATE_FUSION, network_mlp_schedule
from pllm.runtime.shared_mlp_fusion import run_mlp_with_carry_floors
from pllm.runtime.shared_mpc import PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule, prepare_exact_probe
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection, SharedSessionCommitment, SharedSessionState


def _party_pair(floors, core, *, opening_limit=16_384):
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384)
    slots, carries = exact_probe_schedule(floors, "beaver")
    names = ("a" * 64, "b" * 64)
    admission = dealer.admit_exact_session(names[0], slots) if slots else None
    rounds = len(slots) + len(core) + len(carries)
    commitment = SharedSessionCommitment(
        dealer.session_id, "carry-floor", names[0], names[0], names[0], names, rounds,
        admission.schedule_digest if admission else None,
    )
    queues = (asyncio.Queue(), asyncio.Queue())
    stocks = tuple(LocalPreprocessingInventory(dealer.session_id, index, capacity=rounds) for index in range(2))
    prepare_exact_probe(dealer, stocks, slots, core, carries)
    parties = []
    for index, stock in enumerate(stocks):
        if admission:
            stock.bind_exact_admission(admission)
        peer = SharedPeerConnection(
            SharedSessionState(commitment, party=index), _LocalSocket(queues[index], queues[1 - index]),
            max_payload_bytes=128 << 10, authenticated_peer_fingerprint=names[1 - index], timeout_seconds=3,
        )
        parties.append(SharedComputeParty(
            PartyRuntime(dealer.session_id, index), peer, stock,
            max_opening_elements=opening_limit, truncation="exact" if admission else "probabilistic",
        ))
    return dealer, parties, rounds


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bits", "bound", "values"),
    [(3, 31, list(range(-31, 32))), (9, 3, list(range(-3, 4))),
     (62, (1 << 62) - 1, [-(1 << 62) + 1, -257, -1, 0, 1, 257, (1 << 62) - 1])],
)
async def test_carry_floor_matches_signed_integer_oracle(bits, bound, values):
    clear = np.array(values, dtype=np.int64)
    floor = CarryFloor("floor", clear.shape, bits, bound)
    dealer, parties, rounds = _party_pair([], floor.products())
    try:
        shares = dealer.split(clear, "input", scale=256 << bits)
        outputs = await asyncio.gather(*(floor.run(party, share) for party, share in zip(parties, shares, strict=True)))
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), clear >> bits)
        assert all(output.scale == 256 for output in outputs)
        assert all(p.preprocessing.remaining == 0 and p.peer.stats.sent_frames == rounds for p in parties)
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()


def _mlp_case():
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=4, candidates=256, single_opening=True)
    layer = plan.layers[1]
    options = dict(hidden_bound=92, scale=layer.attention.scale, prefix="mlp", batch_gate_up=True)
    hidden = np.random.default_rng(23).integers(-92, 93, size=(1, 7, 16), dtype=np.int64)
    return layer.mlp, options, hidden


@pytest.mark.asyncio
async def test_carry_mlp_matches_original_three_projection_and_two_activation_floors():
    weights, options, hidden = _mlp_case()
    floors, core, lookup = network_mlp_schedule(weights, hidden.shape, **options, gate_fusion=CARRY_GATE_FUSION)
    assert floors == [("mlp.down_quantize.truncate", (1, 7, 16), 2)]
    assert lookup is None
    dealer, parties, rounds = _party_pair(floors, core)
    try:
        scale = options.pop("scale")
        shares = dealer.split(hidden, "input", scale=scale)
        outputs = await asyncio.gather(*(
            run_mlp_with_carry_floors(party, weights, share, **options)
            for party, share in zip(parties, shares, strict=True)
        ))
        gate = hidden @ weights.gate.T // weights.gate_scale
        up = hidden @ weights.up.T // weights.up_scale
        activation = (2 * scale * gate + gate**2) // (4 * scale)
        product = activation * up // scale
        expected = product @ weights.down.T // weights.down_scale
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert all(output.scale == scale for output in outputs)
        assert all(p.preprocessing.remaining == 0 and p.peer.stats.sent_frames == rounds for p in parties)
        with pytest.raises(SharedMPCError, match="unavailable or consumed"):
            await run_mlp_with_carry_floors(parties[0], weights, shares[0], **options)
        assert parties[0].peer.stats.sent_frames == rounds
        assert parties[0].peer.state.status is SessionStatus.ABORTED
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()


@pytest.mark.asyncio
async def test_carry_mlp_rejects_range_and_peer_limit_before_opening():
    weights, options, hidden = _mlp_case()
    with pytest.raises(SharedMPCError, match="eligible batched folded"):
        network_mlp_schedule(weights, hidden.shape, **dict(options, hidden_bound=180), gate_fusion=CARRY_GATE_FUSION)
    floors, core, _ = network_mlp_schedule(weights, hidden.shape, **options, gate_fusion=CARRY_GATE_FUSION)
    dealer, parties, _ = _party_pair(floors, core, opening_limit=100)
    try:
        shares = dealer.split(hidden, "input", scale=options.pop("scale"))
        with pytest.raises(SharedMPCError, match="peer opening bounds"):
            await run_mlp_with_carry_floors(parties[0], weights, shares[0], **options)
        assert parties[0].peer.stats.sent_frames == 0
        assert parties[0].preprocessing.remaining == 0
        assert parties[0].peer.state.status is SessionStatus.ABORTED
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()
