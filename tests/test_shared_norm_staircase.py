import asyncio
from dataclasses import replace
from math import prod
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_feedback_probe import _feedback_fixture
from pllm.metrics.shared_layer_probe import _fixture
from pllm.runtime.shared_mpc import (
    PartyRuntime,
    PreprocessingBurnLedger,
    ReferenceDealer,
    SharedMPCError,
    reconstruct,
)
from pllm.runtime.shared_norm import NetworkSharedRMSNorm
from pllm.runtime.shared_norm_probe import (
    _LocalSocket,
    _digest,
    exact_probe_schedule,
    norm_oracle,
    prepare_exact_probe,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState


async def _local_norm(rows, norm, signed_bound, *, staircase, method, peer_limit=16_384):
    shape = rows.shape
    floors = norm.exact_truncation_schedule(
        shape, signed_bound, prefix="norm", refine_inverse=True, staircase=staircase,
    )
    products = {"norm.square": shape, "norm.normalize": shape}
    if not staircase:
        for stage in ("square", "statistic", "update"):
            products[f"norm.newton_{stage}"] = (*shape[:-1], 1)
    slots, carries = exact_probe_schedule(floors, method)
    entries = len(slots) + len(products) + len(carries)
    rounds = entries + sum(slot.method != "beaver" for slot in slots)
    session = uuid4().hex
    digest = _digest(repr((norm, signed_bound, floors, staircase)))
    dealer = ReferenceDealer(session, opened_element_budget=16_384)
    admission = dealer.admit_exact_session(digest, slots)
    inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries) for i in (0, 1))
    issued = prepare_exact_probe(dealer, inventories, slots, products, carries)
    assert issued[0] == issued[1]
    for inventory in inventories:
        inventory.bind_exact_admission(admission)
    assert issued[0].body_bytes == admission.per_party_material_body_bytes + 24 * sum(
        prod(dims) for dims in products.values()
    )
    fingerprints = (_digest("staircase-party-0"), _digest("staircase-party-1"))
    commitment = SharedSessionCommitment(
        session, "norm-staircase-test", digest, digest, digest, fingerprints, rounds,
        admission.schedule_digest,
    )
    incoming, outgoing = asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1)
    sockets = (_LocalSocket(incoming, outgoing), _LocalSocket(outgoing, incoming))
    peers = tuple(SharedPeerConnection(
        SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 << 10,
        authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
    ) for i in (0, 1))
    truncation = {"beaver": "exact", "fss": "fss", "hybrid": "fss_lowbits_exact_highbits"}
    parties = tuple(SharedComputeParty(
        PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
        peers[i], inventories[i], max_opening_elements=peer_limit, truncation=truncation[method],
    ) for i in (0, 1))
    try:
        shares = dealer.split(rows, "input", scale=norm.scale)
        runners = [NetworkSharedRMSNorm(
            party, norm, prefix="norm", refine_inverse=True, staircase=staircase,
        ) for party in parties]
        if max(prod(dims) for _, dims, _ in floors) > peer_limit:
            with pytest.raises(SharedMPCError, match="peer opening limit"):
                await runners[0].run(shares[0], signed_bound=signed_bound)
            assert peers[0].stats.sent_frames == 0
            assert sockets[0].uploaded_bytes == 0
            assert inventories[0].remaining == entries
            return
        outputs = await asyncio.gather(*(runner.run(share, signed_bound=signed_bound)
                                        for runner, share in zip(runners, shares, strict=True)))
        for output, party, material in zip(outputs, parties, issued, strict=True):
            assert output.shape == shape
            assert output.scale == norm.scale
            assert party.peer.stats.sent_frames == party.peer.stats.received_frames == rounds
            assert party.preprocessing.remaining == 0
            assert party.runtime.stats.opened_elements == material.masks + 2 * (
                material.core_triples + material.carry_triples
            )
        expected, _ = norm_oracle(rows.reshape(-1, shape[-1]), norm, True)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected.reshape(shape))
        return rounds, issued[0].body_bytes
    finally:
        for inventory in inventories:
            inventory.cancel()
        for peer in peers:
            await peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("weight", "remaining_bits"), [
    ([256, -240, 224, 0], 4), ([256, -256, 0, 512], 0), ([255, -241, 0, 1], 8),
])
async def test_cancel_weight_factor_keeps_signed_floors_and_output_scale(weight, remaining_bits):
    norm = replace(_fixture(True)[0].before_attention, weight=np.array(weight), cancel_weight_factor=True)
    rows = np.array([[-79, 77, -49, 80], [3, -5, 7, -9]], dtype=np.int64)
    floors = norm.exact_truncation_schedule(rows.shape, 80, prefix="norm", refine_inverse=True, staircase=True)
    assert [bits for name, _, bits in floors if name == "norm.weight_truncate"] == (
        [remaining_bits] if remaining_bits else []
    )
    await _local_norm(rows, norm, 80, staircase=True, method="hybrid")


def test_staircase_output_bound_covers_negative_floors_and_full_statistic_domain():
    norm = replace(_fixture(True)[0].before_attention, weight=np.array([-257, 3, 0, 240]))
    # Independent integer replay, including sums that may be unreachable by square inputs.
    for limit in (1, 15, 16, 80, 99, 124):
        largest = 0
        for total in range(4 * (limit**2 // 256) + 1):
            stat = 256 + total // 4
            initial = 352 + (-96 * stat) // 256
            inverse = initial * (768 - stat * (initial**2 // 256) // 256) // 512
            for x in (-limit, limit):
                for weight in norm.weight:
                    largest = max(largest, abs((x * inverse // 256) * int(weight) // 256))
        assert largest <= norm.staircase_output_bound(limit) <= limit + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["beaver", "hybrid", "fss"])
async def test_staircase_peer_oracle_boundaries_and_material(method):
    norm = _fixture(True)[0].before_attention
    rows = np.array([
        [-15, 0, 15, 0],       # Sum 0, despite nonzero inputs.
        [-16, 16, -16, 0],    # Sum 3, below first threshold.
        [-16, 16, -16, 16],   # Sum 4, at first threshold.
        [-23, 16, -16, 16],   # Sum 5, above first threshold.
        [-80, 80, -80, 80],   # Sum 100, at upper endpoint and last threshold.
    ], dtype=np.int64).reshape(1, 5, 4)
    staircase = await _local_norm(rows, norm, 80, staircase=True, method=method)
    legacy = await _local_norm(rows, norm, 80, staircase=False, method=method)
    print(f"local {method}: exchanges/material bytes per party {legacy} -> {staircase}")
    assert (legacy[0], staircase[0]) == ((72, 33) if method == "beaver" else (21, 10))
    assert staircase[1] > legacy[1]


@pytest.mark.asyncio
async def test_staircase_zero_domain_and_non_power_of_two_width():
    norm = _fixture(True)[0].before_attention
    rows = np.array([[-15, 0, 15, 0], [-15, 15, 15, 15]], dtype=np.int64)
    assert (await _local_norm(rows, norm, 15, staircase=True, method="hybrid"))[0] == 8
    norm = replace(norm, weight=np.array([-256, 255, -128], dtype=np.int64))
    rows = np.array([[-80, 80, -80], [65, -67, 71], [-16, -16, -23]], dtype=np.int64)
    await _local_norm(rows, norm, 80, staircase=True, method="hybrid")


def test_staircase_schedule_uses_change_points_and_strictly_larger_divisor():
    norm = _fixture(True)[0].before_attention
    assert norm.exact_truncation_schedule((1, 4), 64, prefix="n", refine_inverse=True, staircase=True) == (
        ("n.square_truncate", (1, 4), 8),
        ("n.staircase_truncate", (1, 8), 7),  # Sum bound is exactly 64.
        ("n.normalize_truncate", (1, 4), 8),
        ("n.weight_truncate", (1, 4), 8),
    )


@pytest.mark.asyncio
async def test_staircase_admits_and_executes_every_layer_and_feedback_norm():
    layer, _ = _fixture(True)
    feedback, _ = _feedback_fixture()
    for plan in (layer, *feedback.layers):
        for norm, bound in ((plan.before_attention, plan.input_bound), (plan.before_mlp, plan.bounds[2])):
            floors = norm.exact_truncation_schedule(
                (2, plan.capacity, 4), bound, prefix="n", refine_inverse=True, staircase=True,
            )
            slots, _ = exact_probe_schedule(floors, "hybrid")
            assert [slot.method for slot in slots] == ["fss"] * 4
            rows = np.array([[[bound, -bound, bound, -bound]]], dtype=np.int64)
            await _local_norm(rows, norm, bound, staircase=True, method="hybrid")


def test_public_staircase_matches_integer_chain_at_every_sum():
    norm = _fixture(True)[0].before_attention
    norm = replace(norm, weight=norm.weight[:3])
    table = norm._inverse_staircase(225)
    scale = norm.scale
    # Three-wide rounded reciprocal: round(1024 / 3) = 341.
    for total in range(table.maximum_sum + 1):
        statistic = norm.epsilon + (341 * total >> 10)
        tangent = norm.intercept + norm.slope * statistic // scale
        residual = 3 * scale - statistic * (tangent**2 // scale) // scale
        expected = tangent * residual // (2 * scale)
        actual = table.last + sum(
            difference * ((total - threshold) >> table.bits)
            for threshold, difference in zip(table.thresholds, table.differences, strict=True)
        )
        assert actual == expected


@pytest.mark.parametrize(("shape", "bound", "refine", "error"), [
    ((1, 4), 80, False, "exact Newton refinement"),
    ((1, 4), True, True, "positive signed input bound"),
    ((0, 4), 80, True, "shape is invalid"),
    ((1, 3), 80, True, "does not match approximation"),
    ((1, 4), 256, True, "calibrated approximation interval"),
    ((16_385, 4), 80, True, "shape is too large"),
    ((1_400, 4), 80, True, "shape is too large"),  # Only the comparison batch exceeds the cap.
    ((1, 64), 80, True, "sum exceeds its supported domain"),
])
def test_staircase_schedule_rejects_invalid_contract(shape, bound, refine, error):
    norm = _fixture(True)[0].before_attention
    if shape[-1] == 64:
        norm = replace(norm, weight=np.full(64, 256, dtype=np.int64))
    with pytest.raises(SharedMPCError, match=error):
        norm.exact_truncation_schedule(shape, bound, prefix="n", refine_inverse=refine, staircase=True)


def test_staircase_preserves_strict_gap_and_rejects_probabilistic_mode():
    norm = _fixture(True)[0].before_attention
    party = SimpleNamespace(truncation_method="probabilistic")
    with pytest.raises(SharedMPCError, match="exact Newton refinement"):
        NetworkSharedRMSNorm(party, norm, prefix="n", refine_inverse=True, staircase=True)
    norm = replace(norm, weight=np.full(4, -(1 << 63), dtype=np.int64))
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        norm.exact_truncation_schedule((1, 4), 80, prefix="n", refine_inverse=True, staircase=True)


@pytest.mark.asyncio
async def test_staircase_rejects_peer_limits_before_any_opening():
    norm = _fixture(True)[0].before_attention
    await _local_norm(
        np.zeros((1, 4), dtype=np.int64), norm, 80,
        staircase=True, method="hybrid", peer_limit=4,
    )
