"""Local two-holder benchmark of the shared normalization/projection tail."""

from __future__ import annotations

import asyncio
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_mpc import PartyRuntime, PublicQuantizedMatrix, ReferenceDealer, reconstruct
from pllm.runtime.shared_norm_projection import SharedNormProjection
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState


class _Mailbox:
    """In-process stand-in for two connected, authenticated endpoints."""

    def __init__(self, incoming: asyncio.Queue, outgoing: asyncio.Queue) -> None:
        self.incoming = incoming
        self.outgoing = outgoing
        self.sent_bytes = 0

    async def send(self, payload: bytes) -> None:
        self.sent_bytes += len(payload)
        await self.outgoing.put(payload)

    async def recv(self, maximum_bytes: int) -> bytes:
        payload = await self.incoming.get()
        if len(payload) > maximum_bytes:
            raise ValueError("local peer frame exceeded receive limit")
        return payload

    async def close(self) -> None:
        pass


def _prepare(plan: SharedNormProjection):
    slots = plan.exact_slots()
    sends = 1 + sum(slot.bits for slot in slots)
    max_opening = max(prod(slot.shape) for slot in slots)
    session = uuid4().hex
    dealer = ReferenceDealer(session, opened_element_budget=sum(prod(slot.shape) for slot in slots))
    admission = dealer.admit_exact_session(plan.digest, slots, max_material_body_bytes_per_party=16 << 20)
    if admission.per_party_material_body_bytes + prod(plan.shape) * 24 > 16 << 20:
        raise ValueError("local normalization projection preparation exceeds 16 MiB per holder")
    inventories = tuple(LocalPreprocessingInventory(session, p, capacity=sends) for p in (0, 1))
    body_bytes = [0, 0]

    def issue_triples(shape, op):
        for p, triple in enumerate(dealer.multiplication_triples(shape, op)):
            inventories[p].add_triple(op, triple)
            body_bytes[p] += triple.a.nbytes + triple.b.nbytes + triple.c.nbytes

    issue_triples(plan.shape, plan.product_id)
    for slot in slots:
        for p, mask in enumerate(dealer.exact_truncation_masks(slot.shape, slot.operation_id, bits=slot.bits)):
            inventories[p].add_exact_truncation(slot.operation_id, mask)
            body_bytes[p] += (
                mask.value.nbytes + mask.shifted.nbytes + mask.sign_bit_share.nbytes + mask.low_bit_shares.nbytes
            )
        for bit in range(1, slot.bits):
            issue_triples(slot.shape, f"{slot.operation_id}.carry.{bit}")
    if body_bytes != [admission.per_party_material_body_bytes + prod(plan.shape) * 24] * 2:
        raise AssertionError("issued array sizes differ from exact session admission")
    fingerprints = ("1" * 64, "2" * 64)
    commitment = SharedSessionCommitment(
        session, "generated-post-inverse", "3" * 64, plan.digest, plan.digest,
        fingerprints, sends, admission.schedule_digest,
    )
    queues = tuple(asyncio.Queue(maxsize=1) for _ in (0, 1))
    parties = []
    for p, inventory in enumerate(inventories):
        inventory.bind_exact_admission(admission)
        peer = SharedPeerConnection(
            SharedSessionState(commitment, party=p), _Mailbox(queues[p], queues[1 - p]),
            max_payload_bytes=max_opening * 16 + 512, authenticated_peer_fingerprint=fingerprints[1 - p],
            timeout_seconds=5,
        )
        parties.append(SharedComputeParty(
            PartyRuntime(session, p), peer, inventory, max_opening_elements=max_opening, truncation="exact",
        ))
    return dealer, tuple(parties), tuple(body_bytes)


def projection_oracle(values, inverse, gamma, matrices, scale):
    """Independent unbounded Python integer oracle for all three floor boundaries."""
    weighted = [
        [(int(x) * int(inv) // scale) * int(g) // scale for x, g in zip(row, gamma, strict=True)]
        for row, (inv,) in zip(values, inverse, strict=True)
    ]
    return tuple(np.asarray([
        [
            sum(value * int(weight) for value, weight in zip(row, coeff, strict=True))
            * int(multiplier) // matrix.scale
            for coeff, multiplier in zip(matrix.coefficients, matrix.row_multipliers, strict=True)
        ]
        for row in weighted
    ], dtype=np.int64) for matrix in matrices)


async def _sample(plan, values, inverse, expected):
    if (
        values.shape != plan.shape or inverse.shape != (plan.shape[0], 1)
        or values.dtype != np.int64 or inverse.dtype != np.int64
        or max(abs(int(x)) for x in values.flat) > plan.value_bound
        or max(abs(int(x)) for x in inverse.flat) > plan.inverse_bound
    ):
        raise ValueError("generated inputs violate declared normalization projection bounds")
    start = perf_counter()
    dealer, parties, body_bytes = _prepare(plan)
    issuance_ms = (perf_counter() - start) * 1000
    value_shares = dealer.split(values, plan.value_id, scale=plan.scale)
    inverse_shares = dealer.split(inverse, plan.inverse_id, scale=plan.scale)
    try:
        start = perf_counter()
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(plan.run(party, value_shares[p], inverse_shares[p]))
                for p, party in enumerate(parties)
            ]
        online_ms = (perf_counter() - start) * 1000
        for first, second, reference in zip(*(task.result() for task in tasks), expected, strict=True):
            np.testing.assert_array_equal(reconstruct(first, second).view(np.int64), reference)
        if any(party.preprocessing.remaining for party in parties):
            raise AssertionError("unused material after local projection sample")
        stats = [party.peer.stats for party in parties]
        frames = [stat.sent_frames for stat in stats]
        if frames != [1 + sum(slot.bits for slot in plan.exact_slots())] * 2:
            raise AssertionError("observed frames differ from protected operation schedule")
        return {
            "issuance_ms": issuance_ms,
            "online_ms_including_handshake": online_ms,
            "sends_by_holder": frames,
            "online_peer_frame_bytes_by_holder": [stat.uploaded_bytes for stat in stats],
            "handshake_frame_bytes_by_holder": [
                party.peer.socket.sent_bytes - stat.uploaded_bytes for party, stat in zip(parties, stats, strict=True)
            ],
            "fresh_material_body_bytes_by_holder": list(body_bytes),
        }
    finally:
        for party in parties:
            party.preprocessing.cancel()
            await party.peer.close()


async def run_projection_benchmark(*, width: int, repetitions: int) -> dict:
    if type(width) is not int or not 8 <= width <= 896 or type(repetitions) is not int or not 1 <= repetitions <= 5:
        raise ValueError("local benchmark requires width 8–896 and one to five repetitions")
    rng = np.random.default_rng(4321)
    scale = 4096
    values = rng.integers(-7168, 7169, (1, width), dtype=np.int64)
    values[0, :4] = [-7168, -1, 1, 7168]
    inverse = np.array([[3141]], dtype=np.int64)
    gamma = rng.integers(-5000, 5001, width, dtype=np.int64)
    output_widths = (width, width // 7, width // 7)
    matrices = tuple(
        PublicQuantizedMatrix(
            rng.integers(-9, 10, (outputs, width), dtype=np.int8),
            rng.integers(1, 13, outputs, dtype=np.int64),
            scale,
        ) for outputs in output_widths
    )
    expected = projection_oracle(values, inverse, gamma, matrices, scale)
    plans = {
        name: SharedNormProjection("residual", "inverse", (1, width), scale, 7168, 4096,
                                   gamma, matrices, batched=batched)
        for name, batched in (("unfused", False), ("batched", True))
    }
    arms = {
        name: {
            "normalization_sends_per_holder": 1 + sum(slot.bits for slot in plan.exact_slots()[:2]),
            "projection_sends_per_holder": sum(slot.bits for slot in plan.exact_slots()[2:]),
            "samples": [],
        }
        for name, plan in plans.items()
    }
    for rep in range(repetitions):
        for name in plans if rep % 2 == 0 else reversed(plans):
            arms[name]["samples"].append(await _sample(plans[name], values, inverse, expected))
    return {
        "scope": "local in-process two holders; post-inverse only; no WAN",
        "width": width, "output_widths": output_widths, "scale": scale,
        "exact_oracle_lanes_per_sample": sum(output_widths),
        "arms": arms,
    }
