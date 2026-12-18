"""Local matched controls for the exact ring64 product/rescale experiment."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_fusion import ExactProductRescale
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
from pllm.runtime.shared_norm_probe import (
    Truncation, _LocalSocket, exact_probe_schedule, party_truncation, prepare_exact_probe,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState


def _prepare(plan: ExactProductRescale, truncation: Truncation):
    floors, products = plan.schedule()
    slots, carries = exact_probe_schedule(floors, truncation)
    session = uuid4().hex
    dealer = ReferenceDealer(session, opened_element_budget=16_384)
    core_bytes = 24 * prod(plan.shape)
    admission = dealer.admit_exact_session(
        plan.digest, slots, max_key_bytes_per_party=2 << 20,
        max_material_body_bytes_per_party=(8 << 20) - core_bytes,
    )
    entries = len(products) + len(slots) + len(carries)
    rounds = entries + sum(slot.method != "beaver" for slot in slots)
    inventories = tuple(LocalPreprocessingInventory(session, p, capacity=entries) for p in (0, 1))
    try:
        first, second = prepare_exact_probe(dealer, inventories, slots, products, carries)
        if (
            first != second or first.body_bytes != admission.per_party_material_body_bytes + core_bytes
            or first.key_bytes != admission.per_party_key_bytes or first.masks != admission.total_opened_elements
        ):
            raise AssertionError("issued fusion material differs from exact admission")
        for inventory in inventories:
            inventory.bind_exact_admission(admission)
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    fingerprints = ("1" * 64, "2" * 64)
    commitment = SharedSessionCommitment(
        session, "shared-fusion-local", plan.digest, plan.digest, plan.digest,
        fingerprints, rounds, admission.schedule_digest,
    )
    q0, q1 = asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1)
    sockets = (_LocalSocket(q0, q1), _LocalSocket(q1, q0))
    max_opening = max(prod(shape) for shape in (plan.shape, *carries.values()))
    parties = tuple(SharedComputeParty(
        PartyRuntime(session, p, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
        SharedPeerConnection(
            SharedSessionState(commitment, party=p), sockets[p], max_payload_bytes=128 << 10,
            authenticated_peer_fingerprint=fingerprints[1 - p], timeout_seconds=5,
        ),
        inventories[p], max_opening_elements=max_opening, truncation=party_truncation(truncation),
    ) for p in (0, 1))
    return dealer, parties, first, rounds


async def _measure(plan, truncation, left, right, expected):
    for words, shape, bound in (
        (left, plan.shape, plan.left_bound), (right, plan.right_shape, plan.right_bound),
    ):
        if words.shape != shape or words.dtype != np.int64 or max(abs(int(x)) for x in words.flat) > bound:
            raise ValueError("local fusion fixture exceeds certified input shape or bound")
    started = perf_counter()
    dealer, parties, material, rounds = _prepare(plan, truncation)
    preparation = perf_counter() - started
    try:
        lhs = dealer.split(left, "left", scale=plan.scale)
        rhs = dealer.split(right, "right", scale=plan.scale)
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            for p in parties:
                group.create_task(p.peer.handshake())
        handshake = perf_counter() - started
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            results = [group.create_task(plan.run(p, lhs[i], rhs[i])) for i, p in enumerate(parties)]
        online = perf_counter() - started
        outputs = tuple(task.result() for task in results)
        if any(out.scale != plan.scale for out in outputs):
            raise AssertionError("fusion output scale differs from the original graph")
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        for p in parties:
            if (
                p.preprocessing.remaining or p.peer.stats.sent_frames != rounds
                or p.peer.stats.received_frames != rounds
                or p.runtime.stats.opened_elements != material.masks + 2 * (
                    material.core_triples + material.carry_triples
                )
            ):
                raise AssertionError("fusion frames, openings or consumption differ from schedule")
        peers = tuple(p.peer for p in parties)
        peer_bytes = [p.stats.uploaded_bytes for p in peers]
        if peer_bytes != [p.stats.downloaded_bytes for p in reversed(peers)]:
            raise AssertionError("fusion directed payload ledgers disagree")
        return {
            "rewrite": plan.rewrite, "truncation": truncation,
            "shift_widths": [bits for _, _, bits in plan.schedule()[0]],
            "dependent_duplex_rounds": rounds,
            "online_peer_frame_bytes_by_party": peer_bytes,
            "handshake_frame_bytes_by_party": [
                p.socket.uploaded_bytes - p.stats.uploaded_bytes for p in peers
            ],
            "material_per_party": asdict(material),
            "exact_output_lanes": expected.size,
            "preparation_seconds": preparation, "handshake_seconds": handshake, "online_seconds": online,
        }
    finally:
        for p in parties:
            p.preprocessing.cancel()
            await p.peer.close()


async def run_shared_fusion_probe() -> dict:
    """Measure each rewrite against separate exact floors with identical public inputs."""
    left = np.array([[-127, -1, 0, 1], [1, -64, 63, -65],
                     [-128, -127, 127, 128], [127, 128, -128, -127]], dtype=np.int64)
    right = np.array([[257], [-255], [256], [-256]], dtype=np.int64)
    scale = 256
    cases = []
    for name, coeffs, rewrite in (
        ("dyadic", (256, 128, 64, 0), "fuse"),
        ("layer_and_feedback_gamma", (256, 240, 224, 256), "cancel"),
    ):
        expected = np.array([
            [(x * inv // scale) * c // scale for x, c in zip(row, coeffs, strict=True)]
            for row, (inv,) in zip(left.tolist(), right.tolist(), strict=True)
        ], dtype=np.int64)
        cases.append({
            "case": name, "shape": list(left.shape), "coefficients": list(coeffs),
            "arms": [
                await _measure(ExactProductRescale(
                    left.shape, scale, 128, 257, coeffs, arm, broadcast_right=True,
                ), method, left, right, expected)
                for method in ("beaver", "hybrid_tree") for arm in ("separate", rewrite)
            ],
        })
    return {
        "schema": "pllm.shared_fusion_probe.v1",
        "scope": "local in-process queues and test dealer; post-inverse operator only; no WAN",
        "cases": cases,
    }
