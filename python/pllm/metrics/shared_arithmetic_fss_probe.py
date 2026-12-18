"""Matched local timings of real SDK signed-floor operators on decode shapes."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import asdict
from math import prod
from statistics import median
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_arithmetic_fss import ArithmeticFssComputeParty, ArithmeticFssDealer
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule, prepare_exact_probe
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

from .shared_layer_probe import _fixture

_SIGNED_BOUND = 1 << 30


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


async def _sample(label, slots, carries, clear, *, direct):
    session, graph = uuid4().hex, _digest(label)
    entries = len(slots) + len(carries)
    lanes = sum(prod(slot.shape) for slot in slots)
    dealer = ReferenceDealer(session, opened_element_budget=lanes)
    shares = tuple(
        dealer.split(value, f"{slot.operation_id}.input", scale=1 << slot.bits)
        for slot, value in zip(slots, clear, strict=True)
    )
    started = perf_counter()
    if direct:
        arithmetic = ArithmeticFssDealer(session, graph, slots)
        inventories = arithmetic.issue()
        admission = arithmetic.admission
        rounds = arithmetic.maximum_operations
        preparation = asdict(arithmetic.footprint)
    else:
        admission = dealer.admit_exact_session(graph, slots)
        inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries) for i in (0, 1))
        issued = prepare_exact_probe(dealer, inventories, slots, {}, carries)
        for inventory in inventories:
            inventory.bind_exact_admission(admission)
        rounds = entries + len(slots)
        preparation = {
            "encoded_material_body_bytes_by_party": tuple(item.body_bytes for item in issued),
        }
    preparation_seconds = perf_counter() - started
    preparation["boolean_comparison_prefix_ready_bytes_per_party"] = sum(
        prod(slot.shape) * (((1 << (slot.low_bits or slot.bits)) + 7) // 8)
        for slot in slots if not direct or slot.method == "hybrid_tree"
    )

    fingerprints = (_digest("party-0"), _digest("party-1"))
    commitment = SharedSessionCommitment(
        session, "arithmetic-fss-floor-probe", _digest("model"), graph, _digest("scales"),
        fingerprints, rounds, admission.schedule_digest,
    )
    queues = (asyncio.Queue(), asyncio.Queue())
    sockets = tuple(_LocalSocket(queues[i], queues[1 - i]) for i in (0, 1))
    parties = []
    max_lanes = max(prod(shape) for shape in (
        *(slot.shape for slot in slots), *carries.values(),
    ))
    try:
        for i in (0, 1):
            peer = SharedPeerConnection(
                SharedSessionState(commitment, party=i), sockets[i],
                max_payload_bytes=16 * max_lanes + 1024,
                authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
            )
            runtime = PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries))
            if direct:
                party = ArithmeticFssComputeParty(
                    runtime, peer, inventories[i], max_opening_elements=max_lanes,
                )
            else:
                party = SharedComputeParty(
                    runtime, peer, inventories[i], max_opening_elements=max_lanes,
                    truncation="fss_lowbits_tree_highbits",
                )
            parties.append(party)

        started = perf_counter()
        await asyncio.gather(*(party.peer.handshake() for party in parties))
        handshake_seconds = perf_counter() - started
        handshake_bytes = sum(socket.uploaded_bytes for socket in sockets)

        outputs = []
        started = perf_counter()
        for slot, inputs in zip(slots, shares, strict=True):
            outputs.append(await asyncio.gather(*(
                party.truncate(inputs[i], slot.operation_id, bits=slot.bits, signed_bound=_SIGNED_BOUND)
                for i, party in enumerate(parties)
            )))
        online_seconds = perf_counter() - started

        for slot, inputs, output in zip(slots, clear, outputs, strict=True):
            np.testing.assert_array_equal(
                reconstruct(*output).view(np.int64), inputs // (1 << slot.bits),
            )
        for party in parties:
            if (
                party.preprocessing.remaining
                or party.peer.stats.sent_frames != rounds
                or party.peer.stats.received_frames != rounds
                or party.runtime.stats.opened_elements != lanes + 2 * sum(map(prod, carries.values()))
                or party.runtime.stats.multiplication_rounds != len(carries)
            ):
                raise AssertionError("measured floor execution differs from admission")
        peer_bytes = sum(party.peer.stats.uploaded_bytes for party in parties)
        if peer_bytes + handshake_bytes != sum(socket.uploaded_bytes for socket in sockets):
            raise AssertionError("peer frame byte accounting differs from socket")
        return {
            "inventory_entries_per_party": entries,
            "exact_signed_floors_checked": lanes,
            "dependent_duplex_exchanges": rounds,
            "handshake_bytes_both_directions": handshake_bytes,
            "online_peer_frame_bytes_both_directions": peer_bytes,
            "online_inner_payload_bytes_both_directions": sum(
                party.runtime.stats.uploaded_bytes for party in parties
            ),
            **preparation,
        }, {
            "preparation_seconds": preparation_seconds,
            "handshake_seconds": handshake_seconds,
            "online_seconds": online_seconds,
        }
    finally:
        for inventory in inventories:
            inventory.cancel()
        for party in parties:
            await party.peer.close()


async def _measure(label, floors, repeats):
    slots, carries = exact_probe_schedule(floors, "hybrid_tree")
    rng = np.random.default_rng(177)
    clear = tuple(rng.integers(-_SIGNED_BOUND, _SIGNED_BOUND, slot.shape) for slot in slots)
    samples = {False: [], True: []}
    for index in range(repeats):
        for direct in ((True, False) if index % 2 else (False, True)):
            samples[direct].append(await _sample(label, slots, carries, clear, direct=direct))

    arms = {}
    for direct, runs in samples.items():
        geometry, first_timing = runs[0]
        if any(result != geometry for result, _ in runs):
            raise AssertionError("floor comparison geometry changed across samples")
        arms["direct_arithmetic_fss" if direct else "boolean_fss_hybrid_tree"] = {
            **geometry,
            "local_median_seconds": {
                key: median(timing[key] for _, timing in runs) for key in first_timing
            },
        }
    short_ops = sum(slot.bits <= 10 for slot in slots)
    saved = (
        arms["boolean_fss_hybrid_tree"]["dependent_duplex_exchanges"]
        - arms["direct_arithmetic_fss"]["dependent_duplex_exchanges"]
    )
    if saved != short_ops:
        raise AssertionError("direct arithmetic FSS must save exactly one exchange per short slot")
    return {
        "workload": label,
        "shift_slots": len(slots),
        "short_shift_slots": short_ops,
        "long_shift_slots": len(slots) - short_ops,
        "carry_tree_products": len(carries),
        "arms": arms,
    }


async def run_shared_arithmetic_fss_probe(*, repeats: int = 7) -> dict:
    """Run actual authenticated peer frames over local queues, with no model execution."""
    if type(repeats) is not int or not 1 <= repeats <= 21:
        raise ValueError("arithmetic FSS repeats must be an integer in 1..21")
    layer, _ = _fixture(True, reduced_attention=True, staircase_norm=True)
    floors, _ = layer.schedule("layer", 3, 4)
    workloads = (
        ("generated_decode_short_floors", [slot for slot in floors if slot[2] <= 10]),
        ("generated_decode_mixed_floors", floors),
    )
    return {
        "schema": "pllm.shared_arithmetic_fss_probe.v1",
        "scope": "local in-process peer queues; generated width-four decode floor operators only",
        "preparation_bytes_scope": "logical encoded bodies; no packet metadata or preparation delivery",
        "online_bytes_scope": "actual serialized peer frames; transport overhead excluded",
        "repeats": repeats,
        "workloads": [await _measure(label, schedule, repeats) for label, schedule in workloads],
    }
