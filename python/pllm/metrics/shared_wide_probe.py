"""Matched local operator comparison for signed ring64 floor by 2**16."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import nullcontext
from statistics import median
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import integer
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule, prepare_exact_probe
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_wide import WIDE_TRUNCATION_METHOD, WideComputeParty, prepare_wide_session


_BITS = 16
_BOUND = (1 << 62) - 1
_OPERATION = "floor"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fixture(elements: int) -> np.ndarray:
    values = np.random.default_rng(136).integers(-_BOUND, _BOUND, size=elements, dtype=np.int64)
    boundary = [-_BOUND, -65537, -65536, -65535, -256, -1, 0, 1, 255, 256, 65535, 65536, _BOUND]
    values[:min(elements, len(boundary))] = boundary[:elements]
    return values


async def _measure(values: np.ndarray, method: str, native_threads: int) -> dict:
    session = uuid4().hex
    graph = _digest("signed-ring64-floor-16")
    slots, carries = exact_probe_schedule(((_OPERATION, values.shape, _BITS),), "hybrid_tree")
    inventories, peers = (), ()
    scope = native_point_preparation(threads=native_threads) if native_threads else nullcontext()
    try:
        with scope:
            started = perf_counter()
            if method == WIDE_TRUNCATION_METHOD:
                prepared = prepare_wide_session(session, graph, slots, {}, opened_element_budget=values.size)
                dealer, admission, inventories = prepared.dealer, prepared.admission, prepared.inventories
                rounds, entries = prepared.dependent_duplex_rounds, prepared.inventory_entries_per_party
                products, fss_keys = prepared.carry_triples_per_party, prepared.fss_keys_per_party
                prefixes = prepared.expanded_prefix_bytes_per_party
            else:
                dealer = ReferenceDealer(session, opened_element_budget=values.size)
                admission = dealer.admit_exact_session(
                    graph, slots, max_key_bytes_per_party=2 << 20, max_material_body_bytes_per_party=8 << 20,
                )
                entries = len(slots) + len(carries)
                rounds = entries + len(slots)
                inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries) for i in (0, 1))
                first, second = prepare_exact_probe(dealer, inventories, slots, {}, carries)
                if first != second or first.body_bytes != admission.per_party_material_body_bytes:
                    raise SharedMPCError("stock inventory differs from material admission")
                for inventory in inventories:
                    inventory.bind_exact_admission(admission)
                products, fss_keys = first.carry_triples, first.fss_keys
                prefixes = fss_keys * ((1 << slots[0].low_bits) // 8)
            preparation_seconds = perf_counter() - started
        shares = dealer.split(values, "input", scale=1 << (_BITS + 4))
        fingerprints = (_digest("anchor"), _digest("worker"))
        commitment = SharedSessionCommitment(
            session, "shared-wide-probe", graph, graph, graph, fingerprints, rounds, admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        sockets = tuple(_LocalSocket(queues[i], queues[1 - i]) for i in (0, 1))
        peers = tuple(SharedPeerConnection(
            SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 << 10,
            authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
        ) for i in (0, 1))
        parties = []
        for i, peer in enumerate(peers):
            runtime = PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries))
            if method == WIDE_TRUNCATION_METHOD:
                party = WideComputeParty(runtime, peer, inventories[i], max_opening_elements=4096)
            else:
                party = SharedComputeParty(
                    runtime, peer, inventories[i], max_opening_elements=4096,
                    truncation="fss_lowbits_tree_highbits",
                )
            parties.append(party)
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            for peer in peers:
                group.create_task(peer.handshake())
        handshake_seconds = perf_counter() - started
        handshake_bytes = [sock.uploaded_bytes for sock in sockets]

        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(party.truncate(share, _OPERATION, bits=_BITS, signed_bound=_BOUND))
                     for party, share in zip(parties, shares, strict=True)]
        online_seconds = perf_counter() - started
        outputs = tuple(task.result() for task in tasks)
        np.testing.assert_array_equal(
            reconstruct(*outputs).view(np.int64),
            np.asarray([int(value) // (1 << _BITS) for value in values], dtype=np.int64),
        )
        if any(output.scale != 16 for output in outputs):
            raise SharedMPCError("operator output scale differs")
        directed_peer_bytes = [peer.stats.uploaded_bytes for peer in peers]
        directed_payload_bytes = [party.runtime.stats.uploaded_bytes for party in parties]
        for i, (party, socket) in enumerate(zip(parties, sockets, strict=True)):
            stats = party.peer.stats
            if (
                party.preprocessing.remaining != 0 or stats.sent_frames != rounds or stats.received_frames != rounds
                or stats.uploaded_bytes != peers[1 - i].stats.downloaded_bytes
                or stats.uploaded_bytes != socket.uploaded_bytes - handshake_bytes[i]
                or party.runtime.stats.opened_elements != values.size + 2 * products
                or party.runtime.stats.downloaded_bytes != directed_payload_bytes[1 - i]
            ):
                raise SharedMPCError("operator peer, inventory or opening ledger differs from admission")
        return dict(
            method=method, dependent_duplex_rounds=rounds,
            directed_peer_bytes=directed_peer_bytes, directed_payload_bytes=directed_payload_bytes,
            directed_handshake_bytes=handshake_bytes,
            material_per_party=dict(
                truncation_masks=values.size, carry_triples=products, entries=entries,
                fss_keys=fss_keys, fss_key_bytes=admission.per_party_key_bytes,
                prepared_prefix_bytes=prefixes, logical_body_bytes=admission.per_party_material_body_bytes,
            ),
            preparation_seconds=preparation_seconds, handshake_seconds=handshake_seconds, online_seconds=online_seconds,
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for peer in peers:
            await peer.close()


async def run_shared_wide_probe(*, elements: int = 64, repetitions: int = 3, native_threads: int = 0) -> dict:
    """Measure both methods on identical inputs over unshaped local queues."""
    integer(elements, "elements", minimum=1, maximum=512)
    integer(repetitions, "repetitions", minimum=1, maximum=10)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    values = _fixture(elements)
    methods = ("hybrid_tree", WIDE_TRUNCATION_METHOD)
    samples = {method: [] for method in methods}
    for index in range(repetitions):
        for method in methods if index % 2 == 0 else reversed(methods):
            samples[method].append(await _measure(values, method, native_threads))
    arms = []
    timers = ("preparation_seconds", "handshake_seconds", "online_seconds")
    for method in methods:
        first = samples[method][0]
        fixed = {name: value for name, value in first.items() if name not in timers}
        if any(any(sample[name] != value for name, value in fixed.items()) for sample in samples[method]):
            raise SharedMPCError("operator repetition changed its traffic or material")
        timings = {name: [sample[name] for sample in samples[method]] for name in timers}
        arms.append(dict(**fixed, samples_seconds=timings,
                         median_seconds={name: median(samples) for name, samples in timings.items()}))
    return dict(
        schema="pllm.shared_wide_probe.v1",
        scope="local unshaped in-process queues, test dealer, signed ring64 floor by 2**16",
        elements=elements, repetitions=repetitions, native_threads=native_threads,
        independent_integer_oracle=True, arms=arms,
    )
