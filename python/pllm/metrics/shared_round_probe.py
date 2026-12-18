"""Measure independent QK tiles and their dependent consumer over SDK-paced TCP."""

from __future__ import annotations

import asyncio
import hashlib
from time import perf_counter
from uuid import uuid4

import msgpack
import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import (
    ExactSessionSlot, PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError,
    SharedTensor, reconstruct,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_round_schedule import OpeningBatch, ScheduledOpeningPeer, SharedOpeningSchedule
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment, SharedSessionState

from .shared_round_audit import integrated_round_audits
from .wan import _check_native_sample
from .wan_exchange import PacedPeerSocket, paced_tcp_pairs


def _qk_operands(query, key, tiles):
    def view(tensor, values):
        return SharedTensor(tensor.session_id, tensor.tensor_id, tensor.party,
                            np.ascontiguousarray(values), tensor.scale)

    for name, start, stop in tiles:
        k = key.values[:, :, None, start:stop, :]
        q, k = np.broadcast_arrays(query.values[:, :, :, None, :], k)
        yield view(query, q), view(key, k), name


async def _run_tiles(party, query, key, tiles, *, batched):
    operands = tuple(_qk_operands(query, key, tiles))
    if batched:
        products = await party.multiply_independent(operands)
    else:
        products = [await party.multiply(q, k, name) for q, k, name in operands]
    summed = [party.runtime.sum_axis(tile, -1, "tile.score") for tile in products]
    scores = SharedTensor(
        query.session_id, "scores", query.party,
        np.concatenate([tile.values for tile in summed], axis=-1), query.scale * key.scale,
    )
    # A separate exchange depends on every tile through this joined tensor.
    rounded = await party.truncate(scores, "score_floor", bits=1, signed_bound=272)
    return scores, rounded


async def _measure_tiles(link, context, *, batched):
    tile_size, heads, width, rows, scale = 8, 2, 2, 3, 256
    tiles = tuple((f"qk.{i}", start, min(start + tile_size, context))
                  for i, start in enumerate(range(0, context, tile_size)))
    query = np.arange(heads * rows * width, dtype=np.int64).reshape(1, heads, rows, width) - 7
    key = (np.arange(heads * context * width, dtype=np.int64).reshape(1, heads, context, width) % 31) - 17
    expected = query @ key.swapaxes(-1, -2)
    base_graph = hashlib.sha256(msgpack.packb(
        ("pllm.qk-tiles-probe.v1", query.shape, key.shape, scale, tiles, ("score_floor", 1, 272)),
    )).hexdigest()
    names = tuple(name for name, _, _ in tiles)
    schedule = SharedOpeningSchedule(base_graph, (OpeningBatch(names),) if batched else ())
    shapes = {name: (1, heads, rows, stop - start, width) for name, start, stop in tiles}
    entries = len(shapes) + 1
    triple_words = sum(int(np.prod(shape)) for shape in shapes.values())
    floor_words = expected.size
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384)
    started = perf_counter()
    admission = dealer.admit_exact_session(
        schedule.graph_digest, (ExactSessionSlot("score_floor", expected.shape, 1, "beaver"),),
    )
    fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
    commitment = SharedSessionCommitment(
        dealer.session_id, "qk-tiles-probe", base_graph, schedule.graph_digest,
        base_graph, fingerprints, entries, schedule_digest=admission.schedule_digest,
    )
    inventories = tuple(LocalPreprocessingInventory(dealer.session_id, i, capacity=entries) for i in (0, 1))
    try:
        query_shares = dealer.split(query, "query", scale=scale)
        key_shares = dealer.split(key, "key", scale=scale)
        for name, shape in shapes.items():
            shares = dealer.multiplication_triples(shape, name)
            for inventory, share in zip(inventories, shares, strict=True):
                inventory.add_triple(name, share)
        masks = dealer.exact_truncation_masks(expected.shape, "score_floor", bits=1)
        for inventory, mask in zip(inventories, masks, strict=True):
            inventory.add_exact_truncation("score_floor", mask)
            inventory.bind_exact_admission(admission)
        preparation_seconds = perf_counter() - started
        del dealer, shares, share, masks, mask

        async with paced_tcp_pairs(["worker"], link) as (pairs, network):
            sockets = tuple(PacedPeerSocket(sock) for sock in pairs["anchor", "worker"])
            peers = tuple(ScheduledOpeningPeer(
                SharedSessionState(commitment, party=i), sockets[i], opening_schedule=schedule,
                max_payload_bytes=128 << 10, authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
            ) for i in (0, 1))
            parties = tuple(SharedComputeParty(
                PartyRuntime(commitment.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
                peers[i], inventories[i], max_opening_elements=16_384, truncation="exact",
            ) for i in (0, 1))
            try:
                started = perf_counter()
                async with asyncio.TaskGroup() as group:
                    for peer in peers:
                        group.create_task(peer.handshake())
                handshake_seconds = perf_counter() - started
                handshake_bytes = [s.uploaded_bytes for s in sockets]
                started = perf_counter()
                async with asyncio.TaskGroup() as group:
                    runners = [group.create_task(_run_tiles(p, q, k, tiles, batched=batched))
                               for p, q, k in zip(parties, query_shares, key_shares, strict=True)]
                online_seconds = perf_counter() - started
                scores, rounded = zip(*(task.result() for task in runners), strict=True)
                np.testing.assert_array_equal(reconstruct(*scores).view(np.int64), expected)
                np.testing.assert_array_equal(reconstruct(*rounded).view(np.int64), expected // 2)
                rounds = 2 if batched else entries
                for peer, party in zip(peers, parties, strict=True):
                    peer.require_complete()
                    if (peer.duplex_rounds != rounds or party.preprocessing.remaining
                            or party.runtime.stats.opened_elements != 2 * triple_words + floor_words
                            or party.runtime.stats.multiplication_rounds != len(shapes)):
                        raise SharedMPCError("QK probe did not consume the exact opening schedule")
                sample = network.snapshot()
                _check_native_sample(sample, BENCHMARK_WAN, {"anchor": "anchor", "worker": "worker"},
                                     link_digest=link.digest)
                stream = sample["directed_stream_bytes"]
                if stream != {"anchor->worker": sockets[0].uploaded_bytes,
                              "worker->anchor": sockets[1].uploaded_bytes}:
                    raise SharedMPCError("QK probe TCP stream ledger differs from framed bytes")
            except BaseException as exc:
                for peer in peers:
                    peer.state.abort(f"QK probe failed: {type(exc).__name__}")
                raise
            finally:
                for peer in peers:
                    await peer.close()
            if any(peer.state.status is not SessionStatus.CLOSED for peer in peers):
                raise SharedMPCError("QK probe did not close cleanly")
    finally:
        for inventory in inventories:
            inventory.cancel()
    return dict(
        context=context, batched=batched, session_id=commitment.session_id,
        preparation_seconds=preparation_seconds, handshake_seconds=handshake_seconds,
        online_seconds=online_seconds, peer_exchanges=rounds, logical_frames_per_party=entries,
        triples_per_party=len(shapes), triple_words_per_party=3 * triple_words,
        exact_floor_mask_bytes_per_party=admission.per_party_material_body_bytes,
        opened_words_per_party=2 * triple_words + floor_words, handshake_tcp_bytes_by_direction=handshake_bytes,
        online_tcp_bytes_by_direction=[s.uploaded_bytes - h for s, h in zip(sockets, handshake_bytes, strict=True)],
        completed_batches=peers[0].completed_batches, wan=sample,
    )


async def run_shared_round_probe(*, repetitions: int = 3) -> dict:
    """Replay matched tiles under the same link caps; audit decoder depth separately."""
    integer(repetitions, "repetitions", minimum=1, maximum=10)
    link = LinkConditions(latency_ms=15)
    audits = integrated_round_audits()
    rows = [
        await _measure_tiles(link, context, batched=batched)
        for context in (32, 48) for _ in range(repetitions) for batched in (False, True)
    ]
    if len({row["session_id"] for row in rows}) != len(rows):
        raise SharedMPCError("QK probe reused a preparation session")
    return dict(
        schema="pllm.shared_round_probe.v1",
        scope="isolated secret-shared QK tiles, score join and dependent exact floor; no decoder or dealer WAN",
        conditions=BENCHMARK_WAN.to_spec(), rtt_ms=30, repetitions=repetitions,
        measurements=rows, integrated_audits=audits, exchange_target_per_pair=48,
    )
