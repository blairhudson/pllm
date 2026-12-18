"""Matched exact-arithmetic decoder layer measurements on SDK-paced TCP."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention import SharedKVAttentionPlan
from pllm.runtime.shared_layer import NetworkSharedLayer, SharedLayerPlan
from pllm.runtime.shared_mlp import SharedMLPWeights
from pllm.runtime.shared_mpc import (
    PartyRuntime, PreprocessingBurnLedger, PublicQuantizedMatrix, ReferenceDealer,
    SharedMPCError, reconstruct,
)
from pllm.runtime.shared_norm import RMSNormApproximation
from pllm.runtime.shared_norm_probe import exact_probe_schedule, norm_oracle, party_truncation, prepare_exact_probe
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

from .shared_kv_probe import attention_oracle
from .wan import _check_native_sample
from .wan_exchange import PacedPeerSocket, paced_tcp_pairs


def _fixture(batched, *, reduced_attention=False, staircase_norm=False):
    norm = RMSNormApproximation(np.array([256, 240, 224, 256]), 352, -96, 256, 256, 256, 384, 0.05)
    qkv = PublicQuantizedMatrix(np.array([
        [3, 1, 0, 0], [0, -2, 1, 1], [-3, 0, 1, 0], [0, 3, 0, -1],
        [3, 0, 1, 0], [1, -3, 0, 0], [-2, 1, 1, 0], [0, 2, 1, -1],
    ], dtype=np.int8), np.ones(8, dtype=np.int64), 16)
    attention = SharedKVAttentionPlan(qkv, 2, 1, 2, 256, 1 << 16, reduced_rounds=reduced_attention)
    out = PublicQuantizedMatrix(np.array([
        [1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1], [1, 0, 0, -1],
    ], dtype=np.int8), np.ones(4, dtype=np.int64), 32)
    gate = np.array([
        [4, 1, 0, 1], [0, -4, 2, 0], [3, 0, 3, 0],
        [0, -1, 0, 5], [-1, 2, -2, 1], [2, 0, 1, -3],
    ], dtype=np.int8)
    mlp = SharedMLPWeights(gate, 4 * np.roll(gate, 1, axis=0), gate.T,
                           gate_scale=16, up_scale=16, down_scale=4)
    hidden = np.array([[[78, -58, 45, 66], [-68, -51, -60, -67],
                        [-44, 59, -54, 55], [45, 68, 49, -51]]], dtype=np.int64)
    return SharedLayerPlan(norm, attention, out, norm, mlp, 80, 4, batched, staircase_norm=staircase_norm), hidden


def _oracle(plan, hidden, *, check_decode=True):
    def linear(rows, matrix):
        return rows @ matrix.coefficients.T * matrix.row_multipliers // matrix.scale

    def project(heads):
        return linear(heads.transpose(0, 2, 1, 3).reshape(hidden.shape), plan.output)

    if np.max(np.abs(hidden)) > plan.input_bound:
        raise SharedMPCError("fixture exceeds shared layer input bound")
    pre, _ = norm_oracle(hidden[0], plan.before_attention, True)
    heads, keys, values, uniform = attention_oracle(plan.attention, pre[None])
    projected = project(heads)
    if check_decode and np.array_equal(projected[:, -1], project(uniform)[:, -1]):
        raise SharedMPCError("decode projection fails to distinguish uniform attention")
    skip = hidden + projected
    post, _ = norm_oracle(skip[0], plan.before_mlp, True)
    gate = linear(post, plan.mlp.gate_matrix)
    up = linear(post, plan.mlp.up_matrix)
    scale = plan.attention.scale
    activation = (gate**2 + gate * (2 * scale)) // (4 * scale)
    delta = linear(activation * up // scale, plan.mlp.down_matrix)
    if check_decode and (not projected[:, -1].any() or not delta[:, -1].any()):
        raise SharedMPCError("decode fixture has an inactive layer branch")
    return skip + delta, keys, values


async def _arm(link, resident, batched, truncation, *, reduced_attention=False, staircase_norm=False):
    plan, hidden = _fixture(batched, reduced_attention=reduced_attention, staircase_norm=staircase_norm)
    expected, keys, values = _oracle(plan, hidden)
    positions = ((0, 3), (3 if resident else 0, 4))
    graph = json.dumps([asdict(plan), positions, truncation], sort_keys=True, default=np.ndarray.tolist)
    schedules = [plan.schedule("layer", start, stop) for start, stop in positions]
    runners = []

    def prepare(dealer, index):
        start, stop = positions[index]
        return dealer.split(hidden[:, start:stop], f"input.{stop}", scale=plan.attention.scale)

    async def execute(parties, index, shares):
        start, _ = positions[index]
        if not start:
            runners[:] = [NetworkSharedLayer(p, plan, prefix="layer") for p in parties]
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(runner.run(x, position=start))
                     for runner, x in zip(runners, shares, strict=True)]
        return [t.result() for t in tasks]

    def verify(index, results):
        start, stop = positions[index]
        result = reconstruct(*results).view(np.int64)
        np.testing.assert_array_equal(result, expected[:, start:stop])
        cache = [r.attention.cache_tensors() for r in runners]
        for pair, reference in zip(zip(*cache, strict=True), (keys, values), strict=True):
            np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), reference[:, :, :stop])
        return dict(position=start, context=stop, query_rows=stop - start,
                    last_row_sha256=hashlib.sha256(result[:, -1].astype("<i8").tobytes()).hexdigest())

    metrics = await measure_shared_steps(link, graph, schedules, truncation, prepare, execute, verify)
    return dict(resident=resident, batch_gate_up=batched, truncation=truncation,
                reduced_attention=reduced_attention, staircase_norm=staircase_norm, **metrics)


async def measure_shared_steps(link, graph, schedules, truncation, prepare, execute, verify):
    """Preissue all steps. Only time online execution; check each step outside its timer."""
    method = party_truncation(truncation)
    digest = hashlib.sha256(graph.encode()).hexdigest()
    session = uuid4().hex
    dealer = ReferenceDealer(session, opened_element_budget=16_384)
    stages = []
    for floors, core in schedules:
        slots, carries = exact_probe_schedule(floors, truncation)
        stages.append((slots, core, carries))
    all_slots = tuple(slot for slots, _, _ in stages for slot in slots)
    core_bytes = 24 * sum(prod(shape) for _, core, _ in stages for shape in core.values())
    admission = dealer.admit_exact_session(
        digest, all_slots, max_key_bytes_per_party=2 << 20,
        max_material_body_bytes_per_party=(8 << 20) - core_bytes,
    )
    entries = sum(len(slots) + len(core) + len(carries) for slots, core, carries in stages)
    rounds = entries + sum(slot.method != "beaver" for slot in all_slots)
    inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries,
                                                   max_fss_key_bytes=2 << 20) for i in (0, 1))
    fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
    commitment = SharedSessionCommitment(
        session, "shared-layer-probe", digest, digest, digest, fingerprints, rounds, admission.schedule_digest,
    )
    try:
        steps = []
        inputs = []
        for index, (slots, core, carries) in enumerate(stages):
            began = perf_counter()
            a, b = prepare_exact_probe(dealer, inventories, slots, core, carries)
            preparation = perf_counter() - began
            if a != b:
                raise SharedMPCError("unequal issued layer material")
            inputs.append(prepare(dealer, index))
            steps.append(dict(
                local_preparation_seconds=preparation, material_per_party=asdict(a),
                inventory_entries=len(slots) + len(core) + len(carries),
                dependent_duplex_rounds=len(core) + len(carries) + sum(
                    1 if slot.method == "beaver" else 2 for slot in slots),
            ))
        if (sum(s["material_per_party"]["body_bytes"] for s in steps)
                != admission.per_party_material_body_bytes + core_bytes):
            raise SharedMPCError("layer material differs from admission")
        for inventory in inventories:
            inventory.bind_exact_admission(admission)
        async with paced_tcp_pairs(["worker"], link) as (pairs, network):
            sockets = tuple(PacedPeerSocket(sock) for sock in pairs["anchor", "worker"])
            peers = tuple(SharedPeerConnection(
                SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 << 10,
                authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
            ) for i in (0, 1))
            parties = tuple(SharedComputeParty(
                PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
                peers[i], inventories[i], max_opening_elements=16_384,
                truncation=method,
            ) for i in (0, 1))
            try:
                began = perf_counter()
                async with asyncio.TaskGroup() as group:
                    for peer in peers:
                        group.create_task(peer.handshake())
                handshake = perf_counter() - began
                handshake_bytes = sum(s.uploaded_bytes for s in sockets)
                for index, (step, shares) in enumerate(zip(steps, inputs, strict=True)):
                    before = [(p.peer.stats.sent_frames, p.preprocessing.remaining,
                               p.runtime.stats.opened_elements) for p in parties]
                    sent = [s.uploaded_bytes for s in sockets]
                    began = perf_counter()
                    results = await execute(parties, index, shares)
                    step["online_seconds"] = perf_counter() - began
                    step["directed_tcp_bytes"] = [s.uploaded_bytes - sent[i] for i, s in enumerate(sockets)]
                    step.update(verify(index, results))
                    m = step["material_per_party"]
                    for p, (frames, remaining, opened) in zip(parties, before, strict=True):
                        if (p.peer.stats.sent_frames - frames != step["dependent_duplex_rounds"]
                                or remaining - p.preprocessing.remaining != step["inventory_entries"]
                                or p.runtime.stats.opened_elements - opened != m["masks"] + 2 * (
                                    m["core_triples"] + m["carry_triples"])):
                            raise SharedMPCError("measured layer execution differs from schedule")
                if any(p.preprocessing.remaining or p.peer.stats.received_frames != rounds for p in parties):
                    raise SharedMPCError("incomplete layer execution")
                sample = network.snapshot()
                _check_native_sample(sample, BENCHMARK_WAN, {"anchor": "anchor", "worker": "worker"},
                                     link_digest=link.digest)
                if sample["directed_stream_bytes"] != {
                    "anchor->worker": sockets[0].uploaded_bytes, "worker->anchor": sockets[1].uploaded_bytes,
                }:
                    raise SharedMPCError("TCP stream ledger differs from layer byte counters")
                return dict(handshake_seconds=handshake, handshake_bytes=handshake_bytes,
                            steps=steps, wan=sample)
            finally:
                for peer in peers:
                    await peer.close()
    finally:
        for inventory in inventories:
            inventory.cancel()


async def run_shared_layer_probe(*, rtt_ms: int = 30, compare_rounds: bool = False) -> dict:
    """One change per arm, with fresh preprocessing and independent TCP meters."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    if compare_rounds:
        arms = [
            await _arm(link, True, True, method, reduced_attention=reduced, staircase_norm=staircase)
            for method, reduced, staircase in (
                ("hybrid", False, False), ("hybrid", True, False),
                ("hybrid_tree", True, False), ("hybrid_tree", True, True),
            )
        ]
    else:
        arms = [await _arm(link, *args) for args in (
            (False, False, "beaver"), (True, False, "beaver"),
            (True, True, "beaver"), (True, True, "hybrid"),
        )]
    for steps in zip(*(a["steps"] for a in arms), strict=True):
        if len({s["last_row_sha256"] for s in steps}) != 1:
            raise SharedMPCError("layer arms disagree on final row")
    return dict(schema="pllm.shared_layer_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
                scope="generated 4-wide reference layer, 3+1 supplied rows, local dealer, paced peer TCP only",
                checks=["integer layer output", "integer KV", "material consumption", "WAN byte ledger"],
                arms=arms)
