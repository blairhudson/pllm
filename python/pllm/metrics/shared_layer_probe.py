"""Matched exact-arithmetic decoder layer measurements on SDK-paced TCP."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from math import prod
from threading import Lock
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention import SharedKVAttentionPlan
from pllm.runtime.shared_compact_prep import CompactPreparationDealer, CompactPrepFormat
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_layer import NetworkSharedLayer, SharedLayerPlan
from pllm.runtime.shared_mlp import SharedMLPWeights
from pllm.runtime.shared_mpc import (
    PartyRuntime, PreprocessingBurnLedger, PublicQuantizedMatrix, ReferenceDealer,
    SharedMPCError, reconstruct,
)
from pllm.runtime.shared_norm import RMSNormApproximation
from pllm.runtime.shared_norm_probe import (
    _IssuedMaterial, exact_probe_schedule, norm_oracle, party_truncation, prepare_exact_probe,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_wide import WideComputeParty, WidePreprocessingInventory, prepare_wide_steps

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


async def _arm(link, resident, batched, truncation, *, reduced_attention=False, staircase_norm=False,
               reciprocal_method="newton", tight_bound=False, native_threads=0):
    plan, hidden = _fixture(batched, reduced_attention=reduced_attention, staircase_norm=staircase_norm)
    plan = replace(plan, attention=replace(plan.attention, reciprocal_method=reciprocal_method),
                   tight_attention_bound=tight_bound)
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

    metrics = await measure_shared_steps(link, graph, schedules, truncation, prepare, execute, verify,
                                         native_threads=native_threads)
    return dict(resident=resident, batch_gate_up=batched, truncation=truncation,
                reduced_attention=reduced_attention, staircase_norm=staircase_norm,
                reciprocal_method=reciprocal_method, tight_bound=tight_bound, **metrics)


def _prepare_packets(source, encoding, core, carries):
    """Expand both holder packets locally before opening any online connection."""
    admission = source.admission
    packets = source.issue(encoding)
    inventories = []
    try:
        for i, packet in enumerate(packets):
            packet.stage(admission.session_id, i)
        left, right = (packet.prepare_offline() for packet in packets)
        if left != right or left.point_key_body_bytes != admission.per_party_key_bytes:
            raise SharedMPCError("packet inventories differ from exact admission")
        material = asdict(_IssuedMaterial(
            masks=admission.total_opened_elements,
            core_triples=sum(map(prod, core.values())), carry_triples=sum(map(prod, carries.values())),
            fss_keys=sum(prod(slot.shape) for slot in admission.slots if slot.method != "beaver"),
            key_bytes=left.point_key_body_bytes, body_bytes=left.array_bytes + left.point_key_body_bytes,
        ))
        metrics = dict(encoding=asdict(encoding), encoded_bytes=[p.encoded.encoded_bytes for p in packets],
                       ready_bytes_per_party=left.body_bytes)
        for packet in packets:
            inventories.append(packet.take_inventory())
        return tuple(inventories), material, metrics
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


@dataclass(slots=True, repr=False, eq=False)
class _PreparedSharedSteps:
    commitment: SharedSessionCommitment
    entries: int
    method: str
    native_threads: int
    steps: list
    _material: tuple | None
    _lock: Lock = field(default_factory=Lock, init=False)

    def __reduce_ex__(self, _):
        raise TypeError("prepared shared steps cannot be copied or serialized")

    def _take_material(self):
        with self._lock:
            material, self._material = self._material, None
        return material

    def cancel(self):
        material = self._take_material()
        if material is not None:
            inventories, _ = material
            for inventory in inventories:
                inventory.cancel()


def prepare_shared_steps(graph, schedules, truncation, prepare, *,
                         native_threads=0, packet_format: CompactPrepFormat | None = None):
    """Issue fresh material and input shares offline; caller must execute or cancel."""
    packed_wide = truncation == "packed_wide"
    wide = packed_wide or truncation in ("split_byte", "budgeted", "compact", "adaptive")
    if wide and packet_format is not None:
        raise SharedMPCError("split-byte measurement requires unpacked material")
    stock = "hybrid_tree" if wide else truncation
    method = party_truncation(stock)
    digest = hashlib.sha256(graph.encode()).hexdigest()
    stages = []
    for floors, core in schedules:
        slots, carries = exact_probe_schedule(floors, stock)
        stages.append((slots, core, carries))
    all_slots = tuple(slot for slots, _, _ in stages for slot in slots)
    core_bytes = 24 * sum(prod(shape) for _, core, _ in stages for shape in core.values())
    packet_source = None
    scope = native_point_preparation(threads=native_threads) if native_threads else nullcontext()
    mixed = None
    if wide:
        with scope:
            mixed = prepare_wide_steps(
                uuid4().hex, digest, [(slots, core) for slots, core, _ in stages],
                direct_comparisons=truncation == "budgeted",
                compact_comparisons=truncation == "compact",
                adaptive_comparisons=truncation == "adaptive" or packed_wide,
                wide_arithmetic=packed_wide, pack_wide_controls=packed_wide,
                pack_short_controls=packed_wide,
            )
        admission, dealer = mixed.admission, mixed.dealer
        core_bytes = 0  # Included in mixed admission.
        scope = nullcontext()
    elif packet_format is None:
        dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384)
        admission = dealer.admit_exact_session(
            digest, all_slots, max_key_bytes_per_party=2 << 20,
            max_material_body_bytes_per_party=(8 << 20) - core_bytes,
        )
    else:
        if len(stages) != 1 or stages[0][1].keys() & stages[0][2].keys():
            raise SharedMPCError("packet measurement requires one disjoint schedule")
        slots, core, carries = stages[0]
        packet_source = CompactPreparationDealer(digest, slots, core | carries)
        admission = packet_source.admission
        if (admission.per_party_key_bytes > 2 << 20
                or admission.per_party_material_body_bytes + core_bytes > 8 << 20):
            raise SharedMPCError("packet exceeds layer material budget")
        dealer = ReferenceDealer(admission.session_id)  # input sharing only
    session = admission.session_id
    entries = sum(len(slots) + len(core) + len(carries) for slots, core, carries in stages)
    rounds = entries + sum(slot.method != "beaver" for slot in all_slots)
    inventories = ()
    if mixed is not None:
        entries, rounds = mixed.inventory_entries_per_party, mixed.dependent_duplex_rounds
        inventories = mixed.inventories
    fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
    try:
        commitment = SharedSessionCommitment(
            session, "shared-layer-probe", digest, digest, digest, fingerprints, rounds, admission.schedule_digest,
        )
        steps = []
        inputs = []
        if packet_source is None and mixed is None:
            inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries,
                                                           max_fss_key_bytes=2 << 20) for i in (0, 1))
        with scope:
            for index, (slots, core, carries) in enumerate(stages):
                began = perf_counter()
                if mixed is not None:
                    issued = mixed.steps[index]
                    material, packet, preparation = asdict(issued.material), None, issued.seconds
                    material.update(direct_floors=issued.direct_floors, direct_table_bytes=issued.direct_table_bytes)
                    material["expanded_prefix_bytes"] = issued.expanded_prefix_bytes
                    if packed_wide or truncation in ("compact", "adaptive"):
                        material.update(compact_key_bytes=issued.compact_key_bytes,
                                        packed_point_key_bytes=issued.packed_point_key_bytes)
                elif packet_source is None:
                    a, b = prepare_exact_probe(dealer, inventories, slots, core, carries)
                    preparation = perf_counter() - began
                    if a != b:
                        raise SharedMPCError("unequal issued layer material")
                    material, packet = asdict(a), None
                else:
                    inventories, material, packet = _prepare_packets(packet_source, packet_format, core, carries)
                    preparation = perf_counter() - began
                inputs.append(prepare(dealer, index))
                steps.append(dict(
                    local_preparation_seconds=preparation, material_per_party=material,
                    lookup_comparisons=sum(prod(slot.shape) for slot in slots
                                           if slot.operation_id.endswith(".inverse_lookup")),
                    inventory_entries=issued.entries if mixed else len(slots) + len(core) + len(carries),
                    dependent_duplex_rounds=issued.rounds if mixed else len(core) + len(carries) + sum(
                        1 if slot.method == "beaver" else 2 for slot in slots),
                ))
                if packet is not None:
                    steps[-1]["packet"] = packet
        if (sum(s["material_per_party"]["body_bytes"] for s in steps)
                != admission.per_party_material_body_bytes + core_bytes):
            raise SharedMPCError("layer material differs from admission")
        if packet_source is None and mixed is None:
            for inventory in inventories:
                inventory.bind_exact_admission(admission)
        return _PreparedSharedSteps(commitment, entries, method, native_threads, steps, (inventories, inputs))
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise


def _ring_words(material):
    """Matrix work counts scalar products, but opens each masked operand only once."""
    scalar = material["core_triples"] - material.get("matrix_work_elements", 0)
    return material["masks"] + 2 * (scalar + material["carry_triples"]) + material.get("matrix_opening_words", 0)


async def execute_shared_steps(link, prepared, execute, verify):
    """Claim prepared material once, for one shaped peer session."""
    material = prepared._take_material()
    if material is None:
        raise SharedMPCError("prepared shared steps were consumed or cancelled")
    inventories, inputs = material
    commitment = prepared.commitment
    steps = prepared.steps
    try:
        async with paced_tcp_pairs(["worker"], link) as (pairs, network):
            sockets = tuple(PacedPeerSocket(sock) for sock in pairs["anchor", "worker"])
            peers = tuple(SharedPeerConnection(
                SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 << 10,
                authenticated_peer_fingerprint=commitment.party_fingerprints[1 - i], timeout_seconds=5,
            ) for i in (0, 1))
            parties = []
            for i, inventory in enumerate(inventories):
                runtime = PartyRuntime(commitment.session_id, i,
                                       burn_ledger=PreprocessingBurnLedger(capacity=prepared.entries))
                if isinstance(inventory, WidePreprocessingInventory):
                    parties.append(WideComputeParty(runtime, peers[i], inventory, max_opening_elements=16_384))
                else:
                    parties.append(SharedComputeParty(runtime, peers[i], inventory, max_opening_elements=16_384,
                                                      truncation=prepared.method))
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
                                or p.runtime.stats.opened_elements - opened != _ring_words(m)):
                            raise SharedMPCError("measured layer execution differs from schedule")
                if any(p.preprocessing.remaining or p.peer.stats.received_frames != commitment.maximum_operations
                       for p in parties):
                    raise SharedMPCError("incomplete layer execution")
                sample = network.snapshot()
                _check_native_sample(sample, BENCHMARK_WAN, {"anchor": "anchor", "worker": "worker"},
                                     link_digest=link.digest)
                if sample["directed_stream_bytes"] != {
                    "anchor->worker": sockets[0].uploaded_bytes, "worker->anchor": sockets[1].uploaded_bytes,
                }:
                    raise SharedMPCError("TCP stream ledger differs from layer byte counters")
                return dict(native_threads=prepared.native_threads, handshake_seconds=handshake,
                            handshake_bytes=handshake_bytes, steps=steps, wan=sample)
            except BaseException as exc:
                for peer in peers:
                    peer.state.abort(f"shared step execution failed: {type(exc).__name__}")
                raise
            finally:
                for peer in peers:
                    await peer.close()
    finally:
        for inventory in inventories:
            inventory.cancel()


async def measure_shared_steps(link, graph, schedules, truncation, prepare, execute, verify, *,
                               native_threads=0, packet_format: CompactPrepFormat | None = None):
    """Preissue all steps. Only time online execution; check each step outside its timer."""
    prepared = prepare_shared_steps(
        graph, schedules, truncation, prepare, native_threads=native_threads, packet_format=packet_format,
    )
    return await execute_shared_steps(link, prepared, execute, verify)


async def run_shared_layer_probe(*, rtt_ms: int = 30, compare_rounds: bool = False,
                                 compare_lookup: bool = False, native_threads: int = 0) -> dict:
    """One change per arm, with fresh preprocessing and independent TCP meters."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if compare_lookup and compare_rounds:
        raise ValueError("choose one layer comparison")
    if compare_lookup:
        arms = [
            await _arm(link, True, True, "hybrid_tree", reduced_attention=True, staircase_norm=True,
                       reciprocal_method=method, tight_bound=tight, native_threads=native_threads)
            for method, tight in (("newton", False), ("lookup", False), ("lookup", True))
        ]
    elif compare_rounds:
        arms = [
            await _arm(link, True, True, method, reduced_attention=reduced, staircase_norm=staircase,
                       native_threads=native_threads)
            for method, reduced, staircase in (
                ("hybrid", False, False), ("hybrid", True, False),
                ("hybrid_tree", True, False), ("hybrid_tree", True, True),
            )
        ]
    else:
        arms = [await _arm(link, *args, native_threads=native_threads) for args in (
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
