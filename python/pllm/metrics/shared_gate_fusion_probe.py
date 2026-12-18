"""Local delivered-material and peer measurement of exact MLP gate fusion."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict
from time import perf_counter

import numpy as np

from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_gate_fusion import gate_activation_slot
from pllm.runtime.shared_mlp import SharedMLPWeights, network_mlp_schedule
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule
from pllm.runtime.shared_party import NetworkSharedMLP
from pllm.runtime.shared_prefix import PREFIX_ROWS
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_wide import WideComputeParty

from .shared_cycle_probe import _wide_packets
from .shared_sustained_probe import sustained_fixture


def integer_mlp_oracle(rows: np.ndarray, weights: SharedMLPWeights, scale: int) -> np.ndarray:
    """Unbounded-integer dot products and independent signed floor at each boundary."""
    def linear(row, matrix):
        return [
            sum(x * int(w) for x, w in zip(row, coefficients, strict=True)) * int(multiplier) // matrix.scale
            for coefficients, multiplier in zip(matrix.coefficients, matrix.row_multipliers, strict=True)
        ]

    outputs = []
    for row in rows.reshape(-1, rows.shape[-1]).tolist():
        gate = linear(row, weights.gate_matrix)
        up = linear(row, weights.up_matrix)
        activated = [(g**2 + 2 * scale * g) // (4 * scale) for g in gate]
        product = [a * u // scale for a, u in zip(activated, up, strict=True)]
        outputs.append(linear(product, weights.down_matrix))
    return np.asarray(outputs, dtype=np.int64).reshape(rows.shape)


def _schedule(layers, inputs, method):
    stages, lookup_stages = [], []
    for index, pair in enumerate(inputs, start=1):
        floors, products, lookups = [], {}, []
        for layer_index, (layer, rows) in enumerate(zip(layers, pair, strict=True)):
            shifts, multiplications, lookup = network_mlp_schedule(
                layer.mlp, rows.shape, hidden_bound=layer._mlp_execution_bound(*layer.bounds[2:]),
                scale=layer.attention.scale,
                prefix=f"layer{layer_index}.{2 * index}.mlp", batch_gate_up=True, gate_fusion=method,
            )
            floors.extend(shifts)
            products.update(multiplications)
            if lookup is not None:
                lookups.append(lookup)
        exact, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((exact, products, carries))
        lookup_stages.append(tuple(lookups))
    return stages, lookup_stages


async def _measure(layers, inputs, expected, method):
    stages, lookup_stages = _schedule(layers, inputs, method)
    graph = json.dumps(["shared-gate-fusion-v1", len(inputs), method, [asdict(layer) for layer in layers]],
                       sort_keys=True, default=np.ndarray.tolist)
    base = hashlib.sha256(graph.encode()).hexdigest()
    lookups = CycleLookups.bind(base, lookup_stages, stages) if any(lookup_stages) else None
    fingers = ("a" * 64, "b" * 64)
    packets, inventories, peers = (), [], []
    try:
        began = perf_counter()
        admission, packets, steps, material = _wide_packets(base, stages, method="fused", lookups=lookups)
        issued = perf_counter()
        ready = []
        discarded = sum(step["packed_point_key_bytes_per_party"] for step in steps)
        entries = sum(step["inventory_entries"] for step in steps)
        for role, packet in enumerate(packets):
            packet.stage(admission.session_id, role)
            footprint = packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            if footprint.array_bytes + footprint.point_key_body_bytes + discarded != material:
                raise SharedMPCError("gate fusion delivered material differs from admission")
            if inventory.remaining != entries:
                raise SharedMPCError("gate fusion READY inventory differs from admission")
            ready.append(footprint.body_bytes)
        expanded = perf_counter()

        exchanges = sum(step["dependent_duplex_rounds"] for step in steps)
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-gate-fusion-probe", base, admission.graph_digest, base,
            fingers, exchanges, admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        for i in (0, 1):
            peers.append(SharedPeerConnection(
                SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
                max_payload_bytes=128 << 10, authenticated_peer_fingerprint=fingers[1 - i], timeout_seconds=10,
            ))
        parties = tuple(WideComputeParty(
            PartyRuntime(admission.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
            peer, inventories[i], max_opening_elements=16_384,
        ) for i, peer in enumerate(peers))
        dealer = ReferenceDealer(admission.session_id)  # Input shares only.
        await asyncio.gather(*(peer.handshake() for peer in peers))
        digest = hashlib.sha256()
        for index, (pair, references, step) in enumerate(zip(inputs, expected, steps, strict=True), start=1):
            before = [(p.peer.stats.sent_frames, p.runtime.stats.opened_elements, p.preprocessing.remaining,
                       p.peer.stats.uploaded_bytes) for p in parties]
            shares = [dealer.split(rows, f"input.{index}.{layer_index}", scale=layer.attention.scale)
                      for layer_index, (layer, rows) in enumerate(zip(layers, pair, strict=True))]

            async def run_party(i, party):
                outputs = []
                for layer_index, layer in enumerate(layers):
                    mlp = NetworkSharedMLP(party, layer.mlp, prefix=f"layer{layer_index}.{2 * index}.mlp")
                    outputs.append(await mlp.run(shares[layer_index][i],
                                                 hidden_bound=layer._mlp_execution_bound(*layer.bounds[2:]),
                                                 batch_gate_up=True, gate_fusion=method))
                return outputs

            started = perf_counter()
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(run_party(i, party)) for i, party in enumerate(parties)]
            step["online_seconds"] = perf_counter() - started
            for reference, (left, right) in zip(references, zip(*(t.result() for t in tasks), strict=True), strict=True):
                result = reconstruct(left, right).view(np.int64)
                np.testing.assert_array_equal(result, reference)
                digest.update(result.astype("<i8").tobytes())

            ledger = step["material_per_party"]
            opened = ledger["masks"] + 2 * (ledger["core_triples"] + ledger["carry_triples"])
            wire = []
            for p, (frames, openings, remaining, uploaded) in zip(parties, before, strict=True):
                if (
                    p.peer.stats.sent_frames - frames != step["dependent_duplex_rounds"]
                    or p.runtime.stats.opened_elements - openings != opened
                    or remaining - p.preprocessing.remaining != step["inventory_entries"]
                ):
                    raise SharedMPCError("gate fusion peer execution differs from the admitted schedule")
                wire.append(p.peer.stats.uploaded_bytes - uploaded)
            step.update(peer_frame_bytes=wire, opened_ring_elements_per_party=opened)

        if any(i.remaining for i in inventories) or any(p.stats.received_frames != exchanges for p in peers):
            raise SharedMPCError("gate fusion did not exhaust both peer schedules")
        return dict(
            method=method or "packed_baseline", outputs_sha256=digest.hexdigest(), peer_exchanges=exchanges,
            opened_ring_elements_per_party=sum(step["opened_ring_elements_per_party"] for step in steps),
            floor_and_lookup_elements=sum(step["material_per_party"]["masks"] for step in steps),
            peer_frame_bytes=[sum(step["peer_frame_bytes"][i] for step in steps) for i in (0, 1)],
            encoded_record_bytes_by_holder=[packet.encoded.encoded_bytes for packet in packets],
            dealer_issue_and_encode_seconds=issued - began, holder_expansion_seconds=expanded - issued,
            online_seconds=sum(step["online_seconds"] for step in steps),
            key_bytes_per_party=admission.per_party_key_bytes + (lookups.key_bytes if lookups else 0),
            body_bytes_per_party=material, ready_bytes_by_holder=ready,
            peer_exchanges_by_pair=[step["dependent_duplex_rounds"] for step in steps],
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
        for peer in peers:
            await peer.close()


async def run_shared_gate_fusion_probe(*, decisions: int = 16, native_threads: int = 0) -> dict:
    if type(decisions) is not int or decisions % 2 or not 2 <= decisions <= 32:
        raise ValueError("gate fusion probe requires a whole number of pairs (2–32 decisions)")
    if type(native_threads) is not int or not 0 <= native_threads <= 8:
        raise ValueError("gate fusion probe requires 0–8 native threads")
    plan, _ = sustained_fixture(decisions=decisions)
    layers = plan.feedback.layers
    rng = np.random.default_rng(24)
    inputs = []
    for index in range(decisions // 2):
        pair = []
        for layer in layers:
            matrix = layer.mlp.gate_matrix
            bound = layer.bounds[-1]
            rows = rng.integers(-bound, bound + 1, size=(*PREFIX_ROWS, matrix.coefficients.shape[1]))
            corner = np.sign(matrix.coefficients[index % matrix.coefficients.shape[0]]).astype(np.int64) * bound
            rows.reshape(-1, rows.shape[-1])[:2] = (corner, -corner)
            pair.append(rows)
        inputs.append(tuple(pair))
    expected = [
        [integer_mlp_oracle(rows, layer.mlp, layer.attention.scale) for layer, rows in zip(layers, pair, strict=True)]
        for pair in inputs
    ]
    with ExitStack() as scope:
        if native_threads:
            scope.enter_context(native_point_preparation(threads=native_threads))
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())
        arms = [await _measure(layers, inputs, expected, method) for method in (None, "dense", "interval")]
    if len({arm["outputs_sha256"] for arm in arms}) != 1:
        raise SharedMPCError("gate fusion arms returned different MLP outputs")
    domains = []
    for i, layer in enumerate(layers):
        matrix = layer.mlp.gate_matrix
        bound, scale = layer.bounds[-1], layer.attention.scale
        slot = gate_activation_slot(matrix, inputs[0][i].shape, hidden_bound=bound, scale=scale,
                                    prefix=f"layer{i}.mlp", method="interval")
        row = slot.rows[0]
        domains.append(dict(
            hidden_bound=bound, scale=scale, projection_scale=matrix.scale,
            raw_gate_bound=matrix.scaled_bound(bound), gate_min=row.origin, gate_max=row.origin + len(row.values) - 1,
            cyclic_domain=row.domain, interval_evaluation_hmac_bound_per_pair_per_party=slot.evaluate_hmacs,
        ))
    return dict(
        schema="pllm.shared_gate_fusion_probe.v1", decisions=decisions, native_threads=native_threads,
        scope="local generated-fixture MLP kernels; staged dealer packets and unshaped in-process peer frames",
        limits=dict(floor_and_lookup_elements=16_384, key_bytes_per_party=2 << 20, body_bytes_per_party=8 << 20),
        domains=domains, arms=arms,
    )
