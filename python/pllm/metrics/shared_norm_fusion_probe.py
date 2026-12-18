"""Local execution of exact norm kernels at all sustained fixture positions."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from math import prod
from time import perf_counter

import numpy as np

from pllm.deployment.network import integer
from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm import NetworkSharedRMSNorm, RMSNormApproximation
from pllm.runtime.shared_norm_fusion import RMSNormLookupMethod
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule, norm_oracle
from pllm.runtime.shared_prefix import PREFIX_ROWS
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_wide import WideComputeParty

from .shared_cycle_probe import _wide_packets
from .shared_sustained_probe import sustained_fixture


@dataclass(frozen=True, slots=True)
class _NormCall:
    prefix: str
    approximation: RMSNormApproximation
    signed_bound: int
    rows: np.ndarray
    fuse_tail: bool = False

    @property
    def oracle(self) -> np.ndarray:
        width = self.rows.shape[-1]
        return norm_oracle(self.rows.reshape(-1, width), self.approximation, True)[0].reshape(self.rows.shape)


def _fixture(decisions: int, *, fuse_tail: bool) -> tuple[tuple[_NormCall, ...], ...]:
    plan, prompt = sustained_fixture(decisions=decisions)
    rng = np.random.default_rng(24)
    steps = []
    for stop in range(2, decisions + 1, 2):
        calls = []
        for i, layer in enumerate(plan.feedback.layers):
            for name, approximation, bound in (
                ("pre", layer.before_attention, layer.input_bound), ("post", layer.before_mlp, layer.bounds[2]),
            ):
                shape = (*PREFIX_ROWS, approximation.weight.size)
                rows = rng.integers(-bound, bound + 1, size=shape, dtype=np.int64)
                # Include prompt candidates and both signed endpoints in the same fixture geometry.
                if (stop, i, name) == (2, 0, "pre"):
                    rows[0, :1] = prompt[0]
                    rows[0, 1:] = plan.feedback.embeddings
                else:
                    rows[0, -1, :2] = (-bound, bound)
                calls.append(_NormCall(f"layer{i}.{stop}.{name}", approximation, bound, rows, fuse_tail))
        steps.append(tuple(calls))
    return tuple(steps)


def _schedule(calls, *, compact_staircase: bool, lookup_method: RMSNormLookupMethod | None):
    stages, lookup_stages = [], []
    for step in calls:
        floors, products, lookups = [], {}, []
        for call in step:
            name, shape = call.prefix, call.rows.shape
            floors.extend(call.approximation.exact_truncation_schedule(
                shape, call.signed_bound, prefix=name, refine_inverse=True, staircase=True,
                compact_staircase=compact_staircase, fuse_tail=call.fuse_tail,
                lookup_method=lookup_method, lookups=lookups,
            ))
            products[f"{name}.normalize"] = shape
            if lookup_method != "square_inverse_interval":
                products[f"{name}.square"] = shape
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, products, carries))
        lookup_stages.append(tuple(lookups))
    return stages, lookup_stages


async def _measure(calls, *, compact_staircase=False, lookup_method=None) -> dict:
    began = perf_counter()
    stages, lookup_stages = _schedule(calls, compact_staircase=compact_staircase, lookup_method=lookup_method)
    manifest = json.dumps([
        "pllm.shared_norm_fusion_probe.v1", compact_staircase, lookup_method,
        [[(call.prefix, call.rows.shape, call.signed_bound, call.fuse_tail, asdict(call.approximation))
          for call in step] for step in calls],
    ], sort_keys=True, default=np.ndarray.tolist)
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    lookups = CycleLookups.bind(digest, lookup_stages, stages) if any(lookup_stages) else None
    schedule_seconds = perf_counter() - began
    began = perf_counter()
    admission, packets, steps, body_bytes = _wide_packets(digest, stages, method="fused", lookups=lookups)
    issue_seconds = perf_counter() - began
    inventories, peers = [], ()
    try:
        began = perf_counter()
        entries = sum(step["inventory_entries"] for step in steps)
        rounds = sum(step["dependent_duplex_rounds"] for step in steps)
        discarded = sum(step["packed_point_key_bytes_per_party"] for step in steps)
        encoded_bytes = [packet.encoded.encoded_bytes for packet in packets]
        ready_bytes = []
        for i, packet in enumerate(packets):
            packet.stage(admission.session_id, i)
            ready = packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            ready_bytes.append(ready.body_bytes)
            if ready.array_bytes + ready.point_key_body_bytes + discarded != body_bytes or inventory.remaining != entries:
                raise SharedMPCError("norm packet READY material differs from admission")
        expansion_seconds = perf_counter() - began
        identities = ("a" * 64, "b" * 64)
        commitment = SharedSessionCommitment(
            admission.session_id, "norm-fusion-probe", digest, admission.graph_digest, digest,
            identities, rounds, admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        peers = tuple(SharedPeerConnection(
            SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
            max_payload_bytes=128 << 10, authenticated_peer_fingerprint=identities[1 - i], timeout_seconds=5,
        ) for i in (0, 1))
        parties = tuple(WideComputeParty(
            PartyRuntime(admission.session_id, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
            peers[i], inventory, max_opening_elements=16_384,
        ) for i, inventory in enumerate(inventories))
        await asyncio.gather(*(peer.handshake() for peer in peers))
        dealer = ReferenceDealer(admission.session_id)
        checksum = hashlib.sha256()
        online_seconds = 0.0
        for index, step in enumerate(calls):
            before = [(p.peer.stats.sent_frames, p.preprocessing.remaining, p.runtime.stats.opened_elements)
                      for p in parties]
            for call in step:
                shares = dealer.split(call.rows, f"{call.prefix}.input", scale=call.approximation.scale)
                began = perf_counter()
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(NetworkSharedRMSNorm(
                        party, call.approximation, prefix=call.prefix, refine_inverse=True, staircase=True,
                        compact_staircase=compact_staircase, fuse_tail=call.fuse_tail, lookup_method=lookup_method,
                    ).run(share, signed_bound=call.signed_bound)) for party, share in zip(parties, shares, strict=True)]
                online_seconds += perf_counter() - began
                actual = reconstruct(*(task.result() for task in tasks)).view(np.int64)
                np.testing.assert_array_equal(actual, call.oracle)
                checksum.update(actual.astype("<i8").tobytes())
            plan = steps[index]
            material = plan["material_per_party"]
            for party, (frames, ready, opened) in zip(parties, before, strict=True):
                if (
                    party.peer.stats.sent_frames - frames != plan["dependent_duplex_rounds"]
                    or ready - party.preprocessing.remaining != plan["inventory_entries"]
                    or party.runtime.stats.opened_elements - opened != material["masks"] + 2 * (
                        material["core_triples"] + material["carry_triples"]
                    )
                ):
                    raise SharedMPCError("norm execution differs from admitted stage counts")
        if any(p.preprocessing.remaining or p.peer.stats.received_frames != rounds for p in parties):
            raise SharedMPCError("norm execution left unconsumed material or frames")
        return dict(
            compact_staircase=compact_staircase, lookup_method=lookup_method,
            norm_calls=sum(map(len, calls)), norm_rows=sum(prod(call.rows.shape[:-1]) for step in calls for call in step),
            dependent_duplex_exchanges=rounds,
            floor_elements=admission.total_opened_elements,
            lookup_elements=sum(slot.elements for stage in lookup_stages for slot in stage),
            ring_opened_elements_per_party=[p.runtime.stats.opened_elements for p in parties],
            directed_local_peer_frame_bytes=[peer.stats.uploaded_bytes for peer in peers],
            key_bytes_per_party=admission.per_party_key_bytes + (lookups.key_bytes if lookups else 0),
            body_bytes_per_party=body_bytes, encoded_bytes_per_party=encoded_bytes, ready_bytes_per_party=ready_bytes,
            depleted_entries_by_party=[p.preprocessing.remaining for p in parties],
            schedule_seconds=schedule_seconds, issue_and_encode_seconds=issue_seconds,
            holder_expansion_seconds=expansion_seconds, online_seconds=online_seconds,
            output_sha256=checksum.hexdigest(),
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
        for peer in peers:
            await peer.close()


async def run_shared_norm_fusion_probe(*, decisions: int = 16, threads: int = 4, fuse_tail: bool = False) -> dict:
    """Compare real norm executions with fresh delivered-format stock and matched inputs."""
    if type(decisions) is not int or decisions not in (16, 32):
        raise ValueError("norm fusion probe requires the 16- or 32-decision fixture")
    integer(threads, "threads", minimum=0, maximum=8)
    calls = _fixture(decisions, fuse_tail=fuse_tail)
    with ExitStack() as scope:
        if threads:
            scope.enter_context(native_point_preparation(threads=threads))
            scope.enter_context(NativeArithmeticExecutor(threads=threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=threads).activate())
        arms = [
            await _measure(calls, compact_staircase=compact, lookup_method=method)
            for compact, method in (
                (False, None), (True, None), (False, "inverse_dense"), (False, "inverse_interval"),
                (False, "square_inverse_interval"),
            )
        ]
    if len({arm["output_sha256"] for arm in arms}) != 1:
        raise SharedMPCError("norm fusion arms disagree")
    return dict(
        schema="pllm.shared_norm_fusion_probe.v1", fixture_decisions=decisions, native_threads=threads,
        scope="local norm subset at sustained fixture shapes and bounds; unshaped in-process peers; no WAN",
        inputs="fixture initial prompt and embeddings; seeded bounded rows for other norms",
        limits=dict(floor_and_lookup_elements=16_384, key_bytes_per_party=2 << 20, body_bytes_per_party=8 << 20),
        shape=list(calls[0][0].rows.shape), signed_bounds=[call.signed_bound for call in calls[0]],
        fuse_tail=fuse_tail, arms=arms,
    )
