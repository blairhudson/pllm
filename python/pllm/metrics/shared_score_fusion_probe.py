"""Local score-kernel comparison and offline full-response admission check."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_attention import _ScoreBounds
from pllm.runtime.shared_indexed import IndexedLookupSchedule, IndexedPartyInventory, issue_indexed_slot
from pllm.runtime.shared_mpc import (
    PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, SharedMPCError, SharedTensor, reconstruct,
)
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule, prepare_exact_probe
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_score_fusion import (
    ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule, projected_score_raw_bound,
)
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_wide import prepare_wide_steps

from .shared_context_probe import reuse_prefix_attention
from .shared_sustained_probe import sustained_fixture


_OPENINGS, _KEY_BYTES, _BODY_BYTES = 16_384, 2 << 20, 8 << 20
_SCORE_SUFFIXES = (".score_truncate", ".scale_truncate")


def _fixture(decisions: int):
    plan, _ = sustained_fixture(
        decisions=decisions, lookahead=True, score_method="zero_square", reciprocal_method="lookup",
    )
    plan = reuse_prefix_attention(plan)
    base_graph = hashlib.sha256(f"score-fusion-fixture-{decisions}".encode()).hexdigest()
    staged_fusion, staged_indexed = [], []
    for stop in range(2, decisions + 1, 2):
        fusion, indexed = [], []
        for i, layer in enumerate(plan.feedback.layers):
            attention = layer.attention
            hidden_bound = layer.bounds[0]
            qkv_bound = attention.projection.output_bound(hidden_bound)
            bounds = _ScoreBounds.build(attention.scale, attention.width, qkv_bound, qkv_bound)
            raw_bound = projected_score_raw_bound(
                attention.projection, query_heads=attention.query_heads, kv_heads=attention.kv_heads,
                width=attention.width, query_hidden_bound=hidden_bound, key_hidden_bound=hidden_bound,
            )
            fusion.append(ScoreFloorFusion(
                f"layer{i}.{stop}.attention.score_fusion", (1, attention.query_heads, 3, stop),
                attention.scale, bounds.coefficient, raw_bound, reuse_rows=True,
            ))
            ops = replace(attention, reciprocal_method="indexed").operations(
                f"layer{i}", batch=2, query_tokens=2, key_tokens=stop,
                hidden_bound=hidden_bound, reuse_attention=True,
            )
            indexed.extend(op.indexed for op in ops if op.indexed is not None)
        staged_fusion.append(tuple(fusion))
        staged_indexed.append(tuple(indexed))
    return plan.schedule(), ScoreFusionSchedule(base_graph, tuple(staged_fusion)), tuple(staged_indexed)


def _model_admission(carried, fusion, indexed_slots, *, fused: bool, indexed: bool) -> dict:
    """Run unchanged offline wide/compact SDK admission, reserving both sidecar costs."""
    stages = [
        ([(name, shape, bits) for name, shape, bits in floors if not (
            (fused and name.endswith(_SCORE_SUFFIXES)) or (indexed and name.endswith(".inverse_lookup"))
        )], core)
        for floors, core in carried
    ]
    floor_elements = sum(prod(shape) for floors, _ in stages for _, shape, _ in floors)
    index = IndexedLookupSchedule(fusion.graph_digest if fused else fusion.base_graph_digest,
                                  indexed_slots) if indexed else None
    limits = (_OPENINGS, _KEY_BYTES, _BODY_BYTES)
    if fused:
        limits = fusion.residual_budget()
    if index is not None:
        limits = index.residual_budget(opened_elements=limits[0], key_bytes=limits[1], body_bytes=limits[2])
    extra_elements, extra_keys, extra_body = (cap - left for cap, left in zip(
        (_OPENINGS, _KEY_BYTES, _BODY_BYTES), limits, strict=True,
    ))
    graph = index.graph_digest if index is not None else fusion.graph_digest if fused else fusion.base_graph_digest
    expanded = [(exact_probe_schedule(floors, "hybrid_tree")[0], core) for floors, core in stages]
    result = dict(fused=fused, indexed=indexed, floor_elements=floor_elements + extra_elements,
                  sidecar_key_bytes_per_party=extra_keys, sidecar_body_bytes_per_party=extra_body)
    try:
        material = prepare_wide_steps(
            uuid4().hex, graph, expanded, compact_comparisons=True, opened_element_budget=limits[0],
            max_key_bytes_per_party=limits[1], max_material_body_bytes_per_party=limits[2],
        )
    except SharedMPCError as exc:
        if "budget exceeded" not in str(exc) and "exceeds aggregate or stage material budget" not in str(exc):
            raise
        return dict(result, admitted=False, reason=str(exc))

    admission = material.admission
    idx_inv = fss_inv = ()
    try:
        if index is not None:
            idx_inv = tuple(IndexedPartyInventory(admission, party, index) for party in (0, 1))
            for stage in index.stages:
                for slot in stage:
                    issue_indexed_slot(slot, idx_inv)
            for inventory in idx_inv:
                inventory.seal()
        if fused:
            fss_inv = ScoreFusionDealer(
                fusion, admission.session_id, parent_admission=admission,
                indexed_schedule=index,
            ).issue()
            if any(inventory.ready_bytes != (
                sum(slot.key_bytes for slot in fusion.slots), sum(slot.body_bytes for slot in fusion.slots),
            ) for inventory in fss_inv):
                raise SharedMPCError("full-response fusion inventory differs from admission")
        return dict(
            result, admitted=True, key_bytes_per_party=admission.per_party_key_bytes + extra_keys,
            body_bytes_per_party=admission.per_party_material_body_bytes + extra_body,
            scheduled_duplex_exchanges=material.dependent_duplex_rounds + (
                len(fusion.slots) if fused else 0
            ) + (sum(map(len, index.stages)) if index is not None else 0),
        )
    finally:
        for inventory in (*material.inventories, *idx_inv, *fss_inv):
            inventory.cancel()


def _peers(session: str, graph: str, schedule: str, exchanges: int):
    queues = asyncio.Queue(), asyncio.Queue()
    fingerprints = ("a" * 64, "b" * 64)
    commitment = SharedSessionCommitment(
        session, "score-fusion-probe", graph, graph, graph, fingerprints, exchanges, schedule,
    )
    return tuple(SharedPeerConnection(
        SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
        max_payload_bytes=128 << 10, authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
    ) for i in (0, 1))


async def _legacy(party: SharedComputeParty, slot: ScoreFloorFusion, raw: SharedTensor) -> SharedTensor:
    runtime = party.runtime
    bits = slot.scale.bit_length() - 1
    stem = slot.operation_id.removesuffix(".score_fusion")
    dot = await party.truncate(raw, f"{stem}.score_truncate", bits=bits, signed_bound=slot.raw_bound)
    scaled = runtime.reinterpret_scale(runtime.mul_public(dot, slot.coefficient, "scaled"),
                                       slot.scale**2, "scaled")
    score = await party.truncate(
        scaled, f"{stem}.scale_truncate", bits=bits,
        signed_bound=(slot.raw_bound // slot.scale + 1) * slot.coefficient,
    )
    rows, cols = slot._positions()
    values = np.zeros(slot.shape, dtype=np.uint64)
    values[..., rows, cols] = score.values[..., rows, cols]
    if runtime.party == 0:
        values[..., rows, cols] += slot.scale
    return SharedTensor(raw.session_id, f"{stem}.value", raw.party, values, raw.scale)


async def _measure_kernel(schedule: ScoreFusionSchedule, rows: tuple[np.ndarray, ...], *, fused: bool) -> dict:
    session = uuid4().hex
    slots = schedule.slots
    input_dealer = ReferenceDealer(session, opened_element_budget=_OPENINGS)
    inputs = [input_dealer.split(raw, slot.operation_id, scale=slot.scale) for slot, raw in zip(slots, rows, strict=True)]
    began = perf_counter()
    inv = ()
    peers = ()
    try:
        if fused:
            dealer = ScoreFusionDealer(schedule, session)
            inv = dealer.issue()
            key_bytes, body_bytes = inv[0].ready_bytes
            rounds = len(slots)
            peers = _peers(session, dealer.graph_digest, dealer.schedule_digest, rounds)
            parties = tuple(ScoreFusionParty(
                PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=len(slots))),
                peers[i], inv[i], max_opening_elements=_OPENINGS,
            ) for i in (0, 1))
        else:
            floors = [
                (slot.operation_id.removesuffix(".score_fusion") + suffix, slot.shape, slot.scale.bit_length() - 1)
                for slot in slots for suffix in _SCORE_SUFFIXES
            ]
            exact, carries = exact_probe_schedule(floors, "fss")
            assert not carries
            admission = input_dealer.admit_exact_session(
                schedule.base_graph_digest, exact, max_key_bytes_per_party=_KEY_BYTES,
                max_material_body_bytes_per_party=_BODY_BYTES,
            )
            inv = tuple(LocalPreprocessingInventory(session, i, capacity=len(exact)) for i in (0, 1))
            issued, other = prepare_exact_probe(input_dealer, inv, exact, {}, {})
            if issued != other:
                raise SharedMPCError("baseline roles received different material sizes")
            key_bytes, body_bytes = issued.key_bytes, issued.body_bytes
            rounds = 2 * len(exact)
            peers = _peers(session, admission.graph_digest, admission.schedule_digest, rounds)
            for inventory in inv:
                inventory.bind_exact_admission(admission)
            parties = tuple(SharedComputeParty(
                PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=len(exact))),
                peers[i], inv[i], max_opening_elements=_OPENINGS, truncation="fss",
            ) for i in (0, 1))
        preparation_seconds = perf_counter() - began
        await asyncio.gather(*(peer.handshake() for peer in peers))
        online_seconds = 0.0
        digest = hashlib.sha256()
        for slot, raw, shares in zip(slots, rows, inputs, strict=True):
            began = perf_counter()
            pair = await asyncio.gather(*(
                party.evaluate(slot, share) if fused else _legacy(party, slot, share)
                for party, share in zip(parties, shares, strict=True)
            ))
            online_seconds += perf_counter() - began
            expected = np.zeros(slot.shape, dtype=np.int64)
            q, k = slot._positions()
            expected[..., q, k] = slot.scale + (raw[..., q, k] // slot.scale) * slot.coefficient // slot.scale
            result = reconstruct(*pair).view(np.int64)
            np.testing.assert_array_equal(result, expected)
            if any(share.values[..., np.logical_not(_visible(slot))].any() for share in pair):
                raise SharedMPCError("score fusion probe found a nonzero causal padding share")
            digest.update(result.astype("<i8").tobytes())
        if any(inventory.remaining for inventory in inv) or any(
            peer.stats.sent_frames != rounds or peer.stats.received_frames != rounds for peer in peers
        ):
            raise SharedMPCError("score fusion probe consumed a different schedule")
        return dict(
            fused=fused, key_bytes_per_party=key_bytes, offline_body_bytes_per_party=body_bytes,
            preparation_seconds=preparation_seconds, online_seconds=online_seconds,
            first_opening_elements_per_party=sum(slot.elements if fused else 2 * prod(slot.shape) for slot in slots),
            measured_duplex_exchanges=rounds, outputs_sha256=digest.hexdigest(),
            peer_frame_bytes=[peer.stats.uploaded_bytes for peer in peers],
            ring_opened_elements_per_party=[party.runtime.stats.opened_elements for party in parties],
        )
    finally:
        for inventory in inv:
            inventory.cancel()
        for peer in peers:
            await peer.close()


def _visible(slot: ScoreFloorFusion) -> np.ndarray:
    mask = np.zeros(slot.shape[-2:], dtype=bool)
    mask[slot._positions()] = True
    return mask


async def run_score_fusion_probe(*, decisions: int) -> dict:
    if decisions not in (16, 32):
        raise ValueError("score fusion probe requires the 16- or 32-decision generated fixture")
    carried, schedule, indexed = _fixture(decisions)
    rng = np.random.default_rng(24)
    raw = tuple(rng.integers(-slot.raw_bound, slot.raw_bound + 1, size=slot.shape) for slot in schedule.slots)
    legacy = await _measure_kernel(schedule, raw, fused=False)
    fused = await _measure_kernel(schedule, raw, fused=True)
    if legacy["outputs_sha256"] != fused["outputs_sha256"]:
        raise SharedMPCError("score fusion arms returned different score outputs")
    model = [
        _model_admission(carried, schedule, indexed, fused=f, indexed=i)
        for f, i in ((False, False), (False, True), (True, False), (True, True))
    ]
    return dict(
        schema="pllm.shared_score_fusion_probe.v1", decisions=decisions,
        scope="local score kernel; offline full-response preparation only; unshaped in-process peers, no WAN",
        limits=dict(floor_elements=_OPENINGS, key_bytes_per_party=_KEY_BYTES, material_body_bytes_per_party=_BODY_BYTES),
        active_scores=sum(slot.elements for slot in schedule.slots),
        saved_floor_elements=legacy["first_opening_elements_per_party"] - fused["first_opening_elements_per_party"],
        raw_bounds=sorted({slot.raw_bound for slot in schedule.slots}),
        fused_issue_hmac_bound=sum(slot.issue_hmacs for slot in schedule.slots),
        fused_evaluate_hmac_bound_per_party=sum(slot.evaluate_hmacs for slot in schedule.slots),
        score_kernel=[legacy, fused], model_offline_admission=model,
    )
