"""Measure packed score keys on the admitted second-layer score contract."""

from __future__ import annotations

import asyncio
import hashlib
from collections import Counter
from dataclasses import replace
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_mpc import PartyRuntime, ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_score_fusion import ScoreFloorFusion, ScoreFusionDealer, ScoreFusionParty, ScoreFusionSchedule

from .shared_graph_scale_probe import combined_graph_scale_plan, graph_scale_fixture, integrated_graph_scale_plan
from .shared_score_fusion_probe import _peers


async def _measure(
    slots: tuple[ScoreFloorFusion, ...], raw_scores: tuple[np.ndarray, ...],
) -> dict:
    graph = hashlib.sha256(b"score-compression-probe.v1").hexdigest()
    schedule = ScoreFusionSchedule(graph, tuple((slot,) for slot in slots))
    session = uuid4().hex
    dealer = ScoreFusionDealer(schedule, session)
    source = ReferenceDealer(session)
    inputs = tuple(source.split(raw, slot.operation_id, scale=slot.scale)
                   for slot, raw in zip(slots, raw_scores, strict=True))
    began = perf_counter()
    inventories = dealer.issue()
    issue_seconds = perf_counter() - began
    rounds = sum(slot.exchanges for slot in slots)
    peers = _peers(session, dealer.graph_digest, dealer.schedule_digest, rounds)
    parties = tuple(ScoreFusionParty(PartyRuntime(session, i), peers[i], inventories[i], max_opening_elements=16_384)
                    for i in (0, 1))
    issued = [inventory.ready_bytes for inventory in inventories]
    admitted = sum(slot.key_bytes for slot in slots), sum(slot.body_bytes for slot in slots)
    if any(count != admitted for count in issued):
        raise SharedMPCError("score compression issued a different footprint than admitted")
    online_seconds = 0.0
    output_digest = hashlib.sha256()
    selector_digest = hashlib.sha256()
    selector_outputs = slots[0].selector_outputs
    encodings = Counter(slot.encoding for slot in slots)
    try:
        await asyncio.gather(*(peer.handshake() for peer in peers))
        for slot, raw, shares in zip(slots, raw_scores, inputs, strict=True):
            began = perf_counter()
            if selector_outputs:
                pair = await asyncio.gather(*(p.evaluate_with_selectors(slot, v)
                                              for p, v in zip(parties, shares, strict=True)))
                outputs, indicator_shares = zip(*pair, strict=True)
            else:
                outputs = await asyncio.gather(*(p.evaluate(slot, v) for p, v in zip(parties, shares, strict=True)))
            online_seconds += perf_counter() - began
            expected = np.zeros(raw.shape, dtype=np.int64)
            rows, cols = slot._positions()
            expected[..., rows, cols] = slot.scale + (raw[..., rows, cols] // slot.scale) * slot.coefficient // slot.scale
            actual = reconstruct(*outputs).view(np.int64)
            np.testing.assert_array_equal(actual, expected)
            output_digest.update(actual.astype("<i8").tobytes())
            if selector_outputs:
                thresholds = np.array(slot.score_alphabet[1:], dtype=np.int64)
                indicators = reconstruct(*indicator_shares)
                np.testing.assert_array_equal(indicators, expected[..., None] >= thresholds)
                selector_digest.update(indicators.astype("<u8").tobytes())

        consumed = [inventory.consumed_bytes for inventory in inventories]
        openings = [party.runtime.stats.opened_elements for party in parties]
        if (issued != consumed or any(inventory.ready_bytes != (0, 0) for inventory in inventories)
                or any(peer.stats.sent_frames != rounds or peer.stats.received_frames != rounds for peer in peers)
                or any(count != sum(slot.opened_elements for slot in slots) for count in openings)):
            raise SharedMPCError("score compression consumed a different footprint than admitted")
        return dict(
            encoding=slots[0].encoding if len(encodings) == 1 else "mixed", selector_outputs=selector_outputs,
            slots_by_encoding=dict(encodings),
            admitted_key_bytes_per_party=admitted[0], admitted_body_bytes_per_party=admitted[1],
            issued_key_bytes_by_party=[key for key, _ in issued],
            consumed_key_bytes_by_party=[key for key, _ in consumed],
            issued_body_bytes_by_party=[body for _, body in issued],
            consumed_body_bytes_by_party=[body for _, body in consumed],
            actual_duplex_exchanges=rounds, actual_ring_openings_by_party=openings,
            conversion_bits_per_party=sum(slot.conversion_bits for slot in slots),
            boolean_beaver_opening_bits_per_party=sum(slot.boolean_opening_bits for slot in slots),
            issue_key_hmacs_bound=sum(slot.issue_hmacs for slot in slots),
            evaluate_key_hmacs_bound_per_party=sum(slot.evaluate_hmacs for slot in slots),
            peer_frame_bytes_by_party=[peer.stats.uploaded_bytes for peer in peers],
            issue_seconds=issue_seconds, online_seconds=online_seconds, score_sha256=output_digest.hexdigest(),
            selector_sha256=selector_digest.hexdigest() if selector_outputs else None,
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for peer in peers:
            await peer.close()


async def run_score_compression_probe(*, decisions: int = 48) -> dict:
    """Compare the actual material and exhaustive scores using local authenticated peers."""
    plan, _ = graph_scale_fixture(width=4, decisions=decisions)
    plan = integrated_graph_scale_plan(combined_graph_scale_plan(plan))
    lookup_stages = []
    plan.schedule(lookup_stages=lookup_stages)
    slots = tuple(slot for stage in lookup_stages for slot in stage
                  if isinstance(slot, ScoreFloorFusion) and slot.operation_id.startswith("layer1."))
    raw_bound = slots[0].raw_bound
    if any(slot.raw_bound != raw_bound for slot in slots):
        raise SharedMPCError("second-layer benchmark requires a uniform public score bound")
    rng = np.random.default_rng(24)
    rows = tuple(rng.integers(-raw_bound, raw_bound + 1, size=slot.shape) for slot in slots)
    exhaustive = replace(slots[0], operation_id="exhaustive", shape=(1, 1, 1, 2 * raw_bound + 1), reuse_rows=False)
    all_scores = np.arange(-raw_bound, raw_bound + 1, dtype=np.int64).reshape(exhaustive.shape)
    arms = {}
    for encoding, selectors in (("interval", False), ("packed_point", False),
                                ("interval", True), ("packed_point", True), ("boolean_selectors", True)):
        name = f"{encoding}_selectors" if selectors and encoding != "boolean_selectors" else encoding
        kernel = tuple(replace(slot, encoding=encoding, selector_outputs=selectors) for slot in slots)
        exhaustive_slot = replace(exhaustive, encoding=encoding, selector_outputs=selectors)
        arms[name] = dict(
            second_layer=await _measure(kernel, rows),
            exhaustive=await _measure((exhaustive_slot,), (all_scores,)),
        )
        if selectors and encoding != "interval":
            mixed = replace(kernel[0], encoding="interval"), *kernel[1:]
            arms[name]["mixed_second_layer"] = await _measure(mixed, rows)
    for section in ("second_layer", "exhaustive", "mixed_second_layer"):
        results = [arm[section] for arm in arms.values() if section in arm]
        if section == "mixed_second_layer":
            results.append(arms["packed_point_selectors"]["second_layer"])
        if len({result["score_sha256"] for result in results}) != 1:
            raise SharedMPCError("score compression arms returned different outputs")
        if len({result["selector_sha256"] for result in results if result["selector_outputs"]}) != 1:
            raise SharedMPCError("score compression arms returned different selectors")
    return dict(
        schema="pllm.shared_score_compression_probe.v1",
        scope="local authenticated second-layer score kernel; unshaped in-process peers, no WAN",
        model_width=4, decisions=decisions, binary_candidates=2, reuse_prefix=True, compact_lookups=True,
        aggregate_equal_scores=True, precompute_embeddings=True, active_scores=sum(slot.elements for slot in slots),
        score_bounds=[-raw_bound, raw_bound], domain_bits=slots[0].bits,
        score_alphabet=slots[0].score_alphabet, exhaustive_inputs=all_scores.size, arms=arms,
    )
