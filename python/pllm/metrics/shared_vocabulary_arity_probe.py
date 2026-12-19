"""Compare full-response admission and local selector execution for mixed arities."""

import asyncio
import hashlib
import json
from dataclasses import replace
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import _LocalSocket, exact_probe_schedule
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan
from pllm.runtime.shared_wide import WideComputeParty, prepare_wide_steps

from .shared_graph_scale_probe import vocabulary_graph_scale_fixture
from .shared_vocabulary_probe import _verify_choice


def _response_fixture():
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = replace(fused_vocabulary_plan(plan), precompute_embeddings=True)
    return width_vocabulary_plan(plan, batch_folded_gates=True)


def quote_arity_response(plan, arities, split_levels, split_exchanges, *, continuation_limit=None):
    """Price exact admitted schedule geometry, including the shared decoder allocator."""
    if type(split_exchanges) is not int or split_exchanges not in (2, 3):
        raise ValueError("split comparison must cost two or three exchanges")
    two_exchanges = split_exchanges == 2 and bool(split_levels)
    if arities is None:
        plan = replace(plan, vocabulary=replace(
            plan.vocabulary, split_selector_levels=split_levels, packed_split_two_exchange=two_exchanges,
        ))
    else:
        plan = mixed_arity_vocabulary_plan(
            plan, arities, split_selector_levels=split_levels, packed_split_two_exchange=two_exchanges,
        )
    quote = quote_vocabulary_graph_scale(plan, continuation_exchange_limit=continuation_limit)
    allocation = quote.get("allocated")
    ledger = allocation or quote.get("minimum_key")
    metrics = dict(
        arities=arities or (2,) * (plan.vocabulary.candidates.bit_length() - 1),
        binary_baseline=arities is None, split_levels=split_levels, split_exchanges=split_exchanges,
        status=quote["status"], binding=quote["binding"],
    )
    if ledger is not None:
        selector = [cost for name, cost in ledger["by_operation"].items() if name.startswith("vocabulary.")]
        rounds = ledger["exchanges_by_step"]
        metrics.update(
            ledger="allocated" if allocation else "minimum_key",
            **ledger["total"], selector_exchanges=sum(cost["exchanges"] for cost in selector),
            selector_key_bytes=sum(cost["key_bytes"] for cost in selector),
            selector_body_bytes=sum(cost["body_bytes"] for cost in selector),
            peak_continuation_exchanges=max(rounds[1:], default=None) if allocation else None,
            maximum_ring_opening_payload_bytes=quote["maximum_ring_opening_payload_bytes"],
            continuation_limit=quote.get("continuation_limit"),
        )
    return metrics


async def measure_arity_selection_local(plan, logits):
    """Measure one actual selector using fresh SDK material and in-process peer queues."""
    if (logits.dtype != np.int64 or logits.shape != (1, plan.candidates)
            or int(logits.min()) < -plan.logit_bound or int(logits.max()) > plan.logit_bound):
        raise SharedMPCError("generated logits violate private vocabulary input contract")
    operation = "vocabulary.1"
    graph = json.dumps(plan.graph_fields(), sort_keys=True, default=np.ndarray.tolist)
    digest = hashlib.sha256(graph.encode()).hexdigest()
    floors, products = plan.schedule(operation)
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    split = frozenset(name for name, _, _ in plan._comparison_geometry(operation)[:plan.split_selector_levels])
    started = perf_counter()
    prepared = prepare_wide_steps(
        uuid4().hex, digest, [(slots, products)], wide_arithmetic=True, adaptive_comparisons=True,
        pack_short_controls=True, pack_wide_controls=True, packed_split_operations=split,
        packed_split_two_exchange=plan.packed_split_two_exchange,
    )
    preparation_seconds = perf_counter() - started
    parties = []
    try:
        admission = prepared.admission
        fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-vocabulary-arity", digest, digest, digest,
            fingerprints, prepared.dependent_duplex_rounds, admission.schedule_digest,
        )
        queues = asyncio.Queue(), asyncio.Queue()
        peers = tuple(SharedPeerConnection(
            SharedSessionState(commitment, party=i), _LocalSocket(queues[i], queues[1 - i]),
            max_payload_bytes=128 << 10, authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
        ) for i in (0, 1))
        for i, inventory in enumerate(prepared.inventories):
            runtime = PartyRuntime(admission.session_id, i, burn_ledger=PreprocessingBurnLedger(
                capacity=prepared.inventory_entries_per_party,
            ))
            parties.append(WideComputeParty(runtime, peers[i], inventory, max_opening_elements=16_384))
        async with asyncio.TaskGroup() as group:
            for peer in peers:
                group.create_task(peer.handshake())
        inputs = prepared.dealer.split(logits, "logits")
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(plan.select(party, share, operation))
                     for party, share in zip(parties, inputs, strict=True)]
        selection_seconds = perf_counter() - started
        choices = [task.result() for task in tasks]
        index = int(np.argmax(logits[0]))
        token = index if plan.original_ids is None else plan.original_ids[index]
        verified = _verify_choice(
            tuple(choice.token for choice in choices), tuple(choice.embedding for choice in choices),
            peers, operation, plan, token, plan.embeddings[None, index:index + 1], set(),
        )
        if plan.projected_embeddings is not None:
            projection = reconstruct(*(choice.projected_embedding for choice in choices)).view(np.int64)
            reference = plan.projected_embeddings[None, index:index + 1]
            np.testing.assert_array_equal(projection, reference)
            verified["projected_embedding_sha256"] = hashlib.sha256(reference.astype("<i8").tobytes()).hexdigest()
        rounds = prepared.dependent_duplex_rounds
        if any(p.preprocessing.remaining or p.peer.stats.sent_frames != rounds
               or p.peer.stats.received_frames != rounds for p in parties):
            raise SharedMPCError("local arity execution differs from issued schedule")
        return dict(
            scope="local in-process peer queues; no WAN timing", **verified, dependent_duplex_rounds=rounds,
            key_bytes_per_party=admission.per_party_key_bytes,
            material_body_bytes_per_party=admission.per_party_material_body_bytes,
            floor_elements=admission.total_opened_elements, preparation_seconds=preparation_seconds,
            selection_seconds=selection_seconds, inventories_depleted=True,
        )
    finally:
        for inventory in prepared.inventories:
            inventory.cancel()
        for party in parties:
            await party.close()


async def run_vocabulary_arity_probe():
    """Quote early/late merges and verify actual split and wide selector parity locally."""
    baseline = _response_fixture()
    late_eight = (2,) * 5 + (8,)
    split_four_and_eight = (2, 2, 2, 4, 8)
    layouts = (
        None, (2,) * 6 + (4,), (2,) * 4 + (4, 4), late_eight, (2, 2, 4, 4, 4),
        (2,) * 4 + (16,), (2, 2, 8, 2, 2, 2), (4,) + (2,) * 6, (2, 2, 2, 32),
    )
    quotes = [
        quote_arity_response(baseline, layout, split_levels, split_exchanges, continuation_limit=64)
        for layout in layouts for split_levels in (2, 3) for split_exchanges in (3, 2)
    ]
    quotes.extend(
        quote_arity_response(baseline, layout, split_levels, split_exchanges, continuation_limit=64)
        for layout, split_levels in ((None, 4), (split_four_and_eight, 4), ((2, 2, 2, 8, 4), 4),
                                     (late_eight, 6), ((2,) * 4 + (4, 4), 5))
        for split_exchanges in (3, 2)
    )
    continuation_63 = [
        quote_arity_response(baseline, layout, split_levels, 2, continuation_limit=63)
        for layout, split_levels in ((None, 3), (split_four_and_eight, 4), (late_eight, 6),
                                     ((2,) * 4 + (4, 4), 5))
    ]
    stock = baseline._selector(1)
    logits = np.full((1, stock.candidates), -stock.logit_bound, dtype=np.int64)
    logits[0, [131, 255]] = stock.logit_bound
    local = []
    for split_levels in (2, 3):
        for split_exchanges in (3, 2):
            two = split_exchanges == 2
            binary = replace(stock, split_selector_levels=split_levels, packed_split_two_exchange=two)
            mixed = mixed_arity_vocabulary_plan(
                baseline, late_eight, split_selector_levels=split_levels, packed_split_two_exchange=two,
            )._selector(1)
            for label, selector in (("binary", binary), ("late8", mixed)):
                results = await measure_arity_selection_local(selector, logits)
                local.append(dict(arm=label, split_levels=split_levels, split_exchanges=split_exchanges, **results))
    for split_exchanges in (3, 2):
        selector = mixed_arity_vocabulary_plan(
            baseline, split_four_and_eight, split_selector_levels=4,
            packed_split_two_exchange=split_exchanges == 2,
        )._selector(1)
        results = await measure_arity_selection_local(selector, logits)
        local.append(dict(arm="split4-late8", split_levels=4, split_exchanges=split_exchanges, **results))
    return dict(
        schema="pllm.vocabulary_arity_probe.v1",
        quote_scope="estimates: full 256 × 16 width-16 two-layer response, unchanged SDK caps and allocation",
        quotes=quotes, continuation_63=continuation_63, local_selection=local,
    )
