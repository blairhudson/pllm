"""Measure stocked and replenished radix vocabulary feedback over paced TCP."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, replace
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import (
    ADAPTIVE_BODY_LIMIT, ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT, AdaptiveComparisonPolicy,
    adaptive_comparison_policy,
)
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_cycle_wide import CycleLookups, packetize_wide_preparation
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_floor_pack import WIDE_ARITHMETIC_BITS, packed_floor_key_bytes
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule, party_truncation
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment
from pllm.runtime.shared_vocabulary_delivery import issue_vocabulary_packets
from pllm.runtime.shared_vocabulary_feedback import VocabularyFeedbackPlan
from pllm.runtime.shared_wide import packed_split_key_bytes, prepare_wide_steps

from .shared_cycle_probe import _deliver_packets
from .shared_graph_scale_probe import vocabulary_graph_scale_fixture
from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps
from .shared_vocabulary_probe import (
    _TRUNCATION, _VocabularyFeedbackExecution, _feedback_oracle, _validate_feedback_prompt, vocabulary_fixture,
)
from .shared_vocabulary_radix_probe import vocabulary_radix_admission_refusals

_FINGERPRINTS = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))

VocabularyPlanTransform = Callable[[VocabularyFeedbackPlan], VocabularyFeedbackPlan]


def _wide_schedule(plan, digest):
    lookup_stages = []
    stages = []
    for floors, core in plan.schedule(lookups=lookup_stages):
        slots, carries = exact_probe_schedule(floors, _TRUNCATION)
        stages.append((slots, core, carries))
    lookups = CycleLookups.bind(digest, lookup_stages, stages) if any(lookup_stages) else None
    if any(plan.comparison_schedule()):
        raise SharedMPCError("single-opening cycle must use ordinary exact floor slots")
    return stages, lookups


def _issue_wide_packets(digest, schedule, *, packed_split_operations=frozenset()):
    stages, lookups = schedule
    limits = lookups.residual if lookups else (ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT, ADAPTIVE_BODY_LIMIT)
    wide_steps = [(slots, core) for slots, core, _ in stages]
    allocation = GlobalFloorSchedule.from_wide_steps(
        wide_steps, lookups=lookups, wide_arithmetic=True, packed_split_operations=packed_split_operations,
    )
    with adaptive_comparison_policy(AdaptiveComparisonPolicy(), global_schedule=allocation):
        issued = prepare_wide_steps(
            uuid4().hex, lookups.graph_digest if lookups else digest, wide_steps,
            opened_element_budget=limits[0], max_key_bytes_per_party=limits[1],
            max_material_body_bytes_per_party=limits[2], wide_arithmetic=True, adaptive_comparisons=True,
            pack_short_controls=True, pack_wide_controls=True, for_delivery=True,
            packed_split_operations=packed_split_operations,
        )
    try:
        steps = []
        lookup_stages = lookups.stages if lookups else ((),) * len(stages)
        for index, ((floors, core), step, slots) in enumerate(
            zip(wide_steps, issued.steps, lookup_stages, strict=True), start=1,
        ):
            # Selector slots retain their committed prefix across move implementations.
            selector_prefix = f"vocabulary.{index}."
            selector_floors = [slot for slot in floors if slot.operation_id.startswith(selector_prefix)]
            if not selector_floors or any(slot.bits != WIDE_ARITHMETIC_BITS for slot in selector_floors):
                raise SharedMPCError("single-opening selector differs from packed wide floor schedule")
            selector_keys = sum(
                packed_split_key_bytes(prod(slot.shape)) if slot.operation_id in packed_split_operations
                else packed_floor_key_bytes(slot.bits, prod(slot.shape)) for slot in selector_floors
            )
            selector_rounds = sum(3 if slot.operation_id in packed_split_operations else 1
                                  for slot in selector_floors) + sum(name.startswith(selector_prefix) for name in core)
            ledger = asdict(step.material)
            ledger["masks"] += sum(slot.elements for slot in slots)
            ledger["key_bytes"] += sum(slot.key_bytes for slot in slots)
            ledger["body_bytes"] += sum(slot.body_bytes for slot in slots)
            rounds = step.rounds + sum(slot.exchanges for slot in slots)
            steps.append(dict(
                local_preparation_seconds=step.seconds, material_per_party=ledger,
                inventory_entries=step.entries + len(slots), dependent_duplex_rounds=rounds,
                selector_key_bytes_per_party=selector_keys,
                decoder_key_bytes_per_party=ledger["key_bytes"] - selector_keys,
                selector_exchanges=selector_rounds, decoder_exchanges=rounds - selector_rounds,
                decoder_lookup_key_bytes_per_party=sum(slot.key_bytes for slot in slots),
                direct_table_bytes_per_party=step.direct_table_bytes,
                packed_point_key_bytes_per_party=step.packed_point_key_bytes,
            ))
        packets = packetize_wide_preparation(issued, lookups=lookups)
    except BaseException:
        for inventory in issued.inventories:
            inventory.cancel()
        raise
    return issued.admission, packets, steps


async def _prepare_row(link, plan, prompt, schedule, native_threads):
    began = perf_counter()
    packets = ()
    inventories = []
    digest, *stages = schedule
    wide = plan.vocabulary.single_opening
    try:
        if wide:
            admission, packets, steps = _issue_wide_packets(
                digest, stages, packed_split_operations=plan.packed_split_operations(),
            )
        else:
            admission, packets, issued = issue_vocabulary_packets(digest, *stages)
            steps = [
                dict(
                    local_preparation_seconds=step.seconds, material_per_party=asdict(step.material),
                    inventory_entries=step.entries, dependent_duplex_rounds=step.rounds,
                    vocabulary_comparison_key_bytes=step.comparison_key_bytes,
                )
                for step in issued
            ]
        issued_at = perf_counter()
        delivery = await _deliver_packets(link, admission.session_id, packets)
        expansion_began = perf_counter()
        holders = []
        entries = sum(step["inventory_entries"] for step in steps)
        material = sum(step["material_per_party"]["body_bytes"] for step in steps)
        keys = sum(step["material_per_party"]["key_bytes"] for step in steps)
        discarded = sum(step.get("packed_point_key_bytes_per_party", 0) for step in steps)
        # The holder counts retained dense comparison tables as arrays.
        dense_tables = sum(step.get("direct_table_bytes_per_party", 0) for step in steps)
        with native_point_preparation(threads=native_threads) if native_threads else nullcontext():
            for packet in packets:
                started = perf_counter()
                footprint = packet.prepare_offline()
                inventory = packet.take_inventory()
                inventories.append(inventory)
                if (footprint.array_bytes + footprint.point_key_body_bytes + discarded != material
                        or footprint.point_key_body_bytes + dense_tables + discarded != keys
                        or inventory.remaining != entries):
                    raise SharedMPCError("vocabulary READY inventory differs from dealer admission")
                holders.append(dict(
                    holder_expansion_seconds=perf_counter() - started,
                    ready_bytes=footprint.body_bytes, prepared_point_prefix_bytes=footprint.comparison_table_bytes,
                ))
        expanded_at = perf_counter()
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-vocabulary-cycle", digest, admission.graph_digest, digest,
            _FINGERPRINTS, sum(step["dependent_duplex_rounds"] for step in steps), admission.schedule_digest,
        )
        prompt_shares = ReferenceDealer(admission.session_id).split(
            prompt, "prompt", scale=plan.vocabulary.embedding_scale,
        )
        prepared = _PreparedSharedSteps(
            commitment, entries, party_truncation(_TRUNCATION), native_threads, steps,
            (tuple(inventories), [prompt_shares, *((None, None) for _ in steps[1:])]),
        )
        metrics = dict(
            session_id=admission.session_id, schedule_digest=admission.schedule_digest,
            dealer_issue_and_encode_seconds=issued_at - began, dealer_delivery=delivery,
            holder_expansion_seconds=expanded_at - expansion_began, holders=holders,
            material_body_bytes_per_party=material, key_bytes_per_party=keys,
            # Wide admission excludes the separately budgeted indexed lookups.
            floor_elements=sum(step["material_per_party"]["masks"] for step in steps),
            ready_entries_per_party=entries, seconds=perf_counter() - began,
        )
        if wide:
            metrics.update(
                graph_fingerprint=admission.graph_digest,
                selector_key_bytes_per_party=sum(step["selector_key_bytes_per_party"] for step in steps),
                decoder_key_bytes_per_party=sum(step["decoder_key_bytes_per_party"] for step in steps),
            )
        return prepared, metrics
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    finally:
        for packet in packets:
            packet.cancel()


async def _execute_row(link, plan, expected, prepared):
    execution = _VocabularyFeedbackExecution(plan, expected)
    try:
        result = await execute_shared_steps(link, prepared, execution.execute, execution.verify)
        if any(runner.party.preprocessing.remaining or runner.party.peer.state.status is not SessionStatus.CLOSED
               for runner in execution.runners):
            raise SharedMPCError("vocabulary response did not fully deplete and retire")
        return dict(
            result, depleted_entries_by_party=[0, 0], peers_closed=True,
            peer_tcp_bytes=sum(result["wan"]["directed_stream_bytes"].values()),
            dependent_duplex_rounds=sum(step["dependent_duplex_rounds"] for step in result["steps"]),
        )
    finally:
        execution.cancel()


async def _measure_cycles(link, plan, prompt, expected, count, native_threads, compile_seconds, *, fused_decoder=False):
    started = perf_counter()
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    wide = plan.vocabulary.single_opening
    stages = _wide_schedule(plan, digest) if wide else (plan.schedule(), plan.comparison_schedule())
    schedule = digest, *stages
    schedule_seconds = perf_counter() - started
    stock = SharedCycleStock()
    cycles = []

    async def fill():
        return await stock.refill(lambda: _prepare_row(link, plan, prompt, schedule, native_threads))

    try:
        cold_began = perf_counter()
        initial = current = await fill()
        full_began = perf_counter()
        for index in range(count):
            began = perf_counter()
            result = await stock.respond(lambda row: _execute_row(link, plan, expected, row))
            depleted = perf_counter()
            depleted_phase = stock.phase
            if depleted_phase is not CyclePhase.EMPTY:
                raise SharedMPCError("vocabulary stock did not retire before refill")
            replacement = await fill()
            cycles.append(dict(
                cycle=index + 1, executed_session_id=current["session_id"], execution=result,
                stock_after_response=depleted_phase.value, stock_after_refill=stock.phase.value,
                pre_stocked_response_seconds=depleted - began, full_cycle_seconds=perf_counter() - began,
                replacement=replacement,
            ))
            current = replacement
        ended = perf_counter()
        if stock.phase is not CyclePhase.READY:
            raise SharedMPCError("vocabulary cycle did not finish replenished")
    finally:
        stock.close()
    fills = [initial, *(cycle["replacement"] for cycle in cycles)]
    rounds = [step["dependent_duplex_rounds"] for step in cycles[0]["execution"]["steps"]]
    if any([step["dependent_duplex_rounds"] for step in cycle["execution"]["steps"]] != rounds for cycle in cycles):
        raise SharedMPCError("replenished vocabulary response changed its exchange schedule")
    full = ended - full_began
    cold = ended - cold_began
    stocked = sum(cycle["pre_stocked_response_seconds"] for cycle in cycles)
    online = sum(step["online_seconds"] for cycle in cycles for step in cycle["execution"]["steps"])
    committed = count * plan.decisions
    dealer_bytes = [
        sum(transfer["tcp_stream_bytes"] for transfer in fill["dealer_delivery"]["transfers"])
        for fill in fills
    ]
    peer_bytes = sum(cycle["execution"]["peer_tcp_bytes"] for cycle in cycles)
    metrics = dict(
        algorithm=plan.vocabulary.algorithm, precompute_embeddings=plan.precompute_embeddings,
        public_precompute_seconds=compile_seconds, public_schedule_seconds=schedule_seconds,
        initial=initial, cycles=cycles, retired_replacement_session_id=current["session_id"],
        committed_tokens=committed, full_wall_seconds=full, cold_wall_seconds=cold,
        pre_stocked_wall_seconds=stocked, peer_step_seconds=online,
        full_tokens_per_second=committed / full, cold_tokens_per_second=committed / cold,
        pre_stocked_tokens_per_second=committed / stocked, peer_step_tokens_per_second=committed / online,
        full_dealer_tcp_bytes=sum(dealer_bytes[1:]), cold_dealer_tcp_bytes=sum(dealer_bytes),
        peer_tcp_bytes=peer_bytes, full_dealer_and_peer_tcp_bytes=sum(dealer_bytes[1:]) + peer_bytes,
        cold_dealer_and_peer_tcp_bytes=sum(dealer_bytes) + peer_bytes,
        dependent_duplex_rounds_per_response=sum(rounds), rounds_by_decision=rounds,
        prompt_share_value_bytes_per_response=2 * prompt.nbytes,
        token_share_payload_bytes=sum(
            step["token_share_payload_bytes"] for cycle in cycles for step in cycle["execution"]["steps"]
        ),
    )
    if wide:
        steps = cycles[0]["execution"]["steps"]
        metrics.update(
            single_opening=True, fused_decoder=fused_decoder, split_selector_levels=plan.vocabulary.split_selector_levels,
            selector_exchanges_by_decision=[step["selector_exchanges"] for step in steps],
            decoder_exchanges_by_decision=[step["decoder_exchanges"] for step in steps],
            selector_key_bytes_per_party=initial["selector_key_bytes_per_party"],
            decoder_key_bytes_per_party=initial["decoder_key_bytes_per_party"],
            peak_key_bytes_per_party=max(fill["key_bytes_per_party"] for fill in fills),
            peak_continuation_exchanges=max(rounds[1:]),
        )
    return metrics


def _validate_full_head_transform(baseline, plan):
    if not isinstance(plan, VocabularyFeedbackPlan):
        raise TypeError("vocabulary cycle transform must return a VocabularyFeedbackPlan")
    vocabulary = plan.vocabulary
    if (plan.decisions != baseline.decisions or len(plan.layers) != len(baseline.layers)
            or vocabulary.single_opening != baseline.vocabulary.single_opening
            or vocabulary.original_ids is not None or vocabulary.original_count is not None
            or vocabulary.embedding_scale != baseline.vocabulary.embedding_scale
            or not np.array_equal(vocabulary.embeddings, baseline.vocabulary.embeddings)
            or not np.array_equal(plan.head_weight, baseline.head_weight)):
        raise ValueError("vocabulary cycle transform must preserve the full head, embeddings, and response shape")


def _check_cycle_parity(arms):
    sessions = set()
    parity = None
    for arm in arms:
        fills = [arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"])]
        for fill in fills:
            if fill["session_id"] in sessions:
                raise SharedMPCError("vocabulary cycle reused preprocessing")
            sessions.add(fill["session_id"])
        for cycle in arm["cycles"]:
            values = [
                (step["token"], step["embedding_sha256"], step["kv_sha256"], step["kv_words"])
                for step in cycle["execution"]["steps"]
            ]
            if parity is None:
                parity = values
            elif parity != values:
                raise SharedMPCError("vocabulary cycles disagree on exact token, embedding or resident KV")


async def run_shared_vocabulary_cycle_probe(
    *, cycles=2, decisions=3, rtt_ms=30, native_threads=0, candidates=256, width=4,
    single_opening=False, fused_decoder=False, compact_head=False, compressed_moves=False,
    split_selector_levels=0, fold_gates=False, batch_folded_gates=False, transformed_only=False,
    transform: VocabularyPlanTransform | None = None,
) -> dict:
    """Measure exact replenished feedback.

    Width 16 and custom transforms compare against the original fixture.
    The transform receives the comparison arm after the built-in options.
    With transformed_only, skip the original arm's WAN execution. Every arm
    still verifies all tokens, embeddings, and resident KV against the original
    integer oracle.
    """
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(decisions, "decisions", minimum=3, maximum=64)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(width) is not int or width not in (4, 16):
        raise ValueError("vocabulary cycle width must be 4 or 16")
    if any(type(mode) is not bool
           for mode in (single_opening, fused_decoder, compact_head, compressed_moves, fold_gates,
                        batch_folded_gates, transformed_only)):
        raise ValueError("vocabulary cycle modes must be boolean")
    if batch_folded_gates and not fold_gates:
        raise ValueError("batching folded gates requires gate folding")
    if fold_gates and not fused_decoder:
        raise ValueError("gate folding requires a fused decoder")
    if width == 16 and not single_opening:
        raise ValueError("width 16 requires single opening")
    if compact_head and (width == 16 or transform is not None):
        raise ValueError("width 16 and custom transforms require a full head")
    if (fused_decoder or compact_head or compressed_moves) and not single_opening:
        raise ValueError("fused decoder, compact head, and compressed moves require single opening")
    integer(candidates, "candidates", minimum=4, maximum=1024 if single_opening else 256)
    if candidates & (candidates - 1):
        raise ValueError("candidates must be a power of two")
    integer(split_selector_levels, "split_selector_levels", minimum=0, maximum=candidates.bit_length() - 1)
    if split_selector_levels and not single_opening:
        raise ValueError("split selector levels require single opening")
    if width == 16:
        baseline, prompt = vocabulary_graph_scale_fixture(
            width=16, decisions=decisions, candidates=candidates, single_opening=True,
        )
    else:
        baseline, prompt = vocabulary_fixture(candidates, decisions=decisions, single_opening=single_opening)
        if not single_opening:
            baseline = replace(baseline, vocabulary=replace(baseline.vocabulary, algorithm="radix_fss"))
    _validate_feedback_prompt(baseline, prompt)
    expected = tuple(_feedback_oracle(baseline, prompt))
    began = perf_counter()
    plan = baseline
    certificate = None
    if compact_head:
        from pllm.runtime.shared_vocabulary_transform import compact_vocabulary_plan

        plan, certificate = compact_vocabulary_plan(plan)
    if fused_decoder:
        from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan

        plan = fused_vocabulary_plan(plan)
    if compressed_moves or split_selector_levels:
        plan = replace(plan, vocabulary=replace(
            plan.vocabulary, compressed_moves=compressed_moves, split_selector_levels=split_selector_levels,
        ))
    plan = replace(plan, precompute_embeddings=True)
    if fold_gates:
        from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

        plan = width_vocabulary_plan(plan, batch_folded_gates=batch_folded_gates)
    if transform is not None:
        plan = transform(plan)
        _validate_full_head_transform(baseline, plan)
    compile_seconds = perf_counter() - began
    link = LinkConditions(latency_ms=rtt_ms / 2)
    variants = [("transformed", plan, compile_seconds, fused_decoder)]
    compare_original = not single_opening or width == 16 or transform is not None or compressed_moves
    if compare_original and not transformed_only:
        variants.insert(0, ("baseline", baseline, 0.0, False))
    arithmetic = NativeArithmeticExecutor(threads=native_threads) if native_threads and single_opening else None
    arms = []
    with arithmetic.activate() if arithmetic else nullcontext():
        for name, variant, elapsed, fused in variants:
            arm = await _measure_cycles(link, variant, prompt, expected, cycles, native_threads, elapsed,
                                        fused_decoder=fused)
            arm.update(arm=name, compressed_moves=variant.vocabulary.compressed_moves)
            arm["folded_gate_layers"] = [
                i for i, layer in enumerate(variant.layers) if layer.gate_fusion == "linearized_projection"
            ]
            arm["batched_folded_gate_layers"] = [
                i for i in arm["folded_gate_layers"] if variant.layers[i].batch_gate_up
            ]
            arms.append(arm)
    _check_cycle_parity(arms)
    metrics = dict(
        schema="pllm.shared_vocabulary_cycle_probe.v1", candidates=candidates, decisions_per_response=decisions,
        width=width, cycles_per_arm=cycles, native_threads=native_threads, conditions=BENCHMARK_WAN.to_spec(),
        rtt_ms=rtt_ms, parity_verified=True,
        scope=(f"generated two-layer width-{'four' if width == 4 else '16'} decoder; "
               "trusted local dealer; role-bound records and authenticated "
               "peer sessions over paced TCP; client shares in process; integer oracle outside peer timers"),
        refusals=vocabulary_radix_admission_refusals(), arms=arms,
    )
    if certificate is not None:
        metrics.update(retained_candidates=len(certificate.retained_ids), padded_candidates=len(certificate.padded_ids))
    return metrics
