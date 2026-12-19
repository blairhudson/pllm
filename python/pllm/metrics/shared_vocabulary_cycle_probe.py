"""Measure stocked and replenished radix vocabulary feedback over paced TCP."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, replace
from math import prod
from statistics import median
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
from pllm.runtime.shared_dense_floor import dense_boolean_key_bytes
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_compact_fss import packed_point_key_bytes
from pllm.runtime.shared_floor_pack import packed_floor_key_bytes
from pllm.runtime.shared_global import GlobalFloorSchedule
from pllm.runtime.shared_mlp import CARRY_GATE_FUSION, FOLDED_PRODUCT_LOOKUP
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule, party_truncation
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment
from pllm.runtime.shared_vocabulary_arity_schedule import VocabularyArityLayout, scheduled_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_delivery import issue_vocabulary_packets
from pllm.runtime.shared_vocabulary_feedback import VocabularyFeedbackPlan
from pllm.runtime.shared_wide import (
    DENSE_SPLIT_TWO_EXCHANGE_METHOD, PACKED_SPLIT_METHOD, _COMPACT_PACKED_CONTROLS,
    _DENSE_BOOLEAN, _DIRECT, _PACKED, _TWO_EXCHANGE_SPLIT_METHODS,
    packed_split_key_bytes, prepare_wide_steps,
)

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
        raise SharedMPCError("single-opening cycle cannot use separate radix comparison packets")
    return stages, lookups


def _selector_floor_cost(slot):
    """Charge the admitted encoding, including adaptive short rank floors."""
    lanes = prod(slot.shape)
    if slot.method == PACKED_SPLIT_METHOD or slot.method in _TWO_EXCHANGE_SPLIT_METHODS:
        keys = packed_split_key_bytes(
            lanes, bits=slot.bits, dense_tables=slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD,
        )
        return keys, 3 if slot.method == PACKED_SPLIT_METHOD else 2
    if slot.method == _DENSE_BOOLEAN:
        return lanes * dense_boolean_key_bytes(slot.bits), 2
    if slot.method == _COMPACT_PACKED_CONTROLS:
        return packed_floor_key_bytes(slot.bits, lanes), 1
    if slot.method == _DIRECT:
        return lanes * (8 << slot.bits), 1
    if slot.method == _PACKED:
        return lanes * packed_point_key_bytes(slot.bits), 2
    raise SharedMPCError("unrecognized vocabulary floor encoding")


def _issue_wide_steps(
    digest, schedule, *, packed_split_operations=frozenset(), packed_split_two_exchange=False, on_delivery_step=None,
    step_exchange_target=None, dense_split_tables=False, dense_short_tables=False,
):
    stages, lookups = schedule
    limits = lookups.residual if lookups else (ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT, ADAPTIVE_BODY_LIMIT)
    wide_steps = [(slots, core) for slots, core, _ in stages]
    allocation = GlobalFloorSchedule.from_wide_steps(
        wide_steps, lookups=lookups, wide_arithmetic=True, packed_split_operations=packed_split_operations,
        packed_split_two_exchange=packed_split_two_exchange, dense_split_tables=dense_split_tables,
    )
    policy = AdaptiveComparisonPolicy(step_exchange_target=step_exchange_target)
    with adaptive_comparison_policy(policy, global_schedule=allocation):
        issued = prepare_wide_steps(
            uuid4().hex, lookups.graph_digest if lookups else digest, wide_steps,
            opened_element_budget=limits[0], max_key_bytes_per_party=limits[1],
            max_material_body_bytes_per_party=limits[2], wide_arithmetic=True, adaptive_comparisons=True,
            pack_short_controls=True, pack_wide_controls=True, for_delivery=True,
            packed_split_operations=packed_split_operations, packed_split_two_exchange=packed_split_two_exchange,
            dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
            on_delivery_step=on_delivery_step,
        )
    try:
        steps = []
        admitted = {slot.operation_id: slot for slot in issued.admission.slots}
        lookup_stages = lookups.stages if lookups else ((),) * len(stages)
        for index, ((floors, core), step, slots) in enumerate(
            zip(wide_steps, issued.steps, lookup_stages, strict=True), start=1,
        ):
            # Selector slots retain their committed prefix across move implementations.
            selector_prefix = f"vocabulary.{index}."
            costs = [_selector_floor_cost(admitted[slot.operation_id]) for slot in floors
                     if slot.operation_id.startswith(selector_prefix)]
            selector_lookups = [slot for slot in slots if slot.operation_id.startswith(selector_prefix)]
            if not costs and not selector_lookups:
                raise SharedMPCError("missing single-opening selector operations")
            selector_keys = sum(keys for keys, _ in costs)
            selector_rounds = sum(count for _, count in costs) + sum(name.startswith(selector_prefix) for name in core)
            selector_lookup_keys = sum(slot.key_bytes for slot in selector_lookups)
            selector_keys += selector_lookup_keys
            selector_rounds += sum(slot.exchanges for slot in selector_lookups)
            ledger = asdict(step.material)
            ledger["masks"] += sum(slot.opened_elements for slot in slots)
            ledger["key_bytes"] += sum(slot.key_bytes for slot in slots)
            ledger["body_bytes"] += sum(slot.body_bytes for slot in slots)
            rounds = step.rounds + sum(slot.exchanges for slot in slots)
            steps.append(dict(
                local_preparation_seconds=step.seconds, material_per_party=ledger,
                inventory_entries=step.entries + len(slots), dependent_duplex_rounds=rounds,
                selector_key_bytes_per_party=selector_keys,
                decoder_key_bytes_per_party=ledger["key_bytes"] - selector_keys,
                selector_exchanges=selector_rounds, decoder_exchanges=rounds - selector_rounds,
                selector_lookup_key_bytes_per_party=selector_lookup_keys,
                decoder_lookup_key_bytes_per_party=sum(slot.key_bytes for slot in slots) - selector_lookup_keys,
                lookup_boolean_opening_bits=sum(slot.boolean_opening_bits for slot in slots),
                lookup_conversion_bits=sum(slot.conversion_bits for slot in slots),
                direct_table_bytes_per_party=step.direct_table_bytes,
                packed_point_key_bytes_per_party=step.packed_point_key_bytes,
            ))
        return issued, steps
    except BaseException:
        for inventory in issued.inventories:
            inventory.cancel()
        raise


def _issue_wide_packets(digest, schedule, **options):
    issued, steps = _issue_wide_steps(digest, schedule, **options)
    return issued.admission, packetize_wide_preparation(issued, lookups=schedule[1]), steps


async def _prepare_row(
    link, plan, prompt, schedule, native_threads, *, stream_refill=False, seeded_refill=False, step_exchange_target=None,
    dense_split_tables=False, dense_short_tables=False,
):
    began = perf_counter()
    packets = ()
    inventories = []
    digest, *stages = schedule
    wide = plan.vocabulary.single_opening
    try:
        if wide:
            options = dict(
                packed_split_operations=plan.packed_split_operations(),
                packed_split_two_exchange=plan.packed_split_two_exchange,
                dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
                step_exchange_target=step_exchange_target,
            )
            if stream_refill:
                from .shared_wide_refill import stream_wide_refill

                def issue(callback):
                    return _issue_wide_steps(digest, stages, on_delivery_step=callback, **options)

                (admission, inventories, steps, issue_seconds, delivery,
                 footprints, expansion_times) = await stream_wide_refill(
                    link, issue, lookups=stages[1], native_threads=native_threads, seeded=seeded_refill,
                )
            else:
                admission, packets, steps = _issue_wide_packets(digest, stages, **options)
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
        if not stream_refill:
            issue_seconds = perf_counter() - began
            delivery = await _deliver_packets(link, admission.session_id, packets)
            footprints, expansion_times = [], []
            with native_point_preparation(threads=native_threads) if native_threads else nullcontext():
                for packet in packets:
                    started = perf_counter()
                    footprints.append(packet.prepare_offline())
                    inventories.append(packet.take_inventory())
                    expansion_times.append(perf_counter() - started)
        holders = []
        entries = sum(step["inventory_entries"] for step in steps)
        material = sum(step["material_per_party"]["body_bytes"] for step in steps)
        keys = sum(step["material_per_party"]["key_bytes"] for step in steps)
        discarded = sum(step.get("packed_point_key_bytes_per_party", 0) for step in steps)
        # The holder counts retained dense comparison tables as arrays.
        dense_tables = sum(step.get("direct_table_bytes_per_party", 0) for step in steps)
        for party, inventory, footprint, seconds in zip(range(2), inventories, footprints, expansion_times, strict=True):
            if (inventory.party != party or inventory.session_id != admission.session_id
                    or footprint.array_bytes + footprint.point_key_body_bytes + discarded != material
                    or footprint.point_key_body_bytes + dense_tables + discarded != keys
                    or inventory.remaining != entries):
                raise SharedMPCError("vocabulary READY inventory differs from dealer admission")
            holders.append(dict(
                holder_expansion_seconds=seconds,
                ready_bytes=footprint.body_bytes, prepared_point_prefix_bytes=footprint.comparison_table_bytes,
            ))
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
            dealer_issue_and_encode_seconds=issue_seconds, dealer_delivery=delivery,
            holder_expansion_seconds=sum(expansion_times), holders=holders,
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


async def _measure_cycles(
    link, plan, prompt, expected, count, native_threads, compile_seconds, *, fused_decoder=False, stream_refill=False,
    seeded_refill=False, step_exchange_target=None, dense_split_tables=False, dense_short_tables=False,
):
    started = perf_counter()
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    wide = plan.vocabulary.single_opening
    stages = _wide_schedule(plan, digest) if wide else (plan.schedule(), plan.comparison_schedule())
    schedule = digest, *stages
    schedule_seconds = perf_counter() - started
    stock = SharedCycleStock()
    cycles = []

    async def fill():
        return await stock.refill(lambda: _prepare_row(
            link, plan, prompt, schedule, native_threads, stream_refill=stream_refill,
            seeded_refill=seeded_refill, step_exchange_target=step_exchange_target,
            dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
        ))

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
            boolean_selector_levels=plan.vocabulary.boolean_selector_levels,
            packed_split_two_exchange=plan.packed_split_two_exchange,
            dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
            split_comparison_bound=plan.vocabulary.split_comparison_bound,
            packed_attention_values=plan.packed_attention_values,
            packed_indexed_keys=plan.packed_indexed_keys,
            boolean_short_floor_layers=[i for i, layer in enumerate(plan.layers) if layer.boolean_short_floors],
            boolean_norm_weight_sites=[
                (i, site) for i, layer in enumerate(plan.layers) for site in layer.boolean_norm_weight_floors
            ],
            contracted_product_layers=[i for i, layer in enumerate(plan.layers) if layer.attention.contracted_products],
            probability_methods=[layer.attention.probability_method for layer in plan.layers],
            score_encodings=[layer.attention.score_fusion_encoding for layer in plan.layers],
            norm_lookups=[layer.norm_lookup for layer in plan.layers],
            gate_fusions=[layer.gate_fusion for layer in plan.layers],
            parallel_winner_moves=plan.vocabulary.parallel_winner_moves,
            selector_arities=getattr(plan.vocabulary, "arities", None),
            split_level_indices=getattr(plan.vocabulary, "split_level_indices", None),
            indexed_ranks=getattr(plan.vocabulary, "indexed_ranks", False),
            affine_moves=getattr(plan.vocabulary, "affine_moves", False),
            interval_decoder=all(layer.attention.score_method == "fusion" for layer in plan.layers),
            stream_refill=stream_refill, seeded_refill=seeded_refill,
            step_exchange_target=step_exchange_target,
            selector_exchanges_by_decision=[step["selector_exchanges"] for step in steps],
            decoder_exchanges_by_decision=[step["decoder_exchanges"] for step in steps],
            selector_key_bytes_per_party=initial["selector_key_bytes_per_party"],
            decoder_key_bytes_per_party=initial["decoder_key_bytes_per_party"],
            peak_key_bytes_per_party=max(fill["key_bytes_per_party"] for fill in fills),
            peak_continuation_exchanges=max(rounds[1:]),
        )
        if hasattr(plan, "layouts"):
            metrics["selector_layouts"] = [asdict(layout) if layout else None for layout in plan.layouts]
    return metrics


async def run_shared_vocabulary_refill_probe(
    plan: VocabularyFeedbackPlan, prompt, *, repeats=5, native_threads=4, native_score=False, compare_seeded=False,
) -> dict:
    """Alternate fresh fills on one graph, varying streaming or just its wire encoding."""
    integer(repeats, "repeats", minimum=1, maximum=10)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(native_score) is not bool or (native_score and not native_threads):
        raise ValueError("native score execution requires native threads")
    if not plan.vocabulary.single_opening:
        raise ValueError("streamed refill requires single opening")
    if type(compare_seeded) is not bool:
        raise ValueError("compare_seeded must be boolean")
    _validate_feedback_prompt(plan, prompt)
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = digest, *_wide_schedule(plan, digest)
    link = LinkConditions(latency_ms=15)
    control, candidate = ("streamed", "seeded") if compare_seeded else ("dense", "streamed")
    samples = {control: [], candidate: []}
    sessions = set()
    with (
        NativeArithmeticExecutor(threads=native_threads).activate() if native_threads else nullcontext(),
        NativeScoreExecutor(threads=native_threads).activate() if native_score else nullcontext(),
    ):
        for index in range(repeats):
            for mode in (samples if index % 2 == 0 else reversed(samples)):
                stock = SharedCycleStock()
                try:
                    result = await stock.refill(lambda: _prepare_row(
                        link, plan, prompt, schedule, native_threads,
                        stream_refill=mode != "dense", seeded_refill=mode == "seeded",
                    ))
                    if result["session_id"] in sessions:
                        raise SharedMPCError("vocabulary refill reused preprocessing")
                    sessions.add(result["session_id"])
                    samples[mode].append(result)
                finally:
                    stock.close()
    totals = {mode: median(row["seconds"] for row in rows) for mode, rows in samples.items()}
    wire = {
        mode: median(sum(row["dealer_delivery"]["wan"]["directed_stream_bytes"].values()) for row in rows)
        for mode, rows in samples.items()
    }
    return dict(
        conditions=BENCHMARK_WAN.to_spec(), rtt_ms=30, graph_sha256=digest,
        width=plan.head_weight.shape[1], decisions=plan.decisions, candidates=plan.head_weight.shape[0],
        native_threads=native_threads, native_score=native_score,
        split_selector_levels=plan.vocabulary.split_selector_levels, median_refill_seconds=totals,
        median_dealer_tcp_bytes=wire, dealer_byte_reduction=1 - wire[candidate] / wire[control],
        refill_reduction=1 - totals[candidate] / totals[control], arms=samples,
    )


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
    split_selector_levels=0, packed_split_two_exchange=False, fold_gates=False, batch_folded_gates=False,
    transformed_only=False, stream_refill=False, parallel_winner_moves=False, selector_arities=None,
    split_level_indices=None, indexed_ranks=False, affine_moves=False,
    interval_decoder=False, native_score=False,
    compact_splits=False, packed_values=False, indexed_probability=False, boolean_layers=(), norm_tail_sites=None,
    step_exchange_target=None, carry_mlp=False, boolean_selector_levels=0, paired_scores=False, seeded_refill=False,
    ranked_norm_tails=False, staircase_norm_tails=False, norm_layers=None, carry_scores=False, folded_product=False,
    selector_layouts: tuple[VocabularyArityLayout | None, ...] | None = None,
    dense_split_tables=False, dense_short_tables=False,
    seeded_carry_scores=False, contracted_products=False, packed_indexed_keys=False, boolean_short_floors=False,
    boolean_norm_weight_sites=(),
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
                         batch_folded_gates, packed_split_two_exchange, transformed_only, stream_refill,
                         parallel_winner_moves, interval_decoder, native_score, compact_splits, packed_values,
                         indexed_probability, carry_mlp, paired_scores, seeded_refill, indexed_ranks, affine_moves,
                         ranked_norm_tails, staircase_norm_tails, carry_scores, folded_product,
                         dense_split_tables, dense_short_tables, seeded_carry_scores, contracted_products,
                         packed_indexed_keys, boolean_short_floors)):
        raise ValueError("vocabulary cycle modes must be boolean")
    compose_capacity = seeded_carry_scores or contracted_products or packed_indexed_keys or boolean_short_floors
    if compose_capacity and not single_opening:
        raise ValueError("decoder capacity options require single opening")
    if boolean_norm_weight_sites and not boolean_short_floors:
        raise ValueError("Boolean norm weight sites require Boolean short floors")
    if native_score and not native_threads:
        raise ValueError("native score execution requires native threads")
    if stream_refill and not single_opening:
        raise ValueError("streamed refill requires single opening")
    if seeded_refill and not stream_refill:
        raise ValueError("seeded refill requires streamed refill")
    if dense_short_tables and not single_opening:
        raise ValueError("dense short tables require single opening")
    if dense_split_tables and not packed_split_two_exchange:
        raise ValueError("dense split tables require two-exchange comparisons")
    if step_exchange_target is not None:
        if not single_opening:
            raise ValueError("step exchange target requires single opening")
        integer(step_exchange_target, "step_exchange_target", minimum=1)
    if carry_mlp and not batch_folded_gates:
        raise ValueError("MLP carry floors require batched folded gates")
    if parallel_winner_moves and (not single_opening or compressed_moves):
        raise ValueError("parallel winner moves require single opening and uncompressed moves")
    if selector_arities is not None and (not single_opening or compressed_moves or parallel_winner_moves):
        raise ValueError("selector arities require single opening and ordinary record moves")
    if selector_arities is None and (split_level_indices is not None or indexed_ranks or affine_moves):
        raise ValueError("explicit split levels, indexed ranks and affine moves require selector arities")
    if interval_decoder and not fused_decoder:
        raise ValueError("interval decoder requires a fused decoder")
    if compact_splits and not split_selector_levels:
        raise ValueError("compact splits require split selector levels")
    if (packed_values or indexed_probability) and not interval_decoder:
        raise ValueError("attention capacity options require interval decoding")
    if boolean_layers and not indexed_probability:
        raise ValueError("Boolean score selectors require indexed probability")
    if paired_scores and not boolean_layers:
        raise ValueError("paired scores require Boolean score layers")
    if carry_scores and (not boolean_layers or paired_scores):
        raise ValueError("carry scores require Boolean score layers without paired scores")
    if seeded_carry_scores and (not boolean_layers or paired_scores or carry_scores):
        raise ValueError("seeded carry scores require Boolean score layers without other score encodings")
    if norm_tail_sites is not None and not fused_decoder:
        raise ValueError("joint norm tail requires a fused decoder")
    if ranked_norm_tails and (not fused_decoder or norm_tail_sites is not None):
        raise ValueError("ranked norm tails require a fused decoder without explicit tail sites")
    if staircase_norm_tails and (not fused_decoder or ranked_norm_tails or norm_tail_sites is not None):
        raise ValueError("staircase norm tails require a fused decoder without other tail options")
    if norm_layers is not None and not (ranked_norm_tails or staircase_norm_tails):
        raise ValueError("normalization layers require ranked or staircase tails")
    if folded_product and (not fold_gates or carry_mlp or not (ranked_norm_tails or staircase_norm_tails)):
        raise ValueError("folded product requires folded gates and ranked or staircase tails without carry MLP")
    if selector_layouts is not None and selector_arities is None:
        raise ValueError("scheduled selector layouts require mixed arities")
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
    integer(candidates, "candidates", minimum=4, maximum=2048 if single_opening else 256)
    if candidates & (candidates - 1):
        raise ValueError("candidates must be a power of two")
    integer(split_selector_levels, "split_selector_levels", minimum=0, maximum=candidates.bit_length() - 1)
    integer(boolean_selector_levels, "boolean_selector_levels", minimum=0, maximum=split_selector_levels)
    if split_selector_levels and not single_opening:
        raise ValueError("split selector levels require single opening")
    if packed_split_two_exchange and not split_selector_levels:
        raise ValueError("two-exchange comparisons require split selector levels")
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
    if paired_scores or carry_scores or seeded_carry_scores:
        from pllm.runtime.shared_vocabulary_long import prefix_bound_vocabulary_plan

        plan = prefix_bound_vocabulary_plan(plan)
    if fused_decoder:
        from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan

        plan = fused_vocabulary_plan(plan, validate=not compose_capacity)
    if compressed_moves or split_selector_levels or parallel_winner_moves:
        plan = replace(plan, vocabulary=replace(
            plan.vocabulary, compressed_moves=compressed_moves, split_selector_levels=split_selector_levels,
            packed_split_two_exchange=packed_split_two_exchange, parallel_winner_moves=parallel_winner_moves,
        ))
    plan = replace(plan, precompute_embeddings=True)
    if fold_gates:
        from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

        plan = width_vocabulary_plan(plan, batch_folded_gates=batch_folded_gates, validate=not compose_capacity)
    if interval_decoder:
        from pllm.runtime.shared_vocabulary_decoder import interval_vocabulary_plan

        plan = interval_vocabulary_plan(plan, validate=not compose_capacity)
    if selector_arities is not None:
        from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan

        plan = mixed_arity_vocabulary_plan(
            plan, tuple(selector_arities), split_selector_levels=split_selector_levels,
            packed_split_two_exchange=packed_split_two_exchange,
            split_level_indices=None if split_level_indices is None else tuple(split_level_indices),
            indexed_ranks=indexed_ranks, affine_moves=affine_moves,
        )
    if compact_splits or packed_values or indexed_probability or norm_tail_sites is not None or carry_mlp:
        from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan

        plan = capacity_vocabulary_plan(
            plan, compact_splits=compact_splits, packed_values=packed_values,
            indexed_probability=indexed_probability, boolean_layers=tuple(boolean_layers),
            norm_tail_sites=None if norm_tail_sites is None else tuple(norm_tail_sites),
            carry_mlp=carry_mlp, paired_scores=paired_scores, carry_scores=carry_scores,
            seeded_carry_scores=seeded_carry_scores, validate=not compose_capacity,
        )
    if contracted_products:
        plan = replace(plan, layers=tuple(
            replace(layer, attention=replace(layer.attention, contracted_products=True)) for layer in plan.layers
        ))
    if packed_indexed_keys:
        plan = replace(plan, packed_indexed_keys=True)
    if boolean_short_floors:
        from pllm.runtime.shared_vocabulary_decoder_fusion import boolean_short_floor_vocabulary_plan

        plan = boolean_short_floor_vocabulary_plan(plan, norm_weight_sites=boolean_norm_weight_sites)
    if ranked_norm_tails or staircase_norm_tails:
        from pllm.runtime.shared_vocabulary_decoder_fusion import transform as fuse_norm_tails

        plan = fuse_norm_tails(
            plan, staircase_tail=staircase_norm_tails, folded_product=folded_product,
            norm_layers=None if norm_layers is None else tuple(norm_layers),
        )
        if folded_product and not any(layer.gate_fusion == FOLDED_PRODUCT_LOOKUP for layer in plan.layers):
            raise ValueError("folded product requires an eligible folded gate")
    if selector_layouts is not None:
        plan = scheduled_arity_vocabulary_plan(plan, selector_layouts)
    if boolean_selector_levels:
        from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan

        plan = boolean_vocabulary_plan(plan, levels=boolean_selector_levels)
    if transform is not None:
        plan = transform(plan)
        _validate_full_head_transform(baseline, plan)
    if compose_capacity:
        from pllm.runtime.shared_vocabulary_long import validate_long_vocabulary_plan

        # Intermediate schedules can exceed lookup limits before compression.
        validate_long_vocabulary_plan(
            plan, admit=True, step_exchange_target=step_exchange_target,
            dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
        )
    compile_seconds = perf_counter() - began
    link = LinkConditions(latency_ms=rtt_ms / 2)
    variants = [("transformed", plan, compile_seconds, fused_decoder)]
    compare_original = (
        not single_opening or width == 16 or transform is not None or compressed_moves
        or parallel_winner_moves or selector_arities is not None or interval_decoder
    )
    if compare_original and not transformed_only:
        variants.insert(0, ("baseline", baseline, 0.0, False))
    arithmetic = NativeArithmeticExecutor(threads=native_threads) if native_threads and single_opening else None
    score = NativeScoreExecutor(threads=native_threads) if native_score else None
    arms = []
    with (
        arithmetic.activate() if arithmetic else nullcontext(),
        score.activate() if score else nullcontext(),
    ):
        for name, variant, elapsed, fused in variants:
            arm = await _measure_cycles(
                link, variant, prompt, expected, cycles, native_threads, elapsed,
                fused_decoder=fused, stream_refill=stream_refill and name == "transformed",
                seeded_refill=seeded_refill and name == "transformed",
                dense_split_tables=dense_split_tables and name == "transformed",
                dense_short_tables=dense_short_tables and name == "transformed",
                step_exchange_target=step_exchange_target if name == "transformed" else None,
            )
            arm.update(arm=name, compressed_moves=variant.vocabulary.compressed_moves)
            arm["folded_gate_layers"] = [
                i for i, layer in enumerate(variant.layers)
                if layer.gate_fusion in ("linearized_projection", CARRY_GATE_FUSION, FOLDED_PRODUCT_LOOKUP)
            ]
            arm["batched_folded_gate_layers"] = [
                i for i in arm["folded_gate_layers"] if variant.layers[i].batch_gate_up
            ]
            arms.append(arm)
    _check_cycle_parity(arms)
    metrics = dict(
        schema="pllm.shared_vocabulary_cycle_probe.v1", candidates=candidates, decisions_per_response=decisions,
        width=width, cycles_per_arm=cycles, native_threads=native_threads, conditions=BENCHMARK_WAN.to_spec(),
        rtt_ms=rtt_ms, parity_verified=True, native_score=native_score,
        scope=(f"generated two-layer width-{'four' if width == 4 else '16'} decoder; "
               "trusted local dealer; role-bound records and authenticated "
               "peer sessions over paced TCP; client shares in process; integer oracle outside peer timers"),
        refusals=vocabulary_radix_admission_refusals(), arms=arms,
    )
    if certificate is not None:
        metrics.update(retained_candidates=len(certificate.retained_ids), padded_candidates=len(certificate.padded_ids))
    return metrics
