"""Measure stocked and replenished radix vocabulary feedback over paced TCP."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import asdict, replace
from time import perf_counter

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_norm_probe import party_truncation
from pllm.runtime.shared_session import SessionStatus, SharedSessionCommitment
from pllm.runtime.shared_vocabulary_delivery import issue_vocabulary_packets

from .shared_cycle_probe import _deliver_packets
from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps
from .shared_vocabulary_probe import (
    _TRUNCATION, _VocabularyFeedbackExecution, _feedback_oracle, _validate_feedback_prompt, vocabulary_fixture,
)
from .shared_vocabulary_radix_probe import vocabulary_radix_admission_refusals

_FINGERPRINTS = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))


async def _prepare_row(link, plan, prompt, schedule, native_threads):
    began = perf_counter()
    inventories = []
    digest, schedules, comparisons = schedule
    admission, packets, issued = issue_vocabulary_packets(digest, schedules, comparisons)
    issued_at = perf_counter()
    try:
        delivery = await _deliver_packets(link, admission.session_id, packets)
        expansion_began = perf_counter()
        holders = []
        entries = sum(step.entries for step in issued)
        with native_point_preparation(threads=native_threads) if native_threads else nullcontext():
            for packet in packets:
                started = perf_counter()
                footprint = packet.prepare_offline()
                inventory = packet.take_inventory()
                inventories.append(inventory)
                if (footprint.array_bytes + footprint.point_key_body_bytes != admission.per_party_material_body_bytes
                        or footprint.point_key_body_bytes != admission.per_party_key_bytes
                        or inventory.remaining != entries):
                    raise SharedMPCError("vocabulary READY inventory differs from dealer admission")
                holders.append(dict(
                    holder_expansion_seconds=perf_counter() - started,
                    ready_bytes=footprint.body_bytes, prepared_point_prefix_bytes=footprint.comparison_table_bytes,
                ))
        expanded_at = perf_counter()
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-vocabulary-cycle", digest, digest, digest, _FINGERPRINTS,
            sum(step.rounds for step in issued), admission.schedule_digest,
        )
        steps = [
            dict(
                local_preparation_seconds=step.seconds, material_per_party=asdict(step.material),
                inventory_entries=step.entries, dependent_duplex_rounds=step.rounds,
                vocabulary_comparison_key_bytes=step.comparison_key_bytes,
            )
            for step in issued
        ]
        prompt_shares = ReferenceDealer(admission.session_id).split(
            prompt, "prompt", scale=plan.vocabulary.embedding_scale,
        )
        prepared = _PreparedSharedSteps(
            commitment, entries, party_truncation(_TRUNCATION), native_threads, steps,
            (tuple(inventories), [prompt_shares, *((None, None) for _ in steps[1:])]),
        )
        return prepared, dict(
            session_id=admission.session_id, schedule_digest=admission.schedule_digest,
            dealer_issue_and_encode_seconds=issued_at - began, dealer_delivery=delivery,
            holder_expansion_seconds=expanded_at - expansion_began, holders=holders,
            material_body_bytes_per_party=admission.per_party_material_body_bytes,
            key_bytes_per_party=admission.per_party_key_bytes, floor_elements=admission.total_opened_elements,
            ready_entries_per_party=entries, seconds=perf_counter() - began,
        )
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


async def _measure_cycles(link, plan, prompt, expected, count, native_threads, compile_seconds):
    started = perf_counter()
    schedule = hashlib.sha256(plan.graph().encode()).hexdigest(), plan.schedule(), plan.comparison_schedule()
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
    return dict(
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


async def run_shared_vocabulary_cycle_probe(*, cycles=2, decisions=3, rtt_ms=30, native_threads=0) -> dict:
    """Run two matched 256-candidate radix arms with fresh material for each response."""
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(decisions, "decisions", minimum=3, maximum=64)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    fixture, prompt = vocabulary_fixture(256, decisions=decisions)
    baseline = replace(fixture, vocabulary=replace(fixture.vocabulary, algorithm="radix_fss"))
    _validate_feedback_prompt(baseline, prompt)
    began = perf_counter()
    precomputed = replace(baseline, precompute_embeddings=True)
    compile_seconds = perf_counter() - began
    expected = tuple(_feedback_oracle(baseline, prompt))
    link = LinkConditions(latency_ms=rtt_ms / 2)
    arms = [
        await _measure_cycles(link, plan, prompt, expected, cycles, native_threads, elapsed)
        for plan, elapsed in ((baseline, 0.0), (precomputed, compile_seconds))
    ]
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
    return dict(
        schema="pllm.shared_vocabulary_cycle_probe.v1", candidates=256, decisions_per_response=decisions,
        cycles_per_arm=cycles, native_threads=native_threads, conditions=BENCHMARK_WAN.to_spec(), rtt_ms=rtt_ms,
        scope=("generated two-layer width-four decoder; trusted local dealer; role-bound records and authenticated "
               "peer sessions over paced TCP; client shares in process; integer oracle outside peer timers"),
        refusals=vocabulary_radix_admission_refusals(), arms=arms,
    )
