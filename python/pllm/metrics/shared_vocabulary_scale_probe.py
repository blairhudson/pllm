"""Measure isolated large-vocabulary selection at the admitted session boundary."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from math import prod
from time import perf_counter

import numpy as np

from pllm.deployment.network import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import ADAPTIVE_BODY_LIMIT, ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT
from pllm.runtime.shared_compact_fss import arithmetic_body_bytes
from pllm.runtime.shared_floor_pack import WIDE_ARITHMETIC_BITS
from pllm.runtime.shared_mpc import SharedMPCError, ring_opening_payload_bytes
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan

from .shared_layer_probe import execute_shared_steps, prepare_shared_steps
from .shared_vocabulary_probe import _verify_choice, vocabulary_fixture

_COUNTS = (512, 1024)
_BOUND = (1 << (WIDE_ARITHMETIC_BITS - 1)) - 1
_PEER_PAYLOAD_LIMIT = 128 << 10


def _generation(index: int) -> str:
    return f"vocabulary.{index + 1}"


def _schedules(plan: PrivateVocabularyPlan, decisions: int):
    schedules = []
    for index in range(decisions):
        generation = _generation(index)
        floors, moves = plan.schedule(generation)
        if plan.comparison_slots(generation) or any(bits != WIDE_ARITHMETIC_BITS for _, _, bits in floors):
            raise SharedMPCError("vocabulary scale probe requires stock 16-bit comparison slots")
        schedules.append((floors, moves))
    return schedules


def _aggregate_refusal(plan, graph, decisions, key_bytes_per_selection):
    def unexpected_input(*_):
        raise AssertionError("refused vocabulary session reached input sharing")

    try:
        prepared = prepare_shared_steps(graph, _schedules(plan, decisions), "packed_wide", unexpected_input)
    except SharedMPCError as exc:
        required_keys = decisions * key_bytes_per_selection
        if "exceeds aggregate or stage material budget" not in str(exc) or required_keys <= ADAPTIVE_KEY_LIMIT:
            raise
        return dict(decisions=decisions, required_key_bytes_per_party=required_keys, error=str(exc))
    prepared.cancel()
    raise SharedMPCError("vocabulary selector unexpectedly admitted the next decision")


def vocabulary_scale_plan_refusals() -> list[dict]:
    """Check the candidate and signed input boundaries at plan construction."""
    fixture, _ = vocabulary_fixture(2048, decisions=1, single_opening=True)
    plan = replace(fixture.vocabulary, logit_bound=_BOUND)
    cases = (
        ("candidate_upper_limit", dict(embeddings=np.concatenate((plan.embeddings,) * 2)), "power-of-two"),
        ("non_power_of_two", dict(embeddings=plan.embeddings[:-1]), "power-of-two"),
        ("legacy_candidate_limit", dict(embeddings=plan.embeddings[:512], single_opening=False), "power-of-two"),
        ("signed_difference_limit", dict(logit_bound=_BOUND + 1), "logit differences below"),
    )
    refusals = []
    for case, fields, expected in cases:
        try:
            replace(plan, **fields)
        except SharedMPCError as exc:
            if expected not in str(exc):
                raise
            refusals.append(dict(case=case, error=str(exc)))
        else:
            raise SharedMPCError(f"vocabulary selector unexpectedly accepted {case}")
    return refusals


def _selection_cases(count: int) -> tuple[tuple[str, np.ndarray], ...]:
    all_minimum = np.full((1, count), -_BOUND, dtype=np.int64)
    last = all_minimum.copy()
    last[0, -1] = _BOUND
    cross_tree = all_minimum.copy()
    cross_tree[0, [count // 4 + 1, count - 1]] = _BOUND
    right_subtree = all_minimum.copy()
    right_subtree[0, -2:] = _BOUND
    return (
        ("all_minimum_tie", all_minimum),
        ("unique_last_at_signed_extreme", last),
        ("cross_tree_maximum_tie", cross_tree),
        ("right_subtree_maximum_tie", right_subtree),
    )


async def measure_vocabulary_scale(link: LinkConditions, candidates: int) -> dict:
    """Run every admitted slot using real peer selection and fresh dealer material."""
    if candidates not in _COUNTS:
        raise ValueError("vocabulary scale probe supports 512 or 1024 candidates")
    fixture, _ = vocabulary_fixture(candidates, decisions=1, single_opening=True)
    plan = replace(fixture.vocabulary, logit_bound=_BOUND)
    graph = json.dumps(
        ["pllm.private_vocabulary_selection.v1", plan.graph_fields()],
        sort_keys=True, separators=(",", ":"), default=np.ndarray.tolist,
    )
    (floors, _), = _schedules(plan, 1)
    keys_per_selection = sum(arithmetic_body_bytes(bits, prod(shape), packed_controls=True)
                             for _, shape, bits in floors)
    decisions = ADAPTIVE_KEY_LIMIT // keys_per_selection
    refusal = _aggregate_refusal(plan, graph, decisions + 1, keys_per_selection)
    schedules = _schedules(plan, decisions)
    cases = _selection_cases(candidates)
    if decisions < len(cases):
        raise SharedMPCError("vocabulary admission did not fit the full oracle suite")
    cases = tuple(cases[index % len(cases)] for index in range(decisions))
    peers = []
    consumed = set()

    def prepare(dealer, index):
        return dealer.split(cases[index][1], f"{_generation(index)}.logits")

    async def execute(parties, index, shares):
        peers[:] = [party.peer for party in parties]
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(plan.select(party, share, _generation(index)))
                     for party, share in zip(parties, shares, strict=True)]
        return tuple(task.result() for task in tasks)

    def verify(index, results):
        name, logits = cases[index]
        expected = int(np.argmax(logits[0]))
        return dict(
            case=name, expected_token=expected,
            **_verify_choice(
                tuple(result.token for result in results), tuple(result.embedding for result in results),
                peers, _generation(index), plan, expected, plan.embeddings[None, expected:expected + 1], consumed,
            ),
        )

    started = perf_counter()
    prepared = prepare_shared_steps(graph, schedules, "packed_wide", prepare)
    prep_seconds = perf_counter() - started
    try:
        session_id = prepared.commitment.session_id
        for index in range(decisions):
            plan.check_move_budget(
                _generation(index), session_id=session_id, max_opening_elements=ADAPTIVE_FLOOR_LIMIT,
                max_payload_bytes=_PEER_PAYLOAD_LIMIT,
            )
        max_move_payload = max(
            ring_opening_payload_bytes(session_id, name, 0, shape, multiply=True)
            for _, moves in schedules for name, shape in moves.items()
        )
        material = [step["material_per_party"] for step in prepared.steps]
        key_bytes = sum(step["key_bytes"] for step in material)
        if key_bytes != decisions * keys_per_selection:
            raise SharedMPCError("vocabulary scale key accounting differs from wide admission")
        execution = await execute_shared_steps(link, prepared, execute, verify)
    finally:
        prepared.cancel()
    return dict(
        candidates=candidates, embedding_width=plan.embeddings.shape[1], logit_bound=plan.logit_bound,
        algorithm=plan.algorithm, single_opening=plan.single_opening,
        local_preparation_seconds=prep_seconds, maximum_move_payload_bytes=max_move_payload,
        admitted=dict(
            decisions=decisions, floor_elements=sum(step["masks"] for step in material),
            key_bytes_per_party=key_bytes,
            material_body_bytes_per_party=sum(step["body_bytes"] for step in material),
            record_move_products=sum(step["core_triples"] for step in material),
            dependent_duplex_rounds=prepared.commitment.maximum_operations,
        ),
        next_decision_refusal=refusal, **execution,
    )


async def run_shared_vocabulary_scale_probe() -> dict:
    """Use the standard party WAN shaper at 30 ms RTT for both endpoints."""
    link = LinkConditions(latency_ms=15)
    return dict(
        schema="pllm.shared_vocabulary_scale_probe.v1", rtt_ms=30, conditions=BENCHMARK_WAN.to_spec(),
        scope=("isolated exact selection with a generated width-four embedding table; local dealer and client; "
               "peer TCP shaped; no decoder, dealer delivery or refill"),
        encoding="wide arithmetic with packed controls",
        limits=dict(floor_elements=ADAPTIVE_FLOOR_LIMIT, key_bytes_per_party=ADAPTIVE_KEY_LIMIT,
                    material_body_bytes_per_party=ADAPTIVE_BODY_LIMIT, peer_payload_bytes=_PEER_PAYLOAD_LIMIT),
        plan_refusals=vocabulary_scale_plan_refusals(),
        arms=[await measure_vocabulary_scale(link, candidates) for candidates in _COUNTS],
    )
