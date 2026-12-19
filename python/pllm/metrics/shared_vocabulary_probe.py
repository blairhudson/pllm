"""Measure exact private vocabulary selection and resident feedback on paced TCP."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import party_truncation
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_session import SharedSessionCommitment
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_compare import prepare_fast_vocabulary_steps
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback, VocabularyFeedbackPlan

from .shared_feedback_probe import _feedback_fixture
from .shared_layer_probe import (
    _PreparedSharedSteps, _oracle, execute_shared_steps, prepare_shared_steps,
)


_TRUNCATION = "hybrid_tree"
_COUNTS = (4, 16, 256)


def vocabulary_fixture(
    count: int, *, decisions: int = 3, single_opening: bool = False,
) -> tuple[VocabularyFeedbackPlan, np.ndarray]:
    """Reuse active attention and MLP weights; generate an untied public token head."""
    source, prompt = _feedback_fixture(
        reduced_rounds=True, reciprocal_method="lookup", tight_bound=True, cancel_weight_factor=True,
    )
    layers = []
    for layer in source.layers:
        layers.append(replace(
            layer, capacity=decisions, bounded_probability_mass=True,
            input_bound=layers[-1].output_bound if layers else layer.input_bound,
        ))
    rng = np.random.default_rng(612 + count)
    width = prompt.shape[-1]
    embeddings = rng.integers(-76, 77, size=(count, width), dtype=np.int64)
    weights = rng.integers(-4, 5, size=(count, width), dtype=np.int8)
    bound = int(np.abs(weights.astype(np.int64)).sum(axis=1).max()) * layers[-1].output_bound
    vocabulary = PrivateVocabularyPlan(
        embeddings, bound, layers[0].attention.scale, algorithm="radix_fss" if single_opening else "tree",
        single_opening=single_opening,
    )
    return VocabularyFeedbackPlan(tuple(layers), vocabulary, weights, decisions=decisions), prompt


def _feedback_oracle(plan, prompt):
    """Compute each full prefix independently, with ordinary integer argmax."""
    rows = prompt
    for _ in range(plan.decisions):
        hidden = rows
        cache = []
        for layer in plan.layers:
            hidden, keys, values = _oracle(layer, hidden, check_decode=False)
            cache.extend((keys, values))
        logits = hidden[0, -1] @ plan.head_weight.astype(np.int64).T
        index = int(np.argmax(logits))
        ids = plan.vocabulary.original_ids
        token = index if ids is None else ids[index]
        embedding = plan.vocabulary.embeddings[None, index:index + 1]
        yield token, embedding, cache
        rows = np.concatenate((rows, embedding), axis=1)


def _hash_rows(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.astype("<i8").tobytes())
    return digest.hexdigest()


def _verify_choice(tokens, embeddings, peers, generation, plan, expected, reference_embedding, consumed):
    left = peers[0].state
    token = reconstruct_token(
        *tokens, vocabulary_size=plan.original_count or plan.candidates,
        expected_commitment_digest=bytes.fromhex(left.commitment.digest),
        expected_channel_id=left.channel_id, expected_generation_id=generation,
        consumed_generation_ids=consumed,
    )
    if token != expected or any(t.scale != plan.embedding_scale for t in embeddings):
        raise SharedMPCError("vocabulary decision or embedding scale differs from clear oracle")
    actual = reconstruct(*embeddings).view(np.int64)
    np.testing.assert_array_equal(actual, reference_embedding)
    return dict(token=token, embedding_sha256=_hash_rows([actual]))


async def _measure_vocabulary_steps(
    link, graph, schedules, comparisons, prepare, execute, verify, *, native_threads, single_opening=False,
):
    began = perf_counter()
    if not any(comparisons):
        prepared = prepare_shared_steps(
            graph, schedules, "packed_wide" if single_opening else _TRUNCATION, prepare, native_threads=native_threads,
        )
        return await _execute_prepared_vocabulary_steps(link, prepared, execute, verify, began)
    digest = hashlib.sha256(graph.encode()).hexdigest()
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384)
    scope = native_point_preparation(threads=native_threads) if native_threads else nullcontext()
    with scope:
        admission, inventories, issued = prepare_fast_vocabulary_steps(dealer, digest, schedules, comparisons)
    try:
        rounds = sum(step.rounds for step in issued)
        entries = sum(step.entries for step in issued)
        fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
        commitment = SharedSessionCommitment(
            dealer.session_id, "shared-layer-probe", digest, digest, digest, fingerprints,
            rounds, admission.schedule_digest,
        )
        steps = [
            dict(local_preparation_seconds=step.seconds, material_per_party=asdict(step.material),
                 inventory_entries=step.entries, dependent_duplex_rounds=step.rounds,
                 vocabulary_comparison_key_bytes=step.comparison_key_bytes,
                 lookup_comparisons=sum(prod(shape) for name, shape, _ in floors if name.endswith(".inverse_lookup")))
            for (floors, _), step in zip(schedules, issued, strict=True)
        ]
        inputs = [prepare(dealer, index) for index in range(len(steps))]
        prepared = _PreparedSharedSteps(
            commitment, entries, party_truncation(_TRUNCATION), native_threads, steps, (inventories, inputs),
        )
        return await _execute_prepared_vocabulary_steps(link, prepared, execute, verify, began)
    finally:
        for inventory in inventories:
            inventory.cancel()


async def _execute_prepared_vocabulary_steps(link, prepared, execute, verify, began):
    preparation = perf_counter() - began
    try:
        result = await execute_shared_steps(link, prepared, execute, verify)
        return dict(local_preparation_seconds=preparation, **result)
    finally:
        prepared.cancel()


async def measure_vocabulary_selection(
    link: LinkConditions, plan: PrivateVocabularyPlan, logits: np.ndarray, *, native_threads: int = 0,
) -> dict:
    """Time the tournament alone; only the fixture client holds clear logits."""
    if (logits.dtype != np.int64 or logits.shape != (1, plan.candidates)
            or int(logits.min()) < -plan.logit_bound or int(logits.max()) > plan.logit_bound):
        raise SharedMPCError("generated logits violate private vocabulary input contract")
    generation = "vocabulary.1"
    floors, products = plan.schedule(generation)
    comparisons = plan.comparison_slots(generation)
    graph = json.dumps(
        ["pllm.private_vocabulary_selection.v1", plan.graph_fields()], sort_keys=True, default=np.ndarray.tolist,
    )
    peers = []

    def prepare(dealer, _):
        return dealer.split(logits, "logits")

    async def execute(parties, _, shares):
        peers[:] = [p.peer for p in parties]
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(plan.select(party, share, generation))
                for party, share in zip(parties, shares, strict=True)
            ]
        return tuple(task.result() for task in tasks)

    def verify(_, results):
        index = int(np.argmax(logits[0]))
        expected = index if plan.original_ids is None else plan.original_ids[index]
        verified = _verify_choice(
            tuple(r.token for r in results), tuple(r.embedding for r in results), peers,
            generation, plan, expected, plan.embeddings[None, index:index + 1], set(),
        )
        if plan.projected_embeddings is not None:
            projected = reconstruct(*(r.projected_embedding for r in results)).view(np.int64)
            np.testing.assert_array_equal(projected, plan.projected_embeddings[None, index:index + 1])
            verified["projected_embedding_sha256"] = _hash_rows([projected])
        return verified

    measured = await _measure_vocabulary_steps(
        link, graph, [(floors, products)], [comparisons], prepare, execute, verify, native_threads=native_threads,
        single_opening=plan.single_opening,
    )
    return dict(
        arm="selection_signed_extremes", algorithm=plan.algorithm, candidates=plan.candidates,
        width=plan.embeddings.shape[1], logit_bound=plan.logit_bound,
        comparison_bits=(2 * plan.logit_bound).bit_length(), comparison_elements=plan.candidates - 1,
        single_opening=plan.single_opening, comparison_floor_bits=floors[0][2] if floors else None,
        record_move_products=sum(map(prod, products.values())), **measured,
    )


def _validate_feedback_prompt(plan, prompt):
    first = plan.layers[0]
    if (prompt.dtype != np.int64 or prompt.shape != (1, 1, plan.head_weight.shape[1])
            or prompt.min() < -first.input_bound or prompt.max() > first.input_bound):
        raise SharedMPCError("generated vocabulary prompt violates first layer input contract")


class _VocabularyFeedbackExecution:
    """Run both holders and check every committed step against the integer oracle."""

    def __init__(self, plan, expected):
        self.plan = plan
        self.expected = expected
        self.runners = []
        self.consumed = set()

    async def execute(self, parties, index, inputs):
        if index == 0:
            for party in parties:
                self.runners.append(NetworkVocabularyFeedback(party, self.plan))
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(runner.run(prompt_share))
                for runner, prompt_share in zip(self.runners, inputs, strict=True)
            ]
        return tuple(task.result() for task in tasks)

    def verify(self, index, tokens):
        reference_token, reference_embedding, reference_cache = self.expected[index]
        stop = index + 1
        runners = self.runners
        if any(runner.position != stop for runner in runners):
            raise SharedMPCError("vocabulary feedback lost its resident decode position")
        metrics = _verify_choice(
            tokens, tuple(r.feedback_tensor() for r in runners), tuple(r.party.peer for r in runners),
            f"vocabulary.{stop}", self.plan.vocabulary, reference_token, reference_embedding, self.consumed,
        )
        cache = []
        for (left, right), reference in zip(zip(*(r.cache_tensors() for r in runners), strict=True),
                                             reference_cache, strict=True):
            actual = reconstruct(left, right).view(np.int64)
            np.testing.assert_array_equal(actual, reference)
            cache.append(actual)
        return dict(position=index, context=stop, kv_words=sum(row.size for row in cache),
                    kv_sha256=_hash_rows(cache), token_share_payload_bytes=sum(len(t.pack()) for t in tokens),
                    projected_rows_by_layer=runners[0].projected_rows, **metrics)

    def cancel(self):
        for runner in self.runners:
            runner.cancel()


async def measure_vocabulary_feedback(
    link: LinkConditions, plan: VocabularyFeedbackPlan, prompt: np.ndarray, *, native_threads: int = 0,
) -> dict:
    """Time prompt plus consecutive decode with only one client input share row."""
    _validate_feedback_prompt(plan, prompt)
    execution = _VocabularyFeedbackExecution(plan, tuple(_feedback_oracle(plan, prompt)))

    def prepare(dealer, index):
        scale = plan.layers[0].attention.scale
        return dealer.split(prompt, "prompt", scale=scale) if index == 0 else (None, None)

    try:
        started = perf_counter()
        graph, schedules, comparisons = plan.graph(), plan.schedule(), plan.comparison_schedule()
        local_schedule_seconds = perf_counter() - started
        measured = await _measure_vocabulary_steps(
            link, graph, schedules, comparisons, prepare, execution.execute, execution.verify,
            native_threads=native_threads, single_opening=plan.vocabulary.single_opening,
        )
    finally:
        execution.cancel()
    return dict(arm="resident_feedback", algorithm=plan.vocabulary.algorithm,
                precompute_embeddings=plan.precompute_embeddings, local_schedule_seconds=local_schedule_seconds,
                prompt_share_value_bytes=2 * prompt.nbytes,
                candidates=plan.vocabulary.candidates, width=plan.head_weight.shape[1],
                logit_bound=plan.vocabulary.logit_bound, decisions=plan.decisions, **measured)


def vocabulary_admission_refusals() -> list[dict]:
    """Exercise real peer frame and whole-session caps, without clearing either."""
    wide = PrivateVocabularyPlan(np.zeros((256, 896), dtype=np.int64), 256, 1)
    refusals = []
    try:
        wide.check_move_budget(
            "vocabulary.1", session_id="0" * 32, max_opening_elements=16_384, max_payload_bytes=128 << 10,
        )
    except SharedMPCError as exc:
        refusals.append(dict(scope="peer_move_preflight", candidates=256, width=896, decisions=1, error=str(exc)))
    else:
        raise SharedMPCError("expected unchanged peer caps to reject the wide move")

    narrow = PrivateVocabularyPlan(np.zeros((256, 4), dtype=np.int64), 256, 1)
    schedules = [narrow.schedule(f"vocabulary.{stop}") for stop in range(1, 65)]

    def unexpected_input(*_):
        raise AssertionError("refused session reached input sharing")

    try:
        prepared = prepare_shared_steps("vocabulary key-cap probe", schedules, _TRUNCATION, unexpected_input)
    except SharedMPCError as exc:
        if str(exc) != "exact session aggregate FSS key budget exceeded":
            raise
        refusals.append(dict(scope="whole_session_preparation", candidates=256, width=4, decisions=64, error=str(exc)))
    else:
        prepared.cancel()
        raise SharedMPCError("expected unchanged preprocessing caps to reject the long session")
    return refusals


async def run_shared_vocabulary_probe(*, rtt_ms: int = 30, native_threads: int = 0, compare_fast: bool = False) -> dict:
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    refusals = vocabulary_admission_refusals()
    arms = []
    for count in _COUNTS:
        feedback, prompt = vocabulary_fixture(count)
        bound = (1 << 61) - 1
        selection = replace(feedback.vocabulary, logit_bound=bound)
        logits = np.full((1, count), -bound, dtype=np.int64)
        logits[0, [1, count - 1]] = bound
        for algorithm in ("tree", "radix_fss") if compare_fast else ("tree",):
            arms.append(await measure_vocabulary_selection(
                link, replace(selection, algorithm=algorithm), logits, native_threads=native_threads,
            ))
            arms.append(await measure_vocabulary_feedback(
                link, replace(feedback, vocabulary=replace(feedback.vocabulary, algorithm=algorithm)), prompt,
                native_threads=native_threads,
            ))
        if compare_fast and count == 256:
            columns = np.arange(896) % selection.embeddings.shape[1]
            wide = replace(selection, embeddings=selection.embeddings[:, columns], algorithm="radix_fss")
            arms.append(await measure_vocabulary_selection(link, wide, logits, native_threads=native_threads))
    return dict(
        schema="pllm.private_vocabulary_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        scope=("generated width-four vocabulary and two-layer decoder, plus a width-896 fast selection arm"
               if compare_fast else "generated width-four vocabulary and two-layer decoder")
        + ", local dealer, paced peer TCP only",
        truncation=_TRUNCATION, refusals=refusals, arms=arms,
    )
