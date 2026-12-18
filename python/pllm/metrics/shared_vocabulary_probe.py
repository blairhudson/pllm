"""Measure exact private vocabulary selection and resident feedback on paced TCP."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace
from math import prod

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_output import reconstruct_token
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback, VocabularyFeedbackPlan

from .shared_feedback_probe import _feedback_fixture
from .shared_layer_probe import _oracle, measure_shared_steps, prepare_shared_steps


_TRUNCATION = "hybrid_tree"
_COUNTS = (4, 16, 256)


def vocabulary_fixture(count: int) -> tuple[VocabularyFeedbackPlan, np.ndarray]:
    """Reuse active attention and MLP weights; generate an untied public token head."""
    source, prompt = _feedback_fixture(
        reduced_rounds=True, reciprocal_method="lookup", tight_bound=True, cancel_weight_factor=True,
    )
    layers = []
    for layer in source.layers:
        layers.append(replace(
            layer, capacity=3, bounded_probability_mass=True,
            input_bound=layers[-1].output_bound if layers else layer.input_bound,
        ))
    rng = np.random.default_rng(612 + count)
    width = prompt.shape[-1]
    embeddings = rng.integers(-76, 77, size=(count, width), dtype=np.int64)
    weights = rng.integers(-4, 5, size=(count, width), dtype=np.int8)
    bound = int(np.abs(weights.astype(np.int64)).sum(axis=1).max()) * layers[-1].output_bound
    vocabulary = PrivateVocabularyPlan(embeddings, bound, layers[0].attention.scale)
    return VocabularyFeedbackPlan(tuple(layers), vocabulary, weights, decisions=3), prompt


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
        token = int(np.argmax(logits))
        embedding = plan.vocabulary.embeddings[None, token:token + 1]
        yield token, embedding, cache
        rows = np.concatenate((rows, embedding), axis=1)


def _hash_rows(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row.astype("<i8").tobytes())
    return digest.hexdigest()


def _verify_choice(tokens, embeddings, peers, generation, plan, expected, consumed):
    left = peers[0].state
    token = reconstruct_token(
        *tokens, vocabulary_size=plan.candidates, expected_commitment_digest=bytes.fromhex(left.commitment.digest),
        expected_channel_id=left.channel_id, expected_generation_id=generation,
        consumed_generation_ids=consumed,
    )
    if token != expected or any(t.scale != plan.embedding_scale for t in embeddings):
        raise SharedMPCError("vocabulary decision or embedding scale differs from clear oracle")
    actual = reconstruct(*embeddings).view(np.int64)
    np.testing.assert_array_equal(actual, plan.embeddings[None, expected:expected + 1])
    return dict(token=token, embedding_sha256=_hash_rows([actual]))


async def measure_vocabulary_selection(
    link: LinkConditions, plan: PrivateVocabularyPlan, logits: np.ndarray, *, native_threads: int = 0,
) -> dict:
    """Time the tournament alone; only the fixture client holds clear logits."""
    if (logits.dtype != np.int64 or logits.shape != (1, plan.candidates)
            or int(logits.min()) < -plan.logit_bound or int(logits.max()) > plan.logit_bound):
        raise SharedMPCError("generated logits violate private vocabulary input contract")
    generation = "vocabulary.1"
    floors, products = plan.schedule(generation)
    graph = json.dumps(["pllm.private_vocabulary_selection.v1", asdict(plan)], sort_keys=True, default=np.ndarray.tolist)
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
        return _verify_choice(
            tuple(r.token for r in results), tuple(r.embedding for r in results), peers,
            generation, plan, int(np.argmax(logits[0])), set(),
        )

    measured = await measure_shared_steps(
        link, graph, [(floors, products)], _TRUNCATION, prepare, execute, verify, native_threads=native_threads,
    )
    return dict(
        arm="selection_signed_extremes", candidates=plan.candidates, width=plan.embeddings.shape[1],
        logit_bound=plan.logit_bound, comparison_bits=floors[0][2],
        comparison_elements=sum(prod(shape) for _, shape, _ in floors),
        record_move_products=sum(map(prod, products.values())), **measured,
    )


async def measure_vocabulary_feedback(
    link: LinkConditions, plan: VocabularyFeedbackPlan, prompt: np.ndarray, *, native_threads: int = 0,
) -> dict:
    """Time prompt plus consecutive decode with only one client input share row."""
    first = plan.layers[0]
    if (prompt.dtype != np.int64 or prompt.shape != (1, 1, plan.head_weight.shape[1])
            or prompt.min() < -first.input_bound or prompt.max() > first.input_bound):
        raise SharedMPCError("generated vocabulary prompt violates first layer input contract")
    expected = list(_feedback_oracle(plan, prompt))
    runners = []
    consumed = set()

    def prepare(dealer, index):
        return dealer.split(prompt, "prompt", scale=first.attention.scale) if index == 0 else (None, None)

    async def execute(parties, index, inputs):
        if index == 0:
            for party in parties:
                runners.append(NetworkVocabularyFeedback(party, plan))
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(runner.run(prompt_share))
                for runner, prompt_share in zip(runners, inputs, strict=True)
            ]
        return tuple(task.result() for task in tasks)

    def verify(index, tokens):
        reference_token, _, reference_cache = expected[index]
        stop = index + 1
        if any(runner.position != stop for runner in runners):
            raise SharedMPCError("vocabulary feedback lost its resident decode position")
        metrics = _verify_choice(
            tokens, tuple(r.feedback_tensor() for r in runners), tuple(r.party.peer for r in runners),
            f"vocabulary.{stop}", plan.vocabulary, reference_token, consumed,
        )
        cache = []
        for (left, right), reference in zip(zip(*(r.cache_tensors() for r in runners), strict=True),
                                             reference_cache, strict=True):
            actual = reconstruct(left, right).view(np.int64)
            np.testing.assert_array_equal(actual, reference)
            cache.append(actual)
        return dict(position=index, context=stop, kv_words=sum(row.size for row in cache),
                    kv_sha256=_hash_rows(cache), **metrics)

    try:
        measured = await measure_shared_steps(
            link, plan.graph(), plan.schedule(), _TRUNCATION, prepare, execute, verify, native_threads=native_threads,
        )
    finally:
        for runner in runners:
            runner.cancel()
    return dict(arm="resident_feedback", candidates=plan.vocabulary.candidates, width=plan.head_weight.shape[1],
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


async def run_shared_vocabulary_probe(*, rtt_ms: int = 30, native_threads: int = 0) -> dict:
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
        arms.append(await measure_vocabulary_selection(link, selection, logits, native_threads=native_threads))
        arms.append(await measure_vocabulary_feedback(link, feedback, prompt, native_threads=native_threads))
    return dict(
        schema="pllm.private_vocabulary_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        scope="generated width-four vocabulary and two-layer decoder, local dealer, paced peer TCP only",
        truncation=_TRUNCATION, refusals=refusals, arms=arms,
    )
