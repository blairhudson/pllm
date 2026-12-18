"""Matched WAN feedback with radix selection and public embedding projection."""

import hashlib
from dataclasses import replace
from math import prod
from time import perf_counter
from uuid import uuid4

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_vocabulary_compare import _admit_fast_vocabulary_steps

from .shared_vocabulary_probe import measure_vocabulary_feedback, vocabulary_fixture


def vocabulary_radix_admission_refusals() -> list[dict]:
    """Exercise larger schedules against the same caps before creating any keys."""
    refusals = []
    for decisions in (16, 24):
        tree, _ = vocabulary_fixture(256, decisions=decisions)
        fast = replace(tree, vocabulary=replace(tree.vocabulary, algorithm="radix_fss"))
        plans = (fast, replace(fast, precompute_embeddings=True))
        if decisions == 24:
            plans = (tree, *plans)
        for plan in plans:
            dealer = ReferenceDealer(uuid4().hex, opened_element_budget=16_384)
            graph_digest = hashlib.sha256(plan.graph().encode()).hexdigest()
            schedules, comparisons = plan.schedule(), plan.comparison_schedule()
            try:
                if plan.vocabulary.algorithm == "tree":
                    slots = tuple(slot for floors, _ in schedules
                                  for slot in exact_probe_schedule(floors, "hybrid_tree")[0])
                    core_bytes = 24 * sum(prod(shape) for _, core in schedules for shape in core.values())
                    dealer.admit_exact_session(
                        graph_digest, slots, max_key_bytes_per_party=2 << 20,
                        max_material_body_bytes_per_party=(8 << 20) - core_bytes,
                    )
                else:
                    _admit_fast_vocabulary_steps(dealer, graph_digest, schedules, comparisons)
            except SharedMPCError as exc:
                refusals.append(dict(
                    algorithm=plan.vocabulary.algorithm, precompute_embeddings=plan.precompute_embeddings,
                    candidates=plan.vocabulary.candidates, decisions=decisions,
                    required_masks_per_party=(sum(prod(shape) for floors, _ in schedules for _, shape, _ in floors)
                                              + sum(prod(s.shape) for stage in comparisons for s in stage)),
                    error=str(exc),
                ))
            else:
                raise SharedMPCError("larger vocabulary refusal probe unexpectedly admitted")
    return refusals


async def run_shared_vocabulary_radix_probe(*, native_threads: int = 0) -> dict:
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    link = LinkConditions(latency_ms=15)
    cases = []
    for count in (8, 32, 256):
        tree, prompt = vocabulary_fixture(count)
        fast = replace(tree, vocabulary=replace(tree.vocabulary, algorithm="radix_fss"))
        began = perf_counter()
        precomputed = replace(fast, precompute_embeddings=True)
        compile_seconds = perf_counter() - began
        arms = []
        for plan in (tree, fast, precomputed):
            arm = await measure_vocabulary_feedback(link, plan, prompt, native_threads=native_threads)
            steps = arm["steps"]
            online = arm["handshake_seconds"] + sum(s["online_seconds"] for s in steps)
            compile_time = compile_seconds if plan.precompute_embeddings else 0.0
            arm.update(
                public_precompute_seconds=compile_time,
                public_projected_table_bytes=(count * 8 * plan.layers[0].attention.projection.coefficients.shape[0]
                                              if plan.precompute_embeddings else 0),
                stocked_online_seconds=online,
                online_plus_local_setup_seconds=(
                    online + compile_time + arm["local_preparation_seconds"] + arm["local_schedule_seconds"]
                ),
                dependent_duplex_rounds=sum(s["dependent_duplex_rounds"] for s in steps),
                measured_peer_tcp_bytes=arm["handshake_bytes"] + sum(sum(s["directed_tcp_bytes"]) for s in steps),
                material_body_bytes_per_party=sum(s["material_per_party"]["body_bytes"] for s in steps),
                material_key_bytes_per_party=sum(s["material_per_party"]["key_bytes"] for s in steps),
                token_share_payload_bytes=sum(s["token_share_payload_bytes"] for s in steps),
            )
            arms.append(arm)
        for steps in zip(*(a["steps"] for a in arms), strict=True):
            for key in ("token", "embedding_sha256", "kv_sha256", "kv_words"):
                if len({s[key] for s in steps}) != 1:
                    raise SharedMPCError("vocabulary radix arms disagree on exact token, embedding or resident KV")
        cases.append(dict(candidates=count, decisions=tree.decisions, arms=arms))
    return dict(
        schema="pllm.shared_vocabulary_radix_probe.v1",
        scope=("prompt through last decision; generated two-layer width-four decoder; "
               "stocked online peer WAN, separately charged local test-dealer issue and public table build; "
               "client shares injected and collected in process; no dealer delivery or refill transport"),
        conditions=BENCHMARK_WAN.to_spec(), rtt_ms=30, cases=cases,
    )
