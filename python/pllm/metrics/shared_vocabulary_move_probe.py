"""Matched isolated-selector benchmark for affine-compressed vocabulary moves."""

from dataclasses import replace
from statistics import median

import numpy as np

from pllm.deployment.network import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError

from .shared_graph_scale_probe import vocabulary_graph_scale_fixture
from .shared_vocabulary_probe import measure_vocabulary_selection


async def run_shared_vocabulary_move_probe() -> dict:
    """Measure fresh admitted selections with the same shaped peer link in each arm."""
    link = LinkConditions(latency_ms=15)
    cases = []
    for candidates, width, projected in ((256, 16, False), (256, 16, True), (512, 8, False)):
        feedback, _ = vocabulary_graph_scale_fixture(
            candidates=candidates, width=width, decisions=2, single_opening=True,
        )
        selector = replace(feedback, precompute_embeddings=projected)._selector(1)
        logits = np.full((1, candidates), -selector.logit_bound, dtype=np.int64)
        logits[0, [candidates // 2 + 3, candidates - 1]] = selector.logit_bound
        arms = []
        for compressed in (False, True):
            plan = replace(selector, compressed_moves=compressed)
            samples = [await measure_vocabulary_selection(link, plan, logits) for _ in range(3)]
            steps = [sample["steps"][0] for sample in samples]
            material = steps[0]["material_per_party"]
            oracle = {field: steps[0][field] for field in (
                "token", "embedding_sha256", "projected_embedding_sha256",
            ) if field in steps[0]}
            if any(step["material_per_party"] != material
                   or any(step[field] != value for field, value in oracle.items()) for step in steps):
                raise SharedMPCError("vocabulary move probe samples differ in exact result or material")
            arms.append(dict(
                compressed_moves=compressed, comparison_elements=material["masks"],
                comparison_key_bytes_per_party=material["key_bytes"],
                move_triples_per_party=material["core_triples"],
                move_material_bytes_per_party=24 * material["core_triples"],
                total_material_bytes_per_party=material["body_bytes"],
                dependent_duplex_rounds=steps[0]["dependent_duplex_rounds"],
                directed_peer_tcp_bytes=steps[0]["directed_tcp_bytes"],
                median_online_seconds=median(step["online_seconds"] for step in steps),
                median_local_preparation_seconds=median(s["local_preparation_seconds"] for s in samples),
                **oracle,
            ))
        if any(arms[0][field] != arms[1][field] for field in (
            *oracle, "comparison_elements", "comparison_key_bytes_per_party",
        )):
            raise SharedMPCError("vocabulary move arms differ in exact result or comparison material")
        cases.append(dict(candidates=candidates, width=width, precomputed_projections=projected, arms=arms))
    return dict(
        schema="pllm.shared_vocabulary_move_probe.v1",
        scope="isolated selector; local dealer and client; peer TCP shaped; excludes handshake and dealer delivery",
        rtt_ms=30, conditions=BENCHMARK_WAN.to_spec(), repetitions=3, cases=cases,
    )
