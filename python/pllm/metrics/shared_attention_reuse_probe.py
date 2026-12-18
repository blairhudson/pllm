"""Matched WAN measurement of reusing the common speculative attention row."""

from __future__ import annotations

from dataclasses import replace

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError

from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


async def run_shared_attention_reuse_probe(
    *, decisions: int = 16, rtt_ms: int = 30, native_threads: int = 4,
) -> dict:
    """Measure the same two-branch decoder with and without common-row attention reuse."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    control, prompt = sustained_fixture(
        decisions=decisions, lookahead=True, reciprocal_method="lookup", score_method="zero_square",
    )
    layers = tuple(replace(layer, reuse_attention=True) for layer in control.feedback.layers)
    reuse = replace(control, feedback=replace(control.feedback, layers=layers))
    arms = []
    for enabled, plan in ((False, control), (True, reuse)):
        measured = await measure_sustained_arm(
            link, plan, prompt, truncation="budgeted", native_threads=native_threads,
        )
        arms.append(dict(reuse_attention=enabled, **measured))
    if any(arms[0][name] != arms[1][name] for name in ("tokens", "kv_sha256_by_decision")):
        raise SharedMPCError("reused attention differs from control")
    return dict(
        schema="pllm.shared_attention_reuse_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        reciprocal_method="lookup", score_method="zero_square", arms=arms,
    )
