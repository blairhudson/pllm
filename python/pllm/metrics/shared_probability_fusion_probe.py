"""Compare exact probability-floor and indexed-vector attention on paced WAN."""

from contextlib import ExitStack
from dataclasses import replace

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.metrics.shared_cycle_probe import _measure_cycles
from pllm.metrics.shared_graph_scale_probe import (
    _verify_binary_quote,
    combined_graph_scale_plan,
    graph_scale_fixture,
    integrated_graph_scale_plan,
)
from pllm.metrics.shared_sustained_probe import sustained_oracle
from pllm.runtime.shared_graph_scale import quote_binary_graph_scale
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor


async def run_shared_probability_fusion_probe(
    *, cycles: int = 2, quote_only: bool = False, native_threads: int = 4,
) -> dict:
    integer(cycles, "cycles", minimum=1, maximum=16)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    plan, prompt = graph_scale_fixture(width=4, decisions=48)
    control = integrated_graph_scale_plan(combined_graph_scale_plan(plan))
    first, second = control.feedback.layers
    fused = replace(control, feedback=replace(control.feedback, layers=(
        first, replace(second, attention=replace(second.attention, probability_method="indexed_vector")),
    )))
    link = LinkConditions(latency_ms=15)
    results = {}
    issued = set()
    expected = None if quote_only else sustained_oracle(control, prompt)
    with ExitStack() as scope:
        if not quote_only and native_threads:
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())
        for name, arm in (("probability_floor", control), ("indexed_vector", fused)):
            quote = quote_binary_graph_scale(arm)
            result = results[name] = {"admission": quote}
            if not quote_only and quote["status"] == "quoted":
                measured = await _measure_cycles(
                    link, arm, prompt, expected, "global_full_wide_fused", native_threads, cycles,
                )
                _verify_binary_quote(measured, quote, issued)
                result["measurement"] = measured
    return dict(
        schema="pllm.shared_probability_fusion.v1", width=4, decisions=48, rtt_ms=30,
        conditions=BENCHMARK_WAN.to_spec(), arms=results,
        scope="admission estimates" if quote_only else "paced peer and dealer WAN with idle refill",
    )
