"""Quote matched width-32 schedules and measure admitted exact party cycles."""

from contextlib import ExitStack
from dataclasses import replace

from pllm.deployment.network import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_graph_scale import quote_binary_graph_scale
from pllm.runtime.shared_indexed import IntervalIndexedLookup
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_score_fusion import _MAX_HMAC_PER_ROLE

from .shared_cycle_probe import _measure_cycles
from .shared_graph_scale_probe import (
    _verify_binary_quote,
    combined_graph_scale_plan,
    graph_scale_fixture,
    integrated_graph_scale_plan,
)
from .shared_sustained_probe import sustained_oracle


WIDTH_ADMISSION_HORIZONS = (2, 8, 16)
_GATE_METHODS = ("interval", "projection_interval", "projection_vector")
WIDTH_ADMISSION_ARMS = (*_GATE_METHODS, *(f"periodic_{method}" for method in _GATE_METHODS))


def _width_arm(base, name):
    gate = name.removeprefix("periodic_")
    periodic = gate != name
    layers = tuple(replace(
        layer, norm_lookup="inverse_auto_interval" if periodic else "inverse_mean_interval", gate_fusion=gate,
    ) for layer in base.feedback.layers)
    return replace(base, feedback=replace(base.feedback, layers=layers), lane_repeats=2 if periodic else 1)


async def run_shared_width_admission(
    *, measure: bool = False, native_threads: int = 4, horizons: tuple[int, ...] = WIDTH_ADMISSION_HORIZONS,
    arms: tuple[str, ...] = WIDTH_ADMISSION_ARMS,
) -> dict:
    if (not horizons or any(h not in WIDTH_ADMISSION_HORIZONS for h in horizons)
            or not arms or any(name not in WIDTH_ADMISSION_ARMS for name in arms)):
        raise ValueError("unsupported width admission horizon or arm")
    link = LinkConditions(latency_ms=15)
    cases, issued = [], set()
    with ExitStack() as scope:
        if measure:
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())

        for decisions in dict.fromkeys(horizons):
            fixture, prompt = graph_scale_fixture(width=32, decisions=decisions)
            expected = sustained_oracle(fixture, prompt) if measure else None
            base = integrated_graph_scale_plan(combined_graph_scale_plan(fixture))
            results = {}
            for name in dict.fromkeys(arms):
                plan = _width_arm(base, name)
                quote = quote_binary_graph_scale(plan, wide_arithmetic=True, global_allocation=True)
                slots = []
                plan.schedule(lookup_stages=slots)
                arm = dict(
                    quote=quote, prompt_share_width=plan.prompt_width,
                    interval_lookup_hmac_bound=sum(
                        slot.evaluate_hmacs for step in slots for slot in step if isinstance(slot, IntervalIndexedLookup)
                    ),
                    aggregate_lookup_hmac_bound=sum(slot.evaluate_hmacs for step in slots for slot in step),
                    aggregate_lookup_hmac_limit=_MAX_HMAC_PER_ROLE,
                )
                if measure and quote["status"] == "quoted":
                    report = await _measure_cycles(link, plan, prompt, expected, "global_full_wide_fused",
                                                   native_threads, 2)
                    _verify_binary_quote(report, quote, issued)
                    arm["measurement"] = report
                results[name] = arm
            cases.append(dict(width=32, decisions=decisions, arms=results))

    return dict(schema="pllm.shared_width_admission.v2", conditions=BENCHMARK_WAN.to_spec(), rtt_ms=30,
                scope="quotes are admission estimates; measured arms use shaped dealer and peer TCP", cases=cases)
