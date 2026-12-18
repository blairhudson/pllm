"""Sweep whole-response shared feedback across public context lengths."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import prod

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention import _ScoreBounds
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_sustained import SustainedFeedbackPlan

from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


@dataclass(frozen=True, slots=True)
class ContextArm:
    """Choose execution and truncation, then optionally transform the generated plan."""

    name: str
    truncation: str = "budgeted"
    lookahead: bool = True
    transform: Callable[[SustainedFeedbackPlan], SustainedFeedbackPlan] | None = None


DEFAULT_CONTEXT_ARMS = (
    ContextArm("budgeted-lookahead"),
    ContextArm("split-byte-lookahead", truncation="split_byte"),
    ContextArm("tree-lookahead", truncation="hybrid_tree"),
    ContextArm("budgeted-serial", lookahead=False),
)


def reuse_prefix_attention(plan: SustainedFeedbackPlan) -> SustainedFeedbackPlan:
    """Schedule the common speculative attention row once per layer."""
    if not plan.lookahead:
        raise ValueError("attention reuse requires speculative lookahead")
    layers = tuple(replace(layer, reuse_attention=True) for layer in plan.feedback.layers)
    return replace(plan, feedback=replace(plan.feedback, layers=layers))


def _public_bounds(plan: SustainedFeedbackPlan) -> dict:
    layers = []
    for layer in plan.feedback.layers:
        attention = layer.attention
        normalized, attended, residual, mlp_normalized = layer.bounds
        qkv = attention.projection.output_bound(normalized)
        score = _ScoreBounds.build(attention.scale, attention.width, qkv, qkv)
        layers.append(dict(
            capacity=layer.capacity, bounded_probability_mass=layer.bounded_probability_mass,
            scale=attention.scale, probability_scale=attention.probability_scale,
            input_bound=layer.input_bound, normalized_bound=normalized, qkv_bound=qkv,
            score_bound=score.score, score_square_bound=score.square,
            attended_bound=attended, residual_bound=residual, mlp_normalized_bound=mlp_normalized,
            output_bound=layer.output_bound, score_method=attention.score_method,
            reciprocal_method=attention.reciprocal_method, reuse_attention=layer.reuse_attention,
        ))
    return dict(layers=layers, logit_gap_bound=plan.feedback.score_bound)


def _schedule_demand(plan: SustainedFeedbackPlan) -> dict:
    """Count logical floor and product lanes before truncation-specific expansion."""
    schedule = plan.schedule()
    by_shift: Counter[int] = Counter()
    floor_slots = core_slots = core_triples = comparisons = peak_floor = peak_core = 0
    for floors, products in schedule:
        floor_slots += len(floors)
        core_slots += len(products)
        for name, shape, bits in floors:
            elements = prod(shape)
            by_shift[bits] += elements
            peak_floor = max(elements, peak_floor)
            if name.endswith(".inverse_lookup"):
                comparisons += elements
        for shape in products.values():
            elements = prod(shape)
            core_triples += elements
            peak_core = max(elements, peak_core)
    return dict(
        steps=len(schedule), floor_slots=floor_slots, floor_elements=sum(by_shift.values()),
        floor_elements_by_shift=dict(sorted(by_shift.items())), core_product_slots=core_slots,
        core_triples_per_party=core_triples, reciprocal_lookup_comparisons=comparisons,
        max_floor_elements_per_slot=peak_floor, max_core_triples_per_slot=peak_core,
    )


async def _measure_context(link, arm: ContextArm, decisions: int, native_threads: int) -> dict:
    row = dict(arm=arm.name, decisions=decisions, lookahead=arm.lookahead, truncation=arm.truncation)
    phase = "plan"
    try:
        plan, prompt = sustained_fixture(
            decisions=decisions, lookahead=arm.lookahead,
            score_method="zero_square", reciprocal_method="lookup",
        )
        if arm.transform is not None:
            plan = arm.transform(plan)
            if not isinstance(plan, SustainedFeedbackPlan):
                raise TypeError("context plan transform must return a SustainedFeedbackPlan")
            if plan.decisions != decisions or plan.lookahead != arm.lookahead:
                raise SharedMPCError("context plan transform changed the requested shape")
        phase = "public_schedule"
        row["public_bounds"] = _public_bounds(plan)
        row["schedule_demand"] = _schedule_demand(plan)
        phase = "whole_response"
        measured = await measure_sustained_arm(
            link, plan, prompt, truncation=arm.truncation, native_threads=native_threads,
        )
    except (SharedMPCError, ValueError) as exc:
        return dict(row, status="failed", error=dict(phase=phase, type=type(exc).__name__, message=str(exc)))
    return {**row, **measured, "status": "measured"}


async def run_shared_context_sweep(
    *,
    decisions: Sequence[int] = (16, 32, 64),
    arms: Sequence[ContextArm] = DEFAULT_CONTEXT_ARMS,
    rtt_ms: int = 30,
    native_threads: int = 4,
) -> dict:
    """Try each arm as one response; retain the first SDK refusal for failed shapes.

    Each transform receives a fresh fixture at the requested length and must
    preserve the requested decision count and lookahead mode. The sustained
    probe verifies each token and all selected KV against integer prefix replay.
    Measured arms must also agree on overlapping prefixes across the sweep.
    """
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    decisions, arms = tuple(decisions), tuple(arms)
    if not decisions or not arms:
        raise ValueError("context sweep requires decision counts and arms")
    for count in decisions:
        integer(count, "decisions", minimum=1)
    if len(set(decisions)) != len(decisions) or len({arm.name for arm in arms}) != len(arms):
        raise ValueError("context sweep requires unique decision counts and arm names")

    link = LinkConditions(latency_ms=rtt_ms / 2)
    rows = []
    reference = None
    for count in decisions:
        for arm in arms:
            row = await _measure_context(link, arm, count, native_threads)
            if row["status"] == "measured":
                if reference is not None:
                    overlap = min(count, reference["decisions"])
                    for key in ("tokens", "kv_sha256_by_decision"):
                        if row[key][:overlap] != reference[key][:overlap]:
                            raise SharedMPCError(f"context arms disagree on {key} within {overlap} decisions")
                if reference is None or count > reference["decisions"]:
                    reference = row
            rows.append(row)
    return dict(
        schema="pllm.shared_context_sweep.v1", conditions=BENCHMARK_WAN.to_spec(), rtt_ms=rtt_ms,
        native_threads=native_threads,
        scope="generated two-layer width-four binary decoder, local dealer, paced peer TCP only",
        arms=rows,
    )
