"""Matched generated width sweep for exact compact RMSNorm in shared feedback."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_sustained import SustainedFeedbackPlan

from .shared_scaling_probe import WIDTHS, _scaling_quote, _widen_layer, _widen_rows, scaling_fixture
from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


def norm_scale_fixture(
    *, width: int, decisions: int = 2, compact_staircase: bool = False,
) -> tuple[SustainedFeedbackPlan, np.ndarray]:
    """Use the depth-two scaling fixture with an optional exact norm schedule."""
    if type(compact_staircase) is not bool:
        raise ValueError("compact_staircase must be Boolean")
    if not compact_staircase:
        return scaling_fixture(width=width, depth=2, decisions=decisions)
    if type(width) is not int or width not in WIDTHS:
        raise ValueError(f"expected width in {WIDTHS}")
    integer(decisions, "decisions", minimum=2, maximum=16)
    base, prompt = sustained_fixture(decisions=decisions, score_method="zero_square")
    groups = width // 4
    bound = base.feedback.layers[0].input_bound
    layers = []
    for index, template in enumerate(base.feedback.layers, start=1):
        layer = _widen_layer(template, groups) if groups > 1 else template
        layer = replace(layer, input_bound=bound, compact_norm_staircase=True)
        try:
            bound = layer.output_bound
        except SharedMPCError as exc:
            raise SharedMPCError(f"layer {index}: {exc}") from exc
        layers.append(layer)
    feedback = replace(
        base.feedback, layers=tuple(layers), embeddings=_widen_rows(base.feedback.embeddings, groups),
    )
    return replace(base, feedback=feedback), _widen_rows(prompt, groups)


def _quoted_fixture(width: int, decisions: int, compact: bool):
    try:
        plan, prompt = norm_scale_fixture(width=width, decisions=decisions, compact_staircase=compact)
    except SharedMPCError as exc:
        return dict(status="refused", stage="fixture", reason=str(exc)), None
    return _scaling_quote(plan), (plan, prompt)


async def run_shared_norm_scale_probe(
    *, rtt_ms: int = 30, native_threads: int = 4, quotes_only: bool = False,
) -> dict:
    """Quote both horizons and measure admitted pairs under matching budgets and WAN."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(quotes_only) is not bool:
        raise ValueError("quotes_only must be Boolean")
    link = LinkConditions(latency_ms=rtt_ms / 2)
    cases = []
    for width in WIDTHS:
        arms = {}
        for name, compact in (("sum", False), ("compact_mean", True)):
            quote_two, fixture = _quoted_fixture(width, 2, compact)
            quote_sixteen, _ = _quoted_fixture(width, 16, compact)
            arm = dict(quotes={"2": quote_two, "16": quote_sixteen})
            arms[name] = arm
            if quotes_only or quote_two["status"] != "stock_admitted":
                continue
            assert fixture is not None
            try:
                arm["pair"] = await measure_sustained_arm(
                    link, *fixture, truncation="budgeted", native_threads=native_threads,
                )
            except SharedMPCError as exc:
                if str(exc) != "split-byte session exceeds aggregate or stage material budget":
                    raise
                arm["pair_refusal"] = dict(stage="mixed_preflight", reason=str(exc))
        baseline = arms["sum"].get("pair")
        compact = arms["compact_mean"].get("pair")
        if baseline is not None and compact is not None and any(
            baseline[key] != compact[key] for key in ("tokens", "kv_sha256_by_decision")
        ):
            raise SharedMPCError("compact RMSNorm differs in tokens or selected KV prefixes")
        cases.append(dict(width=width, depth=2, arms=arms))
    return dict(
        schema="pllm.shared_norm_scale_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        native_threads=native_threads, quotes_only=quotes_only, truncation="budgeted",
        score_method="zero_square", reciprocal_method="lookup",
        scope="generated binary feedback, local dealer, paced peer TCP only",
        cases=cases,
    )
