"""Width and depth sensitivity of generated, budgeted shared feedback."""

from __future__ import annotations

from dataclasses import replace
from math import prod

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_layer import SharedLayerPlan
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, ReferenceDealer, SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_sustained import SustainedFeedbackPlan

from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


WIDTHS = (4, 8, 16, 32, 64, 128)
DEPTHS = (2, 4, 8)
_FLOOR_CAP = 16_384
_KEY_CAP = 2 << 20
_BODY_CAP = 8 << 20


def _widen_blocks(coefficients: np.ndarray, groups: int) -> np.ndarray:
    """Keep row L1 norms fixed while mixing alternating columns across groups."""
    rows, cols = coefficients.shape
    widened = np.zeros((rows * groups, cols * groups), dtype=coefficients.dtype)
    lanes = np.arange(cols)
    for group in range(groups):
        sources = ((group + lanes % 2) % groups) * cols + lanes
        widened[group * rows:(group + 1) * rows, sources] = coefficients
    return widened


def _widen_projection(matrix: PublicQuantizedMatrix, groups: int) -> PublicQuantizedMatrix:
    return replace(matrix, coefficients=_widen_blocks(matrix.coefficients, groups),
                   row_multipliers=np.tile(matrix.row_multipliers, groups))


def _widen_layer(layer: SharedLayerPlan, groups: int) -> SharedLayerPlan:
    attention = layer.attention
    projection = attention.projection
    # Widen each head in place. The scalar oracle supports one KV head.
    head_count = attention.query_heads + 2 * attention.kv_heads
    coefficients = np.split(projection.coefficients, head_count)
    multipliers = np.split(projection.row_multipliers, head_count)
    # The output projection receives head-major attention values, not group-major blocks.
    columns = np.arange(groups * attention.query_heads * attention.width)
    columns = columns.reshape(groups, attention.query_heads, attention.width).transpose(1, 0, 2).ravel()
    output = _widen_projection(layer.output, groups)
    attention = replace(
        attention, width=attention.width * groups,
        projection=replace(projection,
                           coefficients=np.concatenate([_widen_blocks(part, groups) for part in coefficients]),
                           row_multipliers=np.concatenate([np.tile(part, groups) for part in multipliers])),
    )
    mlp = layer.mlp
    return replace(
        layer, attention=attention, output=replace(output, coefficients=output.coefficients[:, columns]),
        before_attention=replace(layer.before_attention, weight=np.tile(layer.before_attention.weight, groups)),
        before_mlp=replace(layer.before_mlp, weight=np.tile(layer.before_mlp.weight, groups)),
        mlp=replace(
            mlp, gate=_widen_blocks(mlp.gate, groups), up=_widen_blocks(mlp.up, groups),
            down=_widen_blocks(mlp.down, groups),
            gate_row_multipliers=np.tile(mlp.gate_matrix.row_multipliers, groups),
            up_row_multipliers=np.tile(mlp.up_matrix.row_multipliers, groups),
            down_row_multipliers=np.tile(mlp.down_matrix.row_multipliers, groups),
        ),
    )


def _tail_layer(layer: SharedLayerPlan, index: int) -> SharedLayerPlan:
    """Add a weak residual layer with nonzero projections under the same norm calibration."""
    order = np.roll(np.arange(4), index - 1)
    attention = layer.attention
    projection = replace(attention.projection, coefficients=attention.projection.coefficients[:, order], scale=32)
    return replace(
        layer, attention=replace(attention, projection=projection),
        output=replace(layer.output, coefficients=layer.output.coefficients[order], scale=64),
        before_mlp=replace(layer.before_mlp, weight=layer.before_mlp.weight // 4),
        mlp=replace(layer.mlp, gate_scale=64, up_scale=64, down_scale=64),
    )


def _widen_rows(values: np.ndarray, groups: int) -> np.ndarray:
    return np.concatenate([np.roll(values, group, axis=-1) * (-1)**group for group in range(groups)], axis=-1)


def scaling_fixture(*, width: int, depth: int, decisions: int = 2) -> tuple[SustainedFeedbackPlan, np.ndarray]:
    """Build a generated stack, with the exact sustained fixture at width four and depth two."""
    if type(width) is not int or width not in WIDTHS or type(depth) is not int or depth not in DEPTHS:
        raise ValueError(f"expected width in {WIDTHS} and depth in {DEPTHS}")
    integer(decisions, "decisions", minimum=2, maximum=16)
    baseline, prompt = sustained_fixture(decisions=decisions, score_method="zero_square")
    if (width, depth) == (4, 2):
        return baseline, prompt

    groups = width // 4
    templates = list(baseline.feedback.layers)
    templates.extend(_tail_layer(templates[0], index) for index in range(2, depth))
    bound = templates[0].input_bound
    layers = []
    for index, template in enumerate(templates):
        layer = _widen_layer(template, groups) if groups > 1 else template
        layer = replace(layer, input_bound=bound)
        try:
            bound = layer.output_bound
        except SharedMPCError as exc:
            raise SharedMPCError(f"layer {index + 1}: {exc}") from exc
        layers.append(layer)

    feedback = replace(baseline.feedback, layers=tuple(layers),
                       embeddings=_widen_rows(baseline.feedback.embeddings, groups))
    return replace(baseline, feedback=feedback), _widen_rows(prompt, groups)


def _scaling_quote(plan: SustainedFeedbackPlan) -> dict:
    # This is the mandatory stock projection in prepare_wide_steps, without issuance.
    # A pass does not quote the replacement tables or imply mixed-material admission.
    try:
        schedule = plan.schedule()
        slots = tuple(slot for floors, _ in schedule for slot in exact_probe_schedule(floors, "hybrid_tree")[0])
    except SharedMPCError as exc:
        return dict(status="refused", stage="schedule", reason=str(exc))
    demands = dict(
        floor_elements=sum(prod(slot.shape) for slot in slots),
        floor_slots=len(slots),
        core_triples_per_party=sum(prod(shape) for _, core in schedule for shape in core.values()),
    )
    try:
        stock = ReferenceDealer("shared-scaling-quote", opened_element_budget=_FLOOR_CAP).admit_exact_session(
            "0" * 64, slots, max_key_bytes_per_party=_KEY_CAP, max_material_body_bytes_per_party=_BODY_CAP,
        )
    except SharedMPCError as exc:
        return dict(status="refused", stage="stock_preflight", reason=str(exc), **demands)
    return dict(
        status="stock_admitted", stage="stock_preflight", **demands,
        stock_key_bytes_per_party=stock.per_party_key_bytes,
        stock_body_bytes_per_party=stock.per_party_material_body_bytes,
    )


async def run_shared_scaling_probe(
    *, rtt_ms: int = 30, native_threads: int = 4, quotes_only: bool = False,
) -> dict:
    """Quote 2 and 16 decisions; measure each admitted pair with budgeted material."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(quotes_only) is not bool:
        raise ValueError("quotes_only must be Boolean")
    link = LinkConditions(latency_ms=rtt_ms / 2)
    cases = [(width, 2) for width in WIDTHS] + [(4, depth) for depth in DEPTHS[1:]]
    results = []
    for width, depth in cases:
        quotes = {}
        result = dict(width=width, depth=depth, quotes=quotes)
        for decisions in (2, 16):
            try:
                plan, prompt = scaling_fixture(width=width, depth=depth, decisions=decisions)
            except SharedMPCError as exc:
                quotes[str(decisions)] = dict(status="refused", stage="fixture", reason=str(exc))
                continue
            quote = _scaling_quote(plan)
            quotes[str(decisions)] = quote
            if decisions != 2 or quotes_only or quote["status"] != "stock_admitted":
                continue
            try:
                result["pair"] = await measure_sustained_arm(
                    link, plan, prompt, truncation="budgeted", native_threads=native_threads,
                )
            except SharedMPCError as exc:
                # This SDK error is raised before inventories are constructed.
                if str(exc) != "split-byte session exceeds aggregate or stage material budget":
                    raise
                result["pair_refusal"] = dict(stage="mixed_preflight", reason=str(exc))
        results.append(result)
    return dict(
        schema="pllm.shared_scaling_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        native_threads=native_threads, quotes_only=quotes_only, truncation="budgeted",
        score_method="zero_square", reciprocal_method="lookup",
        stock_caps=dict(floor_elements=_FLOOR_CAP, key_bytes_per_party=_KEY_CAP, body_bytes_per_party=_BODY_CAP),
        scope="generated binary feedback, local dealer, paced peer TCP only",
        cases=results,
    )
