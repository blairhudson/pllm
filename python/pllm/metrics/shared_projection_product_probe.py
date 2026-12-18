"""Measure signed gated products locally and quote the unchanged binary graph."""

from dataclasses import replace
from math import prod

import numpy as np

from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_prefix import PREFIX_ROWS
from pllm.runtime.shared_projection_reuse import GateProjectionReuse, _row_key

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _cycle_demand
from .shared_gate_fusion_probe import _measure, integer_mlp_oracle
from .shared_sustained_probe import sustained_fixture


def _mixed_fixture(decisions, method):
    plan, _ = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    first, second = plan.feedback.layers
    second = replace(second, attention=replace(
        second.attention, score_fusion_encoding="packed_feedback", probability_method="indexed_vector",
    ))
    layers = tuple(replace(layer, fuse_norm_tail=True, norm_lookup="square_inverse_interval", gate_fusion=method)
                   for layer in (first, second))
    return replace(
        plan, feedback=replace(plan.feedback, layers=layers), compact_lookups=True,
        precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=True,
    )


def _schedule(plan):
    lookups = []
    stages = []
    for floors, core in plan.schedule(lookup_stages=lookups):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))
    return stages, lookups


def _mixed_quote(decisions):
    vector, fused = (_schedule(_mixed_fixture(decisions, method))
                     for method in ("projection_vector", "projection_product"))
    if fused != vector:
        raise SharedMPCError("projection product changed the cross-lane graph schedule")
    stages, lookups = fused
    demand = _cycle_demand(stages, lookups)
    gate_slots = [slot for stage in lookups for slot in stage if slot.operation_id.endswith(".mlp.gate_activation")]
    return dict(
        decisions=decisions, identical_schedules=True, fallback_slots=len(gate_slots),
        raw_vector_fallback_slots=sum(bool(slot.additional_columns) for slot in gate_slots),
        fused_product_slots=0, **demand,
    )


def _pair_table_quote(layer):
    """Price a rectangular table over both actual same-lane coordinates."""
    bound = layer._mlp_execution_bound(*layer.bounds[2:])
    gate, up = layer.mlp.gate_matrix, layer.mlp.up_matrix

    def spans(matrix):
        for row, multiplier in zip(matrix.coefficients, matrix.row_multipliers, strict=True):
            key, factor = _row_key(row)
            raw = bound * sum(map(abs, key))
            scaled = raw * factor * int(multiplier)
            yield key, 2 * raw + 1, scaled // matrix.scale - (-scaled // matrix.scale) + 1

    lanes = []
    for (g, g_raw, g_codes), (u, u_raw, u_codes) in zip(spans(gate), spans(up), strict=True):
        raw, quantized = g_raw * u_raw, g_codes * u_codes
        lanes.append(dict(
            same_form=g == u or g == tuple(-word for word in u),
            raw_pair_codes=raw, quantized_pair_codes=quantized,
            raw_pair_dense_bytes_per_index=8 << (raw - 1).bit_length(),
            quantized_pair_dense_bytes_per_index=8 << (quantized - 1).bit_length(),
        ))
    return dict(hidden_bound=bound, lanes=lanes)


async def run_shared_projection_product_probe():
    """Keep cross-lane and rewired same-lane cohorts separate."""
    layers = _mixed_fixture(16, "projection_vector").feedback.layers
    audit = [_pair_table_quote(layer) for layer in layers]

    rng = np.random.default_rng(24)
    inputs = []
    for i in range(8):
        pair = []
        for layer in layers:
            gate = layer.mlp.gate_matrix
            bound = layer._mlp_execution_bound(*layer.bounds[2:])
            rows = rng.integers(-bound, bound + 1, size=(*PREFIX_ROWS, gate.coefficients.shape[1]))
            corner = np.sign(gate.coefficients[i % gate.coefficients.shape[0]]).astype(np.int64) * bound
            rows.reshape(-1, rows.shape[-1])[:2] = (corner, -corner)
            pair.append(rows)
        inputs.append(tuple(pair))

    same_lane = tuple(replace(layer, mlp=replace(layer.mlp, up=4 * layer.mlp.gate)) for layer in layers)
    cohorts = {}
    for name, cohort in (("original_cross_lane", layers), ("rewired_same_lane", same_lane)):
        reuse = [
            GateProjectionReuse.compile_product(
                layer.mlp.gate_matrix, layer.mlp.up_matrix, rows.shape,
                hidden_bound=layer._mlp_execution_bound(*layer.bounds[2:]), scale=layer.attention.scale, prefix="mlp",
            )
            for layer, rows in zip(cohort, inputs[0], strict=True)
        ]
        expected = [
            [integer_mlp_oracle(rows, layer.mlp, layer.attention.scale)
             for layer, rows in zip(cohort, pair, strict=True)] for pair in inputs
        ]
        arms = [await _measure(cohort, inputs, expected, method)
                for method in ("projection_vector", "projection_product")]
        if arms[0]["outputs_sha256"] != arms[1]["outputs_sha256"]:
            raise SharedMPCError("projection product arms disagree with each other")
        cohorts[name] = dict(
            fused_elements_per_pair=sum(item.slot.elements for item in reuse if item is not None),
            input_rows_per_layer=prod(PREFIX_ROWS), arms=arms,
        )
    return dict(
        schema="pllm.shared_projection_product_probe.v1",
        scope="local staged MLP kernels; full cross-lane graph is a static quote",
        decisions=16, cohorts=cohorts, mixed_graph=[_mixed_quote(n) for n in (48, 64)],
        bivariate_rectangle=dict(indexed_row_limit=1024, layers=audit),
    )
