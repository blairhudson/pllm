"""One-opening dependency witnesses for the integrated binary feedback graphs."""

from dataclasses import replace

from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
from pllm.runtime.shared_sustained import SustainedFeedbackPlan

from .shared_context_probe import reuse_prefix_attention
from .shared_sustained_probe import sustained_fixture


def integrated_dependency_paths(plan: SustainedFeedbackPlan) -> tuple[tuple[str, ...], ...]:
    """Verify each serial dependency witness against the complete logical schedule.

    This audit covers packed two-layer lookahead with single-tile fused scores,
    indexed reciprocals, fused norm tails, and raw indexed norm statistics.
    Each named opening costs at least one exchange with the existing protocols.
    """
    if not (
        plan.lookahead and plan.compact_lookups and not plan.prune_certified_qk
        and len(plan.feedback.layers) == 2
        and all(
            layer.staircase_norm and layer.reuse_attention and layer.batch_gate_up and layer.fuse_norm_tail
            and layer.norm_lookup in ("square_inverse_interval", "inverse_interval")
            and layer.gate_fusion in (None, "interval")
            and layer.attention.score_method == "fusion"
            and layer.attention.reciprocal_method == "indexed"
            and layer.attention.probability_method == "floor"
            and layer.attention.key_tile_size >= plan.decisions
            for layer in plan.feedback.layers
        )
    ):
        raise SharedMPCError("integrated dependency audit requires the packed single-tile graph")

    lookup_stages = []
    stages = plan.schedule(lookup_stages=lookup_stages)
    paths = []
    stops = range(plan.step_width, plan.decisions + 1, plan.step_width)
    for stop, (floors, products), lookups in zip(stops, stages, lookup_stages, strict=True):
        scheduled = [name for name, _, _ in floors] + list(products) + [slot.operation_id for slot in lookups]
        admitted = set(scheduled)
        specialized_score = next((slot.operation_id for slot in lookups
                                  if isinstance(slot, ScoreFloorFusion)
                                  and slot.operation_id.startswith("score.feedback.")), None)
        path = []

        def norm(prefix, lookup_method):
            square = ("square_lookup",) if lookup_method == "square_inverse_interval" else (
                "square", "square_truncate",
            )
            # A nonconstant inverse consumes the reduced squares. Normalize
            # consumes the inverse; fractional gamma lanes need both floors.
            path.extend(f"{prefix}.{name}" for name in (
                *square, "staircase_lookup", "normalize", "normalize_truncate", "weight_truncate",
            ))

        for index, layer in enumerate(plan.feedback.layers):
            prefix = f"layer{index}.{stop}"
            qkv = f"{prefix}.qkv.truncate"
            preprojected = index == 0 and stop > plan.step_width and plan.precompute_embeddings
            if not preprojected:
                norm(f"{prefix}.pre", layer.norm_lookup)
                if layer.attention.projection.scale > 1:
                    path.append(qkv)
            # QK consumes the projected/cached operands. With non-pruned QK
            # the scores feed the denominator, and the per-position floor
            # feeds the weighted V product. The residual feeds the post norm.
            score = (specialized_score if index == 0 and specialized_score is not None
                     else f"{prefix}.attention.score_fusion")
            path.extend((f"{prefix}.attention.qk.0", score))
            path.extend(f"{prefix}.attention.{name}" for name in (
                "inverse_indexed", "probability", "probability_truncate",
                "value.0", "value_truncate",
            ))
            if layer.output.scale > 1:
                path.append(f"{prefix}.out.truncate")
            norm(f"{prefix}.post", layer.norm_lookup)
            mlp = f"{prefix}.mlp"
            if layer.mlp.gate_matrix.scale > 1:
                path.append(f"{mlp}.gate_up_quantize.truncate")
            gate = ("gate_activation",) if layer.gate_fusion else ("gate_square", "activation_truncate")
            path.extend(f"{mlp}.{name}" for name in (*gate, "gate_product", "product_truncate"))
            if layer.mlp.down_matrix.scale > 1:
                path.append(f"{mlp}.down_quantize.truncate")
        # Candidate KV already exists; the head's first private bit is a
        # required operand for the single packed token/KV commitment.
        path.extend((f"head.{stop}", plan._commit_operation(stop)))
        if len(path) != len(scheduled) or set(path) != admitted:
            raise SharedMPCError("integrated dependency witness differs from the SDK opening schedule")
        paths.append(tuple(path))
    return tuple(paths)


def integrated_round_audits() -> list[dict]:
    """Rebuild the historical 32/48 decision cycle variants without issuing stock."""
    rows = []
    for decisions, norm_lookup, gate_fusion in (
        (32, "square_inverse_interval", "interval"),
        (48, "inverse_interval", "interval"),
        (48, "inverse_interval", None),
    ):
        plan, _ = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
        plan = reuse_prefix_attention(plan)
        layers = tuple(
            replace(layer, fuse_norm_tail=True, norm_lookup=norm_lookup, gate_fusion=gate_fusion)
            for layer in plan.feedback.layers
        )
        plan = replace(plan, feedback=replace(plan.feedback, layers=layers), compact_lookups=True,
                       precompute_embeddings=True, aggregate_equal_scores=True)
        paths = integrated_dependency_paths(plan)
        rows.append(dict(
            decisions=decisions, norm_lookup=norm_lookup, gate_fusion=gate_fusion,
            optimistic_exchanges_by_pair=[len(path) for path in paths],
            prompt_dependency_path=paths[0], first_feedback_dependency_path=paths[1],
            batchable_multiply_exchanges=0,
        ))
    return rows
