"""Audit the critical path of the packed shared-decoder lookahead schedule."""

from __future__ import annotations

from contextlib import nullcontext

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_sustained import SustainedFeedbackPlan

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _measure_cycles
from .shared_sustained_probe import sustained_fixture, sustained_oracle


def shared_batch_dependency_paths(plan: SustainedFeedbackPlan) -> tuple[tuple[str, ...], ...]:
    """One dependent opening per operator, before expanding floor protocols.

    This witness is specific to packed lookahead with staircase RMSNorm,
    single-tile fused attention, and stacked gate/up. Require its operators to
    match the SDK schedule exactly rather than treating execution order as proof
    of a dependency. Return one path per token pair.
    """
    if not plan.lookahead or any(
        not (layer.staircase_norm and layer.reuse_attention and layer.batch_gate_up)
        or layer.attention.score_method != "fusion"
        or layer.attention.reciprocal_method != "indexed"
        or layer.attention.key_tile_size < plan.decisions
        for layer in plan.feedback.layers
    ):
        raise SharedMPCError("batch dependency witness requires the packed single-tile lookahead graph")

    lookup_stages = []
    stages = plan.schedule(lookup_stages=lookup_stages)
    paths = []
    stops = range(plan.step_width, plan.decisions + 1, plan.step_width)
    for stop, (floors, products), lookups in zip(stops, stages, lookup_stages, strict=True):
        floor_ids = {name for name, _, _ in floors}
        path = []

        def norm(prefix):
            # The nonconstant staircase reads the square sum before scaling
            # the original input. The optional compact mean precedes lookup.
            path.extend((f"{prefix}.square", f"{prefix}.square_truncate"))
            mean = f"{prefix}.staircase_mean_truncate"
            if mean in floor_ids:
                path.append(mean)
            path.extend((
                f"{prefix}.staircase_truncate", f"{prefix}.normalize", f"{prefix}.normalize_truncate",
            ))
            weight = f"{prefix}.weight_truncate"
            if weight in floor_ids:
                path.append(weight)

        for index, layer in enumerate(plan.feedback.layers):
            prefix = f"layer{index}.{stop}"
            norm(f"{prefix}.pre")
            if layer.attention.projection.scale > 1:
                path.append(f"{prefix}.qkv.truncate")
            # Dot product → score → denominator → probabilities → weighted V.
            path.extend(f"{prefix}.attention.{name}" for name in (
                "qk.0", "score_fusion", "inverse_indexed", "probability", "probability_truncate",
                "value.0", "value_truncate",
            ))
            if layer.output.scale > 1:
                path.append(f"{prefix}.out.truncate")
            norm(f"{prefix}.post")
            if layer.mlp.gate_matrix.scale > 1:
                path.append(f"{prefix}.mlp.gate_up_quantize.truncate")
            path.extend(f"{prefix}.mlp.{name}" for name in (
                "gate_square", "activation_truncate", "gate_product", "product_truncate",
            ))
            if layer.mlp.down_matrix.scale > 1:
                path.append(f"{prefix}.mlp.down_quantize.truncate")
        # The binary head reads the end of the last layer; its first decision
        # chooses the second decision and all packed candidate KV together.
        path.extend((f"head.{stop}", f"commit.{stop}"))
        scheduled = [name for name, _, _ in floors] + list(products) + [slot.operation_id for slot in lookups]
        if len(set(path)) != len(path) or sorted(path) != sorted(scheduled):
            raise SharedMPCError("batch dependency witness differs from the SDK opening schedule")
        paths.append(tuple(path))
    return tuple(paths)


async def run_shared_batch_probe(
    *, decisions: int = 16, cycles: int = 3, native_threads: int = 4,
    native_arithmetic: bool = False,
) -> dict:
    """Measure the unchanged protected graph and check its per-pair depth witness."""
    integer(decisions, "decisions", minimum=2, maximum=64)
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(native_arithmetic) is not bool or (native_arithmetic and not native_threads):
        raise ValueError("native arithmetic requires a positive native thread count")
    plan, prompt = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = reuse_prefix_attention(plan)
    paths = shared_batch_dependency_paths(plan)
    lower_bound = [len(path) for path in paths]
    expected = sustained_oracle(plan, prompt)
    executor = NativeArithmeticExecutor(threads=native_threads) if native_arithmetic else None
    with executor.activate() if executor else nullcontext():
        arm = await _measure_cycles(
            LinkConditions(latency_ms=15), plan, prompt, expected, "fused", native_threads, cycles,
        )
    if arm["status"] != "measured":
        raise SharedMPCError(f"batch dependency measurement refused: {arm['error']}")
    if len(arm["cycles"]) != cycles:
        raise SharedMPCError("batch dependency measurement did not complete every cycle")

    measurements = []
    for cycle in arm["cycles"]:
        steps = cycle["execution"]["steps"]
        observed = [step["dependent_duplex_rounds"] for step in steps]
        if len(observed) != len(lower_bound) or any(
            actual < bound for actual, bound in zip(observed, lower_bound, strict=True)
        ):
            raise SharedMPCError("measured exchanges contradict the dependency witness")
        measurements.append(dict(
            exchanges_per_pair=observed,
            peer_tcp_bytes_by_direction=[
                sum(step["directed_tcp_bytes"][side] for step in steps) for side in (0, 1)
            ],
            online_seconds=sum(step["online_seconds"] for step in steps),
            replenished_seconds=cycle["full_cycle_seconds"],
        ))
    return dict(
        schema="pllm.shared_batch_probe.v1", scope="generated two-layer width-four shared binary feedback",
        rtt_ms=30, conditions=BENCHMARK_WAN.to_spec(), native_threads=native_threads,
        native_arithmetic=native_arithmetic, decisions=decisions, exchange_target_per_pair=48,
        dependency_lower_bound_per_pair=lower_bound, first_pair_dependency_path=paths[0],
        key_bytes_per_party=arm["initial"]["keys_and_direct_tables_per_party"],
        material_bytes_per_party=arm["initial"]["material_body_bytes_per_party"],
        checks=["each token and committed KV word", "both holders' authenticated frame and lane counts",
                "one-use inventory depletion and replenishment", "paced TCP stream ledger"],
        measurements=measurements,
    )
