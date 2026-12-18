"""Matched replenishment benchmark changing only the 16-bit floor encoding."""

from pllm.runtime.shared_mpc import SharedMPCError

from .shared_cycle_probe import run_shared_cycle_probe


async def run_shared_wide_arithmetic_probe(
    *, cycles: int = 3, native_threads: int = 0, native_arithmetic: bool = False,
    native_score: bool = False,
) -> dict:
    """Run the same pair of decisions with split-byte or arithmetic wide floors."""
    report = await run_shared_cycle_probe(
        cycles=cycles, decisions=2, rtt_ms=30, native_threads=native_threads, reuse_attention=True,
        native_arithmetic=native_arithmetic, native_score=native_score, methods=("fused", "wide_fused"),
    )
    target = 64
    signatures = []
    for arm in report["arms"]:
        executions = [cycle["execution"] for cycle in arm.get("cycles", ())]
        exchanges = [
            sum(step["dependent_duplex_rounds"] for step in execution["steps"]) for execution in executions
        ]
        arm["exchanges_per_pair"] = exchanges
        arm["met_exchange_target"] = bool(exchanges) and max(exchanges) <= target
        signatures.extend(
            [(step["tokens"], step["kv_sha256_by_decision"]) for step in execution["steps"]]
            for execution in executions
        )
    if signatures and any(signature != signatures[0] for signature in signatures[1:]):
        raise SharedMPCError("wide arithmetic and split-byte cycles disagree")
    return dict(report, schema="pllm.shared_wide_arithmetic_probe.v1", exchange_target_per_pair=target)
