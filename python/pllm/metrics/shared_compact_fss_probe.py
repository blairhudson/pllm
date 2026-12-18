"""Matched exact-floor comparison for the sustained zero-square decoder."""

from time import perf_counter

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError

from .shared_sustained_probe import measure_sustained_arm, sustained_fixture


async def run_shared_compact_fss_probe(*, decisions: int = 16, rtt_ms: int = 30, native_threads: int = 4) -> dict:
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    plan, prompt = sustained_fixture(
        decisions=decisions, lookahead=True, score_method="zero_square", reciprocal_method="lookup",
    )
    link = LinkConditions(latency_ms=rtt_ms / 2)
    arms = []
    for method in ("split_byte", "budgeted", "compact"):
        started = perf_counter()
        arm = await measure_sustained_arm(link, plan, prompt, truncation=method, native_threads=native_threads)
        arm["whole_arm_seconds"] = perf_counter() - started
        for field in ("expanded_prefix_bytes", "compact_key_bytes", "packed_point_key_bytes"):
            arm[f"{field}_per_party"] = sum(step["material_per_party"].get(field, 0) for step in arm["steps"])
        # Stock DPF retains its key alongside its expansion; packed DPF
        # releases the packed body after issuing the prefix it will query.
        arm["ready_comparison_bytes_per_party"] = (
            arm["key_bytes_per_party"] + arm["expanded_prefix_bytes_per_party"]
            - arm["packed_point_key_bytes_per_party"]
        )
        arms.append(arm)
    if any(arm[key] != arms[0][key] for arm in arms[1:] for key in ("tokens", "kv_sha256_by_decision")):
        raise SharedMPCError("compact FSS benchmark arms disagree")
    return dict(
        schema="pllm.shared_compact_fss_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        reciprocal_method="lookup", score_method="zero_square",
        scope="generated two-layer width-four binary decoder, test dealer, paced peer TCP only",
        arms=arms,
    )
