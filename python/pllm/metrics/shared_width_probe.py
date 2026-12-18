"""Matched width admission sweep and replenished trusted-dealer WAN cycles."""

from contextlib import nullcontext
from dataclasses import replace

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_width import quote_shared_width

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _measure_cycles
from .shared_norm_scale_probe import norm_scale_fixture
from .shared_sustained_probe import sustained_oracle

WIDTHS = (4, 8, 16, 32)
HORIZONS = (16, 32)
ARMS = ("baseline", "fused_norm_tail")


def width_fixture(*, width: int, decisions: int):
    """Hold public weights, bounds, and arithmetic constant across horizons."""
    if type(width) is not int or width not in WIDTHS:
        raise ValueError(f"expected width in {WIDTHS}")
    integer(decisions, "decisions", minimum=2, maximum=32)
    if decisions % 2:
        raise ValueError("paired feedback requires an even decision count")
    plan, prompt = norm_scale_fixture(width=width, decisions=16, compact_staircase=True)
    layers = tuple(
        replace(layer, capacity=decisions, attention=replace(
            layer.attention, reciprocal_method="indexed", score_method="fusion",
        ))
        for layer in plan.feedback.layers
    )
    return reuse_prefix_attention(replace(plan, decisions=decisions, feedback=replace(plan.feedback, layers=layers))), prompt


def _arms(plan):
    fused_layers = tuple(replace(layer, fuse_norm_tail=True) for layer in plan.feedback.layers)
    return dict(zip(ARMS, (plan, replace(plan, feedback=replace(plan.feedback, layers=fused_layers))), strict=True))


def _quoted_arms(width: int, decisions: int) -> dict:
    plan, _ = width_fixture(width=width, decisions=decisions)
    return {name: quote_shared_width(arm) for name, arm in _arms(plan).items()}


def width_admission_sweep() -> list[dict]:
    """For each refused arm, find its largest quoted complete shorter response."""
    cases = []
    for width in WIDTHS:
        cache = {}
        for target in HORIZONS:
            for decisions in range(target, 1, -2):
                if decisions not in cache:
                    cache[decisions] = _quoted_arms(width, decisions)
                checked = range(target, decisions - 1, -2)
                if all(any(cache[length][arm]["status"] == "quoted" for length in checked) for arm in ARMS):
                    break
            case = dict(width=width, depth=2, decisions=target, arms={})
            for arm in ARMS:
                best = next((length for length in checked if cache[length][arm]["status"] == "quoted"), None)
                case["arms"][arm] = dict(
                    at_target=cache[target][arm], largest_admitted_decisions=best,
                    at_largest=cache[best][arm] if best is not None and best != target else None,
                    next_larger=cache[best + 2][arm] if best is not None and best != target else None,
                )
            cases.append(case)
    return cases


async def run_shared_width_probe(
    *, profiles: tuple[tuple[int, int], ...] = (), cycles: int = 2,
    rtt_ms: int = 30, native_threads: int = 4, native_arithmetic: bool = False,
) -> dict:
    """Quote the sweep; optionally measure selected shapes in both arms."""
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if type(native_arithmetic) is not bool or (native_arithmetic and not native_threads):
        raise ValueError("native arithmetic requires native threads")
    executor = NativeArithmeticExecutor(threads=native_threads) if profiles and native_arithmetic else None
    cases = width_admission_sweep()
    link = LinkConditions(latency_ms=rtt_ms / 2)
    measured = []
    with executor.activate() if executor else nullcontext():
        for width, decisions in profiles:
            plan, prompt = width_fixture(width=width, decisions=decisions)
            expected = sustained_oracle(plan, prompt)
            report = dict(width=width, depth=2, decisions=decisions, arms={})
            issued = set()
            for name, arm in _arms(plan).items():
                quote = quote_shared_width(arm)
                if quote["status"] == "refused":
                    report["arms"][name] = quote
                    continue
                result = await _measure_cycles(link, arm, prompt, expected, "fused", native_threads, cycles)
                if result["status"] == "measured":
                    for fill in (result["initial"], *(cycle["replacement"] for cycle in result["cycles"])):
                        demand = quote["allocated_demand"]
                        if (fill["session_id"] in issued or fill["floor_elements"] != demand["floor_elements"]
                                or fill["keys_and_direct_tables_per_party"] != demand["key_bytes"]
                                or fill["material_body_bytes_per_party"] != demand["body_bytes"]):
                            raise SharedMPCError("width cycle refill differs from quote or reuses a session")
                        issued.add(fill["session_id"])
                report["arms"][name] = result
            measured.append(report)
    return dict(
        schema="pllm.shared_width_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        native_threads=native_threads, native_arithmetic=native_arithmetic,
        scope="generated two-layer binary feedback; simulated WAN for dealer delivery and peer execution",
        cases=cases, measurements=measured,
    )
