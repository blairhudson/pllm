"""Matched SDK benchmarks for Python and native compact arithmetic FSS."""

from contextlib import nullcontext
from statistics import median
from time import perf_counter, process_time

import numpy as np

from pllm import __version__
from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_compact_fss import arithmetic_key_bytes, issue_arithmetic_comparisons
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor

from .shared_context_probe import reuse_prefix_attention
from .shared_sustained_probe import measure_sustained_arm, sustained_fixture

_LAYOUT = ((8, 16), (9, 256), (10, 1024))


def _measure_local(work, executor):
    batches = []
    with executor.activate() if executor else nullcontext():
        wall, cpu = perf_counter(), process_time()
        for bits, points, _ in work:
            batches.append(issue_arithmetic_comparisons(points, bits))
        issue_cpu, issue_wall = process_time() - cpu, perf_counter() - wall
        wall, cpu = perf_counter(), process_time()
        evaluated = [
            (left.compare_once(queries), right.compare_once(queries))
            for (_, _, queries), (left, right) in zip(work, batches, strict=True)
        ]
        eval_cpu, eval_wall = process_time() - cpu, perf_counter() - wall
    for (_, points, queries), (left, right) in zip(work, evaluated, strict=True):
        np.testing.assert_array_equal(left + right, queries < points)
    return dict(
        issue_wall_seconds=issue_wall, issue_process_cpu_seconds=issue_cpu,
        eval_wall_seconds=eval_wall, eval_process_cpu_seconds=eval_cpu,
    )


def run_shared_native_arithmetic_local(*, repeats: int = 11, threads: int = 4) -> dict:
    """Time dealer issuance and subsequent evaluation for each role, separately."""
    integer(repeats, "repeats", minimum=1, maximum=100)
    integer(threads, "threads", minimum=2, maximum=8)
    rng = np.random.default_rng(289)
    work = [
        (bits, rng.integers(1 << bits, size=lanes), rng.integers(1 << bits, size=lanes))
        for bits, lanes in _LAYOUT
    ]
    arms = (
        ("python", None),
        ("native_serial", NativeArithmeticExecutor(threads=1)),
        ("native_parallel", NativeArithmeticExecutor(threads=threads)),
    )
    samples = {name: [] for name, _ in arms}
    for _, executor in arms:
        _measure_local(work, executor)
    for repeat in range(repeats):
        offset = repeat % len(arms)
        for name, executor in arms[offset:] + arms[:offset]:
            samples[name].append(_measure_local(work, executor))
    medians = {
        name: {key: median(sample[key] for sample in rows) for key in rows[0]}
        for name, rows in samples.items()
    }
    return dict(
        schema="pllm.shared_native_arithmetic_local.v1", pllm_version=__version__,
        scope="local compact DCF issuance and party-local query evaluation; no transport",
        includes="fresh dealer roots, key packing, native binding, one-use owners and result arrays",
        excludes="executor startup, input generation, signed-floor protocol and offline verification",
        layout=[dict(bits=bits, lanes=lanes) for bits, lanes in _LAYOUT],
        issued_body_bytes_per_party=sum(arithmetic_key_bytes(bits) * lanes for bits, lanes in _LAYOUT),
        repeats=repeats, executor_threads=dict(python=0, native_serial=1, native_parallel=threads),
        samples=samples, medians=medians,
    )


async def run_shared_native_arithmetic_wan(
    *, decisions: int = 16, rtt_ms: int = 30, threads: int = 4,
) -> dict:
    """Use identical compact schedules and shaped peer links for both arms."""
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(threads, "threads", minimum=1, maximum=8)
    plan, prompt = sustained_fixture(
        decisions=decisions, lookahead=True, reciprocal_method="lookup", score_method="zero_square",
    )
    plan = reuse_prefix_attention(plan)
    link = LinkConditions(latency_ms=rtt_ms / 2)
    executor = NativeArithmeticExecutor(threads=threads)
    arms = []
    for name, scope in (("python", nullcontext()), ("native", executor.activate())):
        with scope:
            arm = await measure_sustained_arm(
                link, plan, prompt, truncation="compact", native_threads=threads,
            )
        compact_bytes = sum(step["material_per_party"]["compact_key_bytes"] for step in arm["steps"])
        if compact_bytes == 0:
            raise SharedMPCError("sustained compact schedule did not select any arithmetic DCF")
        arms.append(dict(arithmetic_executor=name, compact_key_bytes_per_party=compact_bytes, **arm))
    same = (
        "tokens", "kv_sha256_by_decision", "dependent_duplex_rounds", "directed_tcp_bytes",
        "material_body_bytes_per_party", "key_bytes_per_party", "compact_key_bytes_per_party",
    )
    if any(arms[0][field] != arms[1][field] for field in same):
        raise SharedMPCError("native arithmetic arms disagree on results or schedule")
    return dict(
        schema="pllm.shared_native_arithmetic_wan.v1", pllm_version=__version__,
        scope="generated two-layer width-four binary decoder, test dealer, paced peer TCP only",
        rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        reuse_attention=True, reciprocal_method="lookup", score_method="zero_square",
        boolean_prefix_threads=threads, native_arithmetic_threads=threads, arms=arms,
    )
