"""Matched local SDK benchmark for exact fused score interval keys."""

import hashlib
from contextlib import nullcontext
from statistics import median
from time import perf_counter, process_time
from uuid import uuid4

import numpy as np

from pllm import __version__
from pllm.deployment.network import integer
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_score_fusion import ScoreFusionDealer
from pllm.runtime.shared_score_fusion_interval import evaluate_interval_batch

from .shared_score_fusion_probe import _fixture


def _measure(schedule, raw, executor):
    dealer = ScoreFusionDealer(schedule, uuid4().hex)
    inventories = ()
    with executor.activate() if executor else nullcontext():
        try:
            wall, cpu = perf_counter(), process_time()
            inventories = dealer.issue()
            issue_cpu, issue_wall = process_time() - cpu, perf_counter() - wall
            key_bytes, body_bytes = inventories[0].ready_bytes
            if (
                (key_bytes, body_bytes) != inventories[1].ready_bytes
                or key_bytes != sum(slot.key_bytes for slot in schedule.slots)
                or body_bytes != sum(slot.body_bytes for slot in schedule.slots)
            ):
                raise SharedMPCError("native score probe inventory differs from admission")
            # In-process benchmark fixture only: simulate the public masked
            # opening outside the timing, then evaluate both one-use holders.
            work = []
            for slot, values in zip(schedule.slots, raw, strict=True):
                left, right = (inv._material[slot.operation_id].shift for inv in inventories)
                opened = (values + slot.raw_bound + left + right) & ((1 << slot.bits) - 1)
                work.append((slot, opened))
            wall, cpu = perf_counter(), process_time()
            outputs = [
                tuple(
                    evaluate_interval_batch(
                        inventory._take(slot).keys, party, slot.bits, opened, slot._changes, slot._last,
                    )
                    for party, inventory in enumerate(inventories)
                )
                for slot, opened in work
            ]
            eval_cpu, eval_wall = process_time() - cpu, perf_counter() - wall
            if any(inventory.remaining for inventory in inventories):
                raise SharedMPCError("native score probe did not consume all admitted material")
        finally:
            for inventory in inventories:
                inventory.cancel()
    digest = hashlib.sha256()
    for slot, values, (left, right) in zip(schedule.slots, raw, outputs, strict=True):
        scores = left + right
        expected = slot.scale + (values // slot.scale) * slot.coefficient // slot.scale
        np.testing.assert_array_equal(scores, expected.ravel())
        digest.update(scores.astype("<u8", copy=False).tobytes())
    return dict(
        issue_wall_seconds=issue_wall, issue_process_cpu_seconds=issue_cpu,
        eval_wall_seconds=eval_wall, eval_process_cpu_seconds=eval_cpu,
    ), digest.hexdigest()


def run_shared_native_score_local(*, decisions: int = 32, repeats: int = 11, threads: int = 4) -> dict:
    """Measure dealer issuance and both party-local evaluations separately."""
    if type(decisions) is not int or decisions not in (16, 32):
        raise ValueError("native score probe requires the 16- or 32-decision generated fixture")
    integer(repeats, "repeats", minimum=1, maximum=100)
    integer(threads, "threads", minimum=2, maximum=8)
    _, schedule, _ = _fixture(decisions)
    rng = np.random.default_rng(24)
    raw = tuple(rng.integers(-slot.raw_bound, slot.raw_bound + 1, size=slot.active_shape) for slot in schedule.slots)
    arms = (
        ("python", None),
        ("native_serial", NativeScoreExecutor(threads=1)),
        ("native_parallel", NativeScoreExecutor(threads=threads)),
    )
    digests = set()
    for _, executor in arms:
        _, digest = _measure(schedule, raw, executor)
        digests.add(digest)
    samples = {name: [] for name, _ in arms}
    for repeat in range(repeats):
        offset = repeat % len(arms)
        for name, executor in arms[offset:] + arms[:offset]:
            timings, digest = _measure(schedule, raw, executor)
            samples[name].append(timings)
            digests.add(digest)
    if len(digests) != 1:
        raise SharedMPCError("native score arms returned different score outputs")
    medians = {
        name: {key: median(sample[key] for sample in rows) for key in rows[0]}
        for name, rows in samples.items()
    }
    return dict(
        schema="pllm.shared_native_score_local.v1", pllm_version=__version__,
        scope="local score interval issuance and both party-local evaluations; no transport",
        includes="fresh dealer masks and roots, key packing, native binding, one-use inventories and result arrays",
        excludes="executor startup, input generation, public opening exchange, causal scatter and verification",
        fixture="generated two-layer width-four decoder, prefix reuse, zero-square scores",
        decisions=decisions, repeats=repeats, executor_threads=dict(python=0, native_serial=1, native_parallel=threads),
        slots=[
            dict(bits=slot.bits, lanes=slot.elements, raw_bound=slot.raw_bound, changes=len(slot._changes))
            for slot in schedule.slots
        ],
        active_scores=sum(slot.elements for slot in schedule.slots),
        issued_key_bytes_per_party=sum(slot.key_bytes for slot in schedule.slots),
        issued_body_bytes_per_party=sum(slot.body_bytes for slot in schedule.slots),
        outputs_sha256=digests.pop(),
        samples=samples, medians=medians,
        median_wall_speedup={
            name: {
                phase: medians["python"][f"{phase}_wall_seconds"] / medians[name][f"{phase}_wall_seconds"]
                for phase in ("issue", "eval")
            }
            for name in ("native_serial", "native_parallel")
        },
    )
