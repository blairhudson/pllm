"""Bind a supervised local checkpoint to the CPU-only K4 PRE64 comparison."""

from dataclasses import replace
from math import isfinite
import os
from pathlib import Path
from types import SimpleNamespace

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer
from examples.benchmarks.openfhe_trained_admission import trained_k4_clear_quote
from pllm._benchmark_contract import BenchmarkResourcePolicy
from pllm.metrics import BenchmarkChecks, SupervisedCheck
from pllm.runtime._fss_resource_policy import trained_resource_policy
from pllm.runtime.benchmark_resources import ExecutionResourceScope


def _require_trained_admission(resources, admitted_policy, work_deadline):
    policy = trained_resource_policy()
    if (type(admitted_policy) is not BenchmarkResourcePolicy
            or admitted_policy.launch_available_bytes < policy.launch_available_bytes
            or admitted_policy.ongoing_available_bytes < policy.ongoing_available_bytes
            or admitted_policy != replace(
                policy, launch_available_bytes=admitted_policy.launch_available_bytes,
                ongoing_available_bytes=admitted_policy.ongoing_available_bytes,
            )
            or type(resources) is not ExecutionResourceScope or resources.policy != admitted_policy
            or not resources.monitor_started or resources.state != "ACTIVE"):
        raise ValueError("trained Q54 K4 comparison requires active trained resource admission")
    command_deadline = resources.command_deadline
    if (type(work_deadline) not in (int, float) or type(command_deadline) not in (int, float)
            or not isfinite(work_deadline) or not isfinite(command_deadline)
            or work_deadline >= command_deadline):
        raise ValueError("trained Q54 K4 comparison requires a work deadline within supervision")


def _prepare_trained_k4_comparison(
    checkpoint, *, expected_source_sha256=None, resources=None, admitted_policy=None, work_deadline=None,
):
    """Return a private offline comparison and the existing aggregate clear report.

    The caller owns admission and publication under the shared supervisor.
    Supply the approved policy and an independently pinned layer-0 operand
    digest before any checkpoint I/O. A revision directory alone is not
    content authentication. The returned comparison has no launch admission.
    """
    _require_trained_admission(resources, admitted_policy, work_deadline)
    if not source._is_sha256(expected_source_sha256) or expected_source_sha256 == upstream._GENERATED_OPERAND:
        raise ValueError("trained Q54 K4 comparison requires an independent trained source digest")
    if (not isinstance(checkpoint, Path) or not checkpoint.is_absolute() or ".." in checkpoint.parts
            or checkpoint.name != continuation.CHECKPOINT_REVISION):
        raise ValueError("trained Q54 K4 comparison requires the absolute pinned local snapshot")
    if (continuation.CHECKPOINT_TOKENS != observer.TOKENS
            or tuple((prefix, rows) for rows, prefix in continuation.TWO_DECODE_SHAPES) != observer.PHASES):
        raise ValueError("trained Q54 K4 checkpoint token or phase binding differs")

    def check_work():
        resources.remaining(work_deadline)
        resources.check(deadline=work_deadline)

    check_work()
    resources.observe(launch=True, _deadline=work_deadline)
    check_work()
    # The bounded reader calls this check during I/O, including descriptor
    # identity verification. Use the same deadline during clear replay.
    staged = continuation._trained_weights(checkpoint, SimpleNamespace(check=check_work))
    check_work()
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES, expected_source_sha256)
    skip = staged[0][:, :upstream.WIDTH].copy(order="C")
    request, report = comparison._prepare_k4_comparison(staged, binding, skip, check_work=check_work)
    report = observer._delayed_report(report, semantic=True)
    if (report["status"] != observer.DELAYED_PASS or type(request) is not comparison.SixRowComparison
            or request.binding[0] != expected_source_sha256 or request._delayed_role_quote() is not None):
        raise ValueError("trained Q54 K4 comparison requires a checked offline result")
    check_work()
    return request, report


def trained_k4_clear_checks(checkpoint: Path | None = None, *, expected_source_sha256: str | None = None):
    """Build the local offline check. Keep private inputs out of the public spec."""
    policy = trained_resource_policy()
    quote = trained_k4_clear_quote()
    if quote["estimated_peak_rss_with_margin_bytes"] > policy.aggregate_rss_bytes:
        raise ValueError("trained K4 clear replay exceeds the sampled RSS budget")

    def measure(resources, work_deadline):
        request, report = _prepare_trained_k4_comparison(
            checkpoint, expected_source_sha256=expected_source_sha256,
            resources=resources, admitted_policy=policy, work_deadline=work_deadline,
        )
        # Retire the one-use private references before publishing aggregates.
        request._take_pending()
        return report

    return BenchmarkChecks(
        (SupervisedCheck("trained-k4-clear", measure, quote),), policy, minimum_scratch_disk_bytes=0,
    )


def local_clear_checks():
    """CLI factory: dry runs need neither the snapshot nor the operand pin."""
    snapshot = os.environ.get("PLLM_K4_SNAPSHOT")
    return trained_k4_clear_checks(
        Path(snapshot) if snapshot else None,
        expected_source_sha256=os.environ.get("PLLM_K4_SOURCE_SHA256"),
    )
