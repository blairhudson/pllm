"""Supervised local checkpoint replay and serial K4 PRE64 comparison."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import blake2b, sha256
from math import isfinite
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_comparison as comparison
from examples.benchmarks import openfhe_six_row_observer as observer
from examples.benchmarks.openfhe_trained_admission import trained_k4_admission_quote, trained_k4_clear_quote
from pllm._benchmark_contract import BenchmarkResourcePolicy
from pllm.metrics import BenchmarkChecks, SupervisedCheck
from pllm.runtime._fss_resource_policy import trained_resource_policy
from pllm.runtime.benchmark_resources import ExecutionResourceScope, supervise_benchmark


# Independently retained docs/evidence/orthogonal-frontier-qwen25-source-lock.json.
_CHECKPOINT_PINS = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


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


def _checkpoint_work(checkpoint, resources, admitted_policy, work_deadline):
    _require_trained_admission(resources, admitted_policy, work_deadline)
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
    return check_work


def verified_k4_operand_pin(checkpoint: Path) -> str:
    """Independent source preparation. Release the private pin only after retirement."""
    policy = trained_resource_policy()
    quote = trained_k4_clear_quote()["phases"]["checkpoint"]
    if quote["estimated_peak_rss_with_margin_bytes"] > policy.aggregate_rss_bytes:
        raise ValueError("trained K4 source verification exceeds the sampled RSS budget")
    deadline = monotonic() + 600

    def measure(resources):
        check = _checkpoint_work(checkpoint, resources, policy, resources.work_deadline(deadline))
        staged = continuation._trained_weights(checkpoint, SimpleNamespace(check=check),
                                               checkpoint_pins=_CHECKPOINT_PINS)
        check()
        pin = source.descriptor_operand_digest(staged)
        if pin == upstream._GENERATED_OPERAND:
            raise ValueError("expected trained K4 operands")
        check()
        return {"pin": pin}

    return supervise_benchmark(measure, policy, quote=quote, deadline=deadline)["pin"]


def _prepare_trained_k4_comparison(
    checkpoint, *, expected_source_sha256=None, resources=None, admitted_policy=None, work_deadline=None,
    trained_launch=None,
):
    """Bind one supervised comparison to an independently prepared operand pin."""
    if not source._is_sha256(expected_source_sha256) or expected_source_sha256 == upstream._GENERATED_OPERAND:
        raise ValueError("trained Q54 K4 comparison requires an independent trained source digest")
    check_work = _checkpoint_work(checkpoint, resources, admitted_policy, work_deadline)
    # The bounded reader calls this check during I/O, including descriptor
    # identity verification. Use the same deadline during clear replay.
    pins = {} if trained_launch is None else {"checkpoint_pins": _CHECKPOINT_PINS}
    staged = continuation._trained_weights(checkpoint, SimpleNamespace(check=check_work), **pins)
    check_work()
    binding = source.FixedTailSource(observer.TOKENS, observer.POSITIONS, observer.PHASES, expected_source_sha256)
    skip = staged[0][:, :upstream.WIDTH].copy(order="C")
    options = {} if trained_launch is None else {"trained_launch": trained_launch}
    request, report = comparison._prepare_k4_comparison(staged, binding, skip, check_work=check_work, **options)
    report = observer._delayed_report(report, semantic=True)
    if (report["status"] != observer.DELAYED_PASS or type(request) is not comparison.SixRowComparison
            or request.binding[0] != expected_source_sha256
            or request._launch_admission != (None if trained_launch is None else (trained_launch, None))):
        raise ValueError("trained Q54 K4 comparison requires a checked offline result")
    check_work()
    return request, report


@contextmanager
def _private_plan(scratch_fd, resources):
    """Unlink before writing any payload; only the read end survives preparation."""
    name = "k4-" + os.urandom(16).hex()
    writer = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=scratch_fd)
    with roles._q54_fd_lease(writer, resources) as close_writer:
        try:
            reader = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=scratch_fd)
        except BaseException:
            os.unlink(name, dir_fd=scratch_fd)
            raise
        with roles._q54_fd_lease(reader, resources):
            os.unlink(name, dir_fd=scratch_fd)
            if not os.path.samestat(os.fstat(writer), os.fstat(reader)) or os.fstat(reader).st_nlink:
                raise ValueError("trained K4 requires a private provider plan")
            yield writer, close_writer, reader


def _run_trained_k4_comparison(checkpoint, probe, scratch_path, *, expected_source_sha256):
    """Local, serial measurement. Only aggregate results leave supervision."""
    policy = trained_resource_policy()
    quote = {}
    started = monotonic()
    deadline = started + 600

    def measure(resources):
        work = resources.child_work_deadline(deadline)

        def check():
            resources.remaining(work)
            resources.check(deadline=work)

        _require_trained_admission(resources, policy, work)
        check()
        # Price the pinned generated geometry, then retire it before checkpoint I/O.
        quote.update(trained_k4_admission_quote(upstream._checked_generated_candidate(
            *upstream._generated_composition_operands(), rms_rescale=4, check_work=check,
        )))
        if quote["estimated_peak_rss_with_margin_bytes"] > policy.aggregate_rss_bytes:
            raise ValueError("trained K4 comparison exceeds the sampled RSS budget")
        if quote["admission_eligible"] is not True:
            raise ValueError("trained K4 planning estimate cannot authorize native execution")
        scratch = quote["scratch"]
        floor = scratch["minimum_free_bytes_after_staging"]
        with roles._generated_q54_scratch(scratch_path, resources) as fd:
            upstream._require_empty_q54_scratch(fd, "trained K4")
            roles._check_generated_q54_disk(fd, scratch["minimum_free_bytes_before_staging_same_filesystem"])
            with _private_plan(fd, resources) as (writer, close_writer, plan):
                plan_pin = binding = record = None

                def stage(provider, fixture, operand, clear):
                    nonlocal plan_pin, binding, record
                    if (plan_pin is not None or operand != expected_source_sha256
                            or len(provider) != scratch["provider_plan_limit_bytes"]
                            or len(fixture) != scratch["client_fixture_limit_bytes"]):
                        raise ValueError("trained K4 split differs from admission")
                    plan_pin = len(provider), sha256(provider).hexdigest(), blake2b(provider, digest_size=32).hexdigest()
                    binding = operand, clear, sha256(fixture).hexdigest()
                    record = (bytes.fromhex(operand + plan_pin[2]) + blake2b(fixture, digest_size=32).digest()
                              + os.urandom(32))
                    payload = memoryview(provider)
                    while payload:
                        check()
                        count = os.write(writer, payload[:roles._Q54_IO_CHUNK])
                        if count <= 0:
                            raise OSError("trained K4 provider write made no progress")
                        payload = payload[count:]
                    close_writer()

                request, clear_report = _prepare_trained_k4_comparison(
                    checkpoint, expected_source_sha256=expected_source_sha256, resources=resources,
                    admitted_policy=policy, work_deadline=work, trained_launch=stage,
                )
                with request._delayed_launch(request.fixture, k4=True, trained=stage) as identity:
                    if binding != request.binding:
                        raise ValueError("trained K4 launch binding differs")
                    resources.observe(launch=True, _deadline=work)
                    upstream._require_empty_q54_scratch(fd, "trained K4")
                    role_start = monotonic()
                    mode = roles._TRAINED_Q54_K4_PRE64_MODE
                    staged = roles._measure_q54_roles(
                        probe, request.fixture, plan, fd, plan_pin, floor, resources, work,
                        mode=mode, launch_record=record,
                    )
                    upstream._require_empty_q54_scratch(fd, "trained K4")
                    roles._check_generated_q54_disk(fd, floor)
                    size = roles._q54_result_layout(mode)[1]
                    if len(staged) != size + 1:
                        raise ValueError("invalid staged trained K4 result size")
                    result = roles._Q54DelayedResult(identity, bytes(memoryview(staged)[:size]))
                    del staged
        check()
        report = request._assess_delayed_result(result)
        check()
        return dict(report, clear_replay=clear_report, evaluator_threads=1, transport="local",
                    preparation_seconds=role_start - started, elapsed_seconds=monotonic() - role_start)

    return supervise_benchmark(measure, policy, quote=quote, deadline=deadline)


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


if __name__ == "__main__":
    print(verified_k4_operand_pin(Path(os.environ["PLLM_K4_SNAPSHOT"])))
