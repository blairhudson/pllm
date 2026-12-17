"""Supervised local checkpoint replay and serial K4 PRE64 comparison."""

from contextlib import contextmanager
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
from examples.benchmarks.openfhe_trained_admission import (
    trained_k4_admission_quote, trained_k4_clear_quote, trained_k4_pin_quote, trained_k4_serial_prequote,
)
from pllm._benchmark_contract import BenchmarkResourcePolicy
from pllm.metrics import BenchmarkChecks, SupervisedCheck
from pllm.runtime.benchmark_resources import ExecutionResourceScope, supervise_benchmark


# Independently retained docs/evidence/orthogonal-frontier-qwen25-source-lock.json.
_CHECKPOINT_PINS = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


def _priced_policy(quote):
    policy = continuation.ckks_resource_policy(quote)
    if quote["estimated_peak_rss_with_margin_bytes"] > policy.aggregate_rss_bytes:
        raise ValueError("trained K4 estimate exceeds the sampled RSS budget")
    return policy


def _require_trained_admission(resources, admitted_policy, work_deadline, quote):
    if (type(admitted_policy) is not BenchmarkResourcePolicy
            or admitted_policy != _priced_policy(quote)
            or type(resources) is not ExecutionResourceScope or resources.policy != admitted_policy
            or not resources.monitor_started or resources.state != "ACTIVE"):
        raise ValueError("trained Q54 K4 comparison requires active trained resource admission")
    command_deadline = resources.command_deadline
    if (type(work_deadline) not in (int, float) or type(command_deadline) not in (int, float)
            or not isfinite(work_deadline) or not isfinite(command_deadline)
            or work_deadline >= command_deadline):
        raise ValueError("trained Q54 K4 comparison requires a work deadline within supervision")


def _checkpoint_work(checkpoint, resources, admitted_policy, work_deadline, quote):
    _require_trained_admission(resources, admitted_policy, work_deadline, quote)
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
    quote = trained_k4_pin_quote()
    policy = _priced_policy(quote)
    deadline = monotonic() + 600

    def measure(resources):
        check = _checkpoint_work(checkpoint, resources, policy, resources.work_deadline(deadline), quote)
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
    quote = trained_k4_clear_quote() if trained_launch is None else trained_k4_serial_prequote()
    check_work = _checkpoint_work(checkpoint, resources, admitted_policy, work_deadline, quote)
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


def _serial_qualification_quote(plan, control):
    """Use the parent's supervised local control for one qualification run."""
    if control is None:
        raise ValueError("trained K4 planning estimate cannot authorize native execution")
    memory = upstream._k4_delayed_memory_prequote(wan=False)
    admission = control["admission_estimate"]
    pins = admission["pins"]
    samples = control["resource_policy"]
    peak = samples["sampled_peak_aggregate_rss_bytes"]
    if (plan["wan"] is not False or plan["evaluator_threads"] != 1
            or "wan_emulation" in control
            or any(type(report.get("evaluator_threads")) is not int or report["evaluator_threads"] != 1
                   for report in (control, admission))
            or pins["clear_sha256"] != upstream._RESCALED_RMS_CLEAR_PLAN
            or pins["operand_sha256"] != upstream._GENERATED_OPERAND
            or tuple(pins["provider"]) != upstream._RESCALED_RMS_PROVIDER_PIN
            or tuple(pins["fixture"]) != upstream._CLIENT_PIN
            or admission["memory"] != memory or control["resource_quote"] != memory
            or samples["policy"] != continuation.ckks_resource_policy(memory).to_spec()
            or samples["first_failure"] is not None or samples["cleanup_errors"]
            or samples["minimum_available_bytes"] < memory["host_reserve_bytes"]
            or samples["maximum_swap_used_growth_bytes"] != 0 or samples["maximum_swapout_growth_bytes"] != 0):
        raise ValueError("trained K4 requires a clean supervised local serial K4 control")
    terminals = control["decoded_terminals"]
    residuals = control["decoded_residuals"]
    if (control["comparison_pass"] is not True or control["terminal_numeric_pass"] is not True
            or control["residual_below_0_001"] is not True
            or tuple(row["position"] for row in residuals) != observer.POSITIONS
            or any(not 0 <= row["l2_upper"] < float(observer.RADIUS) for row in residuals)
            or tuple((t["rows"], t["prefix"]) for t in terminals) != continuation.TWO_DECODE_SHAPES
            or any(t["numeric_pass"] is not True or t["checked_terminal_slots"] != 2 * upstream.SLOTS
                   for t in terminals)):
        raise ValueError("trained K4 requires a passing generated comparison")
    # Keep the full trained payload and margin above the measured control.
    # A larger basis needs a new prequote, not an in-place budget increase.
    if type(peak) is not int or not 0 < peak <= plan["phases"]["live_through_assessment"]["rss_basis_bytes"]:
        raise ValueError("trained K4 requires a qualified serial generated peak within the RSS basis")
    return dict(plan, scope="trained layer-0 K4 PRE64 4/1/1 local serial qualification",
                approved_generated_peak_bytes=peak)


def _run_trained_k4_comparison(checkpoint, probe, scratch_path, *, expected_source_sha256,
                               generated_control=None):
    """One parent-released local measurement. Only aggregates leave supervision."""
    prequote = trained_k4_serial_prequote()
    policy = _priced_policy(prequote)
    quote = {}
    started = monotonic()
    deadline = started + 2700

    def measure(resources):
        work = resources.child_work_deadline(deadline)

        def check():
            resources.remaining(work)
            resources.check(deadline=work)

        _require_trained_admission(resources, policy, work, prequote)
        check()
        # Price the pinned generated geometry, then retire it before checkpoint I/O.
        plan_quote = trained_k4_admission_quote(upstream._checked_generated_candidate(
            *upstream._generated_composition_operands(), rms_rescale=4, check_work=check,
        ))
        if any(plan_quote[key] != value for key, value in prequote.items()):
            raise ValueError("trained K4 comparison differs from the serial prequote")
        quote.update(_serial_qualification_quote(plan_quote, generated_control))
        scratch = quote["scratch"]
        floor = scratch["minimum_free_bytes_after_staging"]
        with roles._generated_q54_scratch(scratch_path, resources) as fd:
            upstream._require_empty_q54_scratch(fd, "trained K4")
            roles._check_generated_q54_disk(fd, scratch["minimum_free_bytes_before_staging_same_filesystem"])
            with _private_plan(fd, resources) as (writer, close_writer, plan):
                plan_pin = binding = record = post_gamma = None

                def stage(provider, fixture, operand, clear, gamma):
                    nonlocal plan_pin, binding, record, post_gamma
                    if (plan_pin is not None or operand != expected_source_sha256
                            or len(provider) != scratch["provider_plan_limit_bytes"]
                            or len(fixture) != scratch["client_fixture_limit_bytes"]):
                        raise ValueError("trained K4 split differs from admission")
                    post_gamma = gamma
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
        report = request._assess_delayed_result(result, post_gamma=post_gamma)
        check()
        return dict(report, clear_replay=clear_report, evaluator_threads=1, transport="local",
                    preparation_seconds=role_start - started, elapsed_seconds=monotonic() - role_start)

    return supervise_benchmark(measure, policy, quote=quote, deadline=deadline)


def trained_k4_clear_checks(checkpoint: Path | None = None, *, expected_source_sha256: str | None = None):
    """Build the local offline check. Keep private inputs out of the public spec."""
    quote = trained_k4_clear_quote()
    policy = _priced_policy(quote)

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
