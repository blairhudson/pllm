"""Pinned literal Qwen qualification; use the installed wheel and local cache."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_private_feedback_launcher_refuses_before_snapshot_or_child(tmp_path, monkeypatch):
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.metrics import benchmark_runner
    from pllm.runtime import fss_benchmark_audit

    class LaunchRefused(Exception):
        pass

    def refuse(*, launch):
        assert launch is True
        raise LaunchRefused

    def unexpected_snapshot():
        pytest.fail("snapshot accessed before the launch policy")

    def suite_runner(suite, *, output, _private_setup):
        assert suite.sampling.resource_policy == fss_benchmark_audit.estimated_continuation_resource_policy()
        assert suite.sampling.processes == suite.sampling.repetitions == 1
        assert suite.sampling.warmups == 0
        assert suite.cases[0].target.to_spec()["parameters"]["local_dispatch"] is True
        return _private_setup(SimpleNamespace(scope=SimpleNamespace(observe=refuse)))

    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot", unexpected_snapshot)
    monkeypatch.setattr(benchmark_runner, "benchmark_suite", suite_runner)
    output = tmp_path / "report.json"
    with pytest.raises(LaunchRefused):
        benchmark_private_feedback(timeout=5400, output=output)
    assert not output.exists()


def test_checked_energy_factory_requires_exact_topology_and_unqualified_launch_refuses(tmp_path, monkeypatch):
    from examples.papers.fusefss_qwen_minimal import (
        benchmark_private_feedback, qwen_checked_energy_tensor_private_feedback,
        qwen_checked_tensor_private_feedback,
    )
    from pllm.configuration import ConfigurationError
    from pllm.metrics import benchmark_runner
    from pllm.protocols import FuseFssSourceDecoder
    from pllm.runtime import fss_benchmark_audit as audit
    from pllm.runtime.client import ProtocolError

    candidate = qwen_checked_energy_tensor_private_feedback()
    legacy = qwen_checked_tensor_private_feedback()
    assert audit.is_pinned_continuation(candidate) and audit.is_pinned_continuation(legacy)
    assert candidate.pipeline.model == legacy.pipeline.model and candidate.budget == legacy.budget
    assert candidate.configuration_digest() != legacy.configuration_digest()
    assert legacy.pipeline.components["linear"].params["numeric_profile"] == audit.CHECKED_RANGES
    with pytest.raises(ConfigurationError, match="requires decoder/batch-v1/tensor-v1"):
        FuseFssSourceDecoder(numeric_profile=audit.CHECKED_ENERGY, capacity="decoder",
                             material_delivery="batch-v1")

    observed = []

    def run(suite, *, output, _private_setup):
        assert suite.sampling.resource_policy == audit.trained_resource_policy()
        return _private_setup(SimpleNamespace(
            scope=SimpleNamespace(observe=lambda *, launch: observed.append(launch))))

    monkeypatch.setattr(audit, "pinned_snapshot", lambda: pytest.fail("unqualified checkpoint lookup"))
    monkeypatch.setattr(benchmark_runner, "benchmark_suite", run)
    output = tmp_path / "report.json"
    with pytest.raises(ProtocolError, match="lacks independent program, tape and price qualification"):
        benchmark_private_feedback(timeout=5400, output=output, checked_energy=True)
    assert observed == [True] and not output.exists()


def test_checked_energy_exact_audit_checks_three_program_pins_and_both_tapes(monkeypatch):
    import json

    from pllm.runtime import fss_benchmark_audit as audit
    from pllm.runtime.client import ProtocolError

    pins = audit._ProgramPins(source="11" * 32, program="22" * 32, tape_records=(19, 19))
    monkeypatch.setattr(audit, "_CHECKED_ENERGY_PINS", pins)
    exact = audit.ExactContinuation((2, 0), numeric_profile=audit.CHECKED_ENERGY)
    manifest = dict(source=pins.source, program=pins.program, profile=audit.CHECKED_ENERGY)
    correct = json.dumps(manifest).encode()
    for offender in range(3):
        for field, value in (("program", "33" * 32), ("source", "33" * 32),
                             ("profile", audit.CHECKED_RANGES)):
            manifests = [correct] * 3
            manifests[offender] = json.dumps({**manifest, field: value}).encode()
            with pytest.raises(ProtocolError, match="program differs"):
                exact.require_manifests(manifests)
    source = SimpleNamespace(snapshot_pins=audit.SNAPSHOT_PINS,
                             contract={"numeric_profile": audit.CHECKED_ENERGY})
    good = SimpleNamespace(selected=(2, 0), tape_records=pins.tape_records)
    with pytest.raises(ProtocolError, match="acceptance failed"):
        exact.check(good, source, [9707], 2)
    exact.require_manifests([correct] * 3)
    for selected, records in (
        ((2, 1), pins.tape_records), ((1, 0), pins.tape_records),
        ((2, 0), (18, 19)), ((2, 0), (19, 18)), ((2, 0), audit.TAPE_RECORDS),
    ):
        with pytest.raises(ProtocolError, match="acceptance failed"):
            exact.check(SimpleNamespace(selected=selected, tape_records=records), source, [9707], 2)
        assert not exact.passed
    exact.check(good, source, [9707], 2)
    assert exact.passed


def test_checked_energy_oracle_checks_padded_rows_with_unbounded_integer_energy():
    from math import isqrt

    import numpy as np
    from examples.papers import fusefss_qwen_oracle as oracle

    ref = oracle.scalar_reference()
    width = 2
    gamma = np.full(width, oracle.ONE, dtype=np.int64)
    outside_legacy = isqrt((oracle.HALF - 2) // width) + 1
    rows = np.asarray([[outside_legacy, 0], [0, 0]], dtype=np.int64)
    assert oracle.rms(ref, rows, gamma, checked_energy=True)[0, 0] > 0
    with pytest.raises(oracle._RmsGuardError, match="checked-range"):
        oracle.rms(ref, rows, gamma)
    # This square would overflow an int64 accumulator; padded rows still count.
    rows[1, 0] = 1 << 48
    with pytest.raises(oracle._RmsGuardError, match="checked-energy"):
        oracle.rms(ref, rows, gamma, checked_energy=True)


@pytest.fixture
def host_readings(monkeypatch):
    from pllm.runtime import fss_benchmark_audit, host_swap

    page = 16384
    readings = SimpleNamespace(available=28 << 30, samples=[])

    def snapshot():
        available = readings.available
        readings.samples.append(available)
        return {
            "schema": "pllm.host_swap_observation.v1",
            "abi": host_swap.ABI, "counter_source": host_swap.COUNTER_SOURCE,
            "page_size_source": host_swap.PAGE_SOURCE, "free_source": host_swap.FREE_SOURCE,
            "available_estimate_source": fss_benchmark_audit.trained_resource_policy().availability_identity,
            "headroom_metric": "available_estimate_bytes", "page_bytes": page,
            "free_count_including_speculative": available // page, "inactive_count": 0,
            "speculative_count": 0, "free_bytes": available, "available_estimate_bytes": available,
            "physical_total_bytes": 32 << 30, "swap_used_bytes": 0,
            "swapout_pages": 0, "swapout_bytes": 0, "pageout_bytes_diagnostic": 0,
            "pressure": "normal",
        }

    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    return readings


def test_private_feedback_ordinary_policy_refuses_before_setup(tmp_path, monkeypatch, host_readings):
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.runtime import fss_benchmark_audit
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    available = host_readings.available = (5 << 30) - 16384

    def unexpected_snapshot():
        pytest.fail("pinned snapshot accessed despite ordinary launch refusal")

    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot", unexpected_snapshot)
    output = tmp_path / "report.json"
    with pytest.raises(ResourcePolicyViolation) as raised:
        benchmark_private_feedback(timeout=5400, output=output)
    assert isinstance(raised.value.__cause__, BenchmarkMemoryError)
    assert "phase=launch" in str(raised.value)
    assert f"available={available} bytes" in str(raised.value)
    assert f"required={5 << 30} bytes" in str(raised.value)
    assert host_readings.samples and not output.exists()


@pytest.mark.parametrize("failure", ["low", "unobservable", "wrong_volume"])
def test_oracle_disk_preflight_refuses_before_lookup(tmp_path, monkeypatch, host_readings, failure):
    import tempfile

    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.deployment import resources
    from pllm.deployment.network import NetworkError
    from pllm.runtime import fss_benchmark_audit
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path if failure != "wrong_volume" else tmp_path.parent))

    def disk_usage(directory):
        assert directory == tmp_path.resolve()
        if failure == "unobservable":
            raise OSError("fixture disk telemetry unavailable")
        return SimpleNamespace(total=100 << 30, free=(10 << 30) - 1)

    monkeypatch.setattr(resources.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot",
                        lambda: pytest.fail("source lookup before disk admission"))
    monkeypatch.setattr(ExecutionResourceScope, "launch",
                        lambda *a, **k: pytest.fail("oracle launch before disk admission"))
    output = tmp_path / "report.json"
    with pytest.raises(NetworkError, match=("DISK_CAPACITY_CHANGED" if failure == "low"
                                           else "DISK_OBSERVATION_UNAVAILABLE")):
        benchmark_private_feedback(timeout=5400, output=output)
    assert not output.exists()


@pytest.mark.parametrize(("failure", "diagnostic"), [
    ("exit", "exit 23"),
    ("signal", "exit -15"),
    ("oversized", "oversized result"),
    ("timeout", None),
])
def test_oracle_failure_joins_child_before_return(tmp_path, monkeypatch, host_readings,
                                                  failure, diagnostic):
    from contextlib import contextmanager
    import subprocess
    import sys
    import tempfile

    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.deployment import resources
    from pllm.metrics import benchmark_runner
    from pllm.runtime import fss_benchmark_audit
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    children = []
    leases = []
    launch = ExecutionResourceScope.launch
    communicate = ExecutionResourceScope.communicate

    def launch_fixture(scope, factory, argv, **kwargs):
        assert argv[-1].endswith("/fusefss_qwen_oracle.py")
        assert kwargs["stdout"] != subprocess.PIPE and kwargs["stderr"] == subprocess.DEVNULL
        code = {
            "exit": "import sys; print('private stdout'); sys.stderr.write('private stderr'); sys.exit(23)",
            "signal": "import os, signal; os.kill(os.getpid(), signal.SIGTERM)",
            "oversized": "print('private stdout' * 4097)",
            "timeout": "import time; time.sleep(60)",
        }[failure]
        child = launch(scope, factory, [sys.executable, "-I", "-c", code], **kwargs)
        children.append(child)
        return child

    def communicate_fixture(scope, child, body, **kwargs):
        assert kwargs["timeout"] == 120
        return communicate(scope, child, body, timeout=0.1 if failure == "timeout" else 120)

    reserve = resources.reserve_incremental_disk

    @contextmanager
    def hold(bound, *, directory, minimum_free_bytes):
        assert (bound, directory, minimum_free_bytes) == (8 << 30, tmp_path.resolve(), 2 << 30)
        with reserve(bound, directory=directory, minimum_free_bytes=minimum_free_bytes) as lease:
            leases.append(lease)
            try:
                yield lease
            finally:
                assert children[0].returncode is not None

    def pinned():
        assert len(leases) == 1 and not leases[0].closed
        return tmp_path

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(resources.shutil, "disk_usage",
                        lambda _: SimpleNamespace(total=100 << 30, free=10 << 30))
    monkeypatch.setattr(resources, "reserve_incremental_disk", hold)
    monkeypatch.setattr(fss_benchmark_audit, "pinned_snapshot", pinned)
    monkeypatch.setattr(ExecutionResourceScope, "launch", launch_fixture)
    monkeypatch.setattr(ExecutionResourceScope, "communicate", communicate_fixture)
    monkeypatch.setattr(benchmark_runner, "inspect_build", lambda *a, **k:
                        pytest.fail("worker build inspected after oracle failure"))
    output = tmp_path / "report.json"
    if failure == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            benchmark_private_feedback(timeout=5400, output=output)
    else:
        with pytest.raises(RuntimeError) as error:
            benchmark_private_feedback(timeout=5400, output=output)
        assert str(error.value) == f"pinned FuseFSS oracle failed ({diagnostic})"
    child, = children
    assert child.returncode is not None
    assert leases[0].closed
    assert not output.exists()


def test_oracle_phase_omits_private_exception_detail():
    from examples.papers.fusefss_qwen_oracle import oracle_phase

    with pytest.raises(SystemExit) as error:
        with oracle_phase(24):
            raise ValueError("private tensor detail")
    assert error.value.code == 24
    assert error.value.__suppress_context__


@pytest.mark.parametrize(("failure", "expected"), [
    ("missing", 32),
    ("wrong_dtype", 32),
    ("truncated", 33),
    ("nonfinite", 34),
    ("scalar_ring", 34),
    ("contract", 35),
    ("unexpected", 36),
])
def test_oracle_literal_diagnostics_are_fixed(failure, expected):
    import io

    from examples.papers import fusefss_qwen_oracle as oracle

    ref = oracle.scalar_reference()

    class GeneratedInput(io.BytesIO):
        def read(self, count):
            if failure == "truncated":
                return b""
            if failure == "contract":
                raise ValueError("private tensor detail")
            if failure == "unexpected":
                raise RuntimeError("private tensor detail")
            if failure == "scalar_ring":
                ref.checked(oracle.HALF)
            return b"\x80\x7f" * (count // 2)

    checkpoint = oracle.Checkpoint.__new__(oracle.Checkpoint)
    checkpoint.stream = GeneratedInput()
    checkpoint.data_offset = 0
    checkpoint.header = {} if failure == "missing" else {
        "model.embed_tokens.weight": {
            "shape": [oracle.VOCAB, oracle.WIDTH],
            "data_offsets": [0, 2 * oracle.VOCAB * oracle.WIDTH],
            "dtype": "F16" if failure == "wrong_dtype" else "BF16",
        },
    }
    with pytest.raises(SystemExit) as error:
        with oracle.oracle_phase(24):
            oracle.logits(ref, checkpoint, [oracle.INPUT], None, None)
    assert error.value.code == expected
    assert error.value.__suppress_context__
    assert str(error.value) == str(expected)


@pytest.mark.parametrize(("failure", "checked_energy"), [
    ("missing_policy", False), ("weakened_policy", False), ("mixed_suite", False),
    ("mismatch", False), ("timeout", False), ("late_policy", False),
    ("estimated_policy", False), ("success", False),
    pytest.param("late_holder", True, id="checked-energy-late-holder"),
    pytest.param("late_policy", True, id="checked-energy-late-policy"),
    pytest.param("success", True, id="checked-energy-success"),
])
def test_exact_report_publishes_only_after_final_resource_decision(
        failure, checked_energy, tmp_path, monkeypatch, host_readings):
    import json
    from dataclasses import replace
    from examples.papers.fusefss import (
        qwen_checked_energy_tensor_private_feedback, qwen_checked_tensor_private_feedback,
    )
    from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario
    from pllm.metrics import benchmark_runner as runner
    from pllm.runtime import fss_benchmark_audit as audit
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import (
        ExactContinuation, SNAPSHOT_PINS, TAPE_RECORDS,
        estimated_continuation_resource_policy, trained_resource_policy,
    )
    from pllm.runtime.fss_transport import FssResult

    factory = (qwen_checked_energy_tensor_private_feedback if checked_energy
               else qwen_checked_tensor_private_feedback)
    profile = audit.CHECKED_ENERGY if checked_energy else audit.CHECKED_RANGES
    records = TAPE_RECORDS
    if checked_energy:
        pins = audit._ProgramPins(source="11" * 32, program="22" * 32, tape_records=(19, 21))
        records = pins.tape_records
        monkeypatch.setattr(audit, "_CHECKED_ENERGY_PINS", pins)
    case = BenchmarkCase("literal", BenchmarkTarget.response(factory(),
        scenario=Scenario.cold(max_output_tokens=2), backend="native", local_dispatch=True))
    policy = None if failure == "missing_policy" else trained_resource_policy()
    if not checked_energy and failure in ("estimated_policy", "weakened_policy", "mixed_suite", "late_policy"):
        policy = estimated_continuation_resource_policy()
        host_readings.available = 6 << 30
    if failure == "weakened_policy":
        policy = replace(policy, allowed_swap_growth_bytes=16384)
    cases = (case, BenchmarkCase("other", BenchmarkTarget.runtime())) if failure == "mixed_suite" else (case,)
    suite = BenchmarkSuite(cases, sampling=Sampling(
        processes=1, repetitions=1, warmups=0, memory_bytes=8 << 30, resource_policy=policy))
    inputs = {case.name: {"prompt": {"kind": "token_ids", "ids": [9707]}, "fss_expected_ids": (17, 23)}}
    build = {"attributes": {"fixture": True}, "digest": runner.digest({"fixture": True})}
    monkeypatch.setattr(runner, "inspect_build", lambda *a, **k: build)
    output_dir = tmp_path
    if failure == "late_holder":
        output_dir = tmp_path / "output"
        output_dir.mkdir()
    output = output_dir / "report.json"
    publish = runner._ReportStage.publish
    published = []

    def publish_after_join(stage):
        assert stage.scope.finished and not stage.scope.thread.is_alive()
        result = publish(stage)
        published.append(True)
        return result

    def execute(case, sampling, private, salt, directory, *, _resources):
        assert failure not in ("missing_policy", "weakened_policy", "mixed_suite")
        assert not output.exists()
        if failure == "timeout":
            return {"status": "timeout", "failure_code": "timeout"}
        exact = ExactContinuation(private["fss_expected_ids"], numeric_profile=profile)
        if checked_energy:
            manifest = json.dumps(dict(source=pins.source, program=pins.program, profile=profile))
            exact.require_manifests([manifest] * 3)
        if failure == "late_holder":
            # Model the failed worker result after admission. The generated SDK
            # fault test, not this publication test, exercises the FINISH seam.
            assert not exact.passed
            return {
                "status": "failed",
                "failure_code": "target_execution_failed",
                "details": {"fss_late_holder_refusal": dict.fromkeys((
                    "collector_rejected_replacement", "client_preserved_parser_failure",
                    "channels_retired", "providers_retired", "no_sdk_result",
                ), True)},
            }
        selected = (17, 24) if failure == "mismatch" else (17, 23)
        try:
            exact.check(FssResult(selected, records), SimpleNamespace(
                snapshot_pins=SNAPSHOT_PINS, contract={"numeric_profile": profile}), (9707,), 2)
        except ProtocolError:
            return {"status": "failed", "failure_code": "worker_failed"}
        if failure == "late_policy":
            from pllm.runtime.benchmark_resources import ExecutionResourceScope
            finish = ExecutionResourceScope._finish

            def refuse(scope, **kwargs):
                host_readings.available = policy.ongoing_available_bytes - 16384
                return finish(scope, **kwargs)

            monkeypatch.setattr(ExecutionResourceScope, "_finish", refuse)
        return {
            "status": "completed",
            "samples": [{"index": 0, "kind": "measurement", "status": "completed",
                         "duration_seconds": 1, "artifact_digest": None}],
            "oracle": {"kind": "fss_exact_selection", "outcome": "passed", "checked_values": 2},
            "admission": {"admitted": True, "required_bytes": 1, "limit_bytes": 1,
                          "host_headroom_bytes": 1, "scope": "target_working_set", "reason": None},
            "comparison": {f"{kind}_digest": build["digest"] for kind in
                           ("source", "numeric", "privacy", "state", "workload", "output", "measurement")},
        }

    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(runner._ReportStage, "publish", publish_after_join)
    if failure in ("missing_policy", "weakened_policy", "mixed_suite"):
        with pytest.raises(ValueError, match="requires the pinned benchmark resource policy"):
            runner.benchmark_suite(suite, inputs=inputs, output=output)
    elif failure == "late_policy":
        from pllm.runtime.benchmark_memory import BenchmarkMemoryError

        with pytest.raises(RuntimeError, match="resource-controlled benchmark incomplete") as refused:
            runner.benchmark_suite(suite, inputs=inputs, output=output)
        assert isinstance(refused.value.__cause__, BenchmarkMemoryError)
        assert "available floor violated" in str(refused.value.__cause__)
    else:
        result = runner.benchmark_suite(suite, inputs=inputs, output=output)
        assert result.results[0].to_dict()["status"] == {
            "success": "completed", "mismatch": "failed", "timeout": "timeout",
            "estimated_policy": "completed", "late_holder": "failed",
        }[failure]
        if failure == "late_holder":
            fixture = (Path(__file__).resolve().parents[1]
                       / "crates/pllm-compiler/tests/fixtures/fss_decoder")
            monkeypatch.syspath_prepend(str(fixture))
            from late_holder import _require_qualified

            scratch = tmp_path / "scratch"
            scratch.mkdir()
            _require_qualified(result.to_dict(), output, scratch)
            for field, value in (("oracle", None), ("details", {}),
                                 ("failure_code", "worker_failed")):
                bad = result.to_dict()
                bad["results"][0]["execution"][field] = value
                with pytest.raises(ValueError, match="late-holder refusal unqualified"):
                    _require_qualified(bad, output, scratch)
    completed = failure in ("success", "estimated_policy")
    assert published == ([True] if completed else [])
    assert output.exists() is completed
    assert list(output_dir.iterdir()) == ([output] if completed else [])


def test_bf16_oracle_rounding_matches_scalar_contract():
    import numpy as np
    from examples.papers.fusefss_qwen_oracle import quantize_bf16, scalar_reference

    ref = scalar_reference()
    words = np.arange(1 << 16, dtype=np.uint16)
    exponent = (words >> 7) & 255
    words = words[exponent < 164]
    expected = [ref.ieee_q12("bf16", f"{word:04x}") for word in words]
    assert quantize_bf16(words.astype("<u2").tobytes()).tolist() == expected
    assert quantize_bf16(bytes.fromhex("00d2")).tolist() == [-(1 << 49)]
    for raw in ("0052", "01d2", "807f"):
        with pytest.raises(ValueError, match="invalid public Q12"):
            quantize_bf16(bytes.fromhex(raw))


@pytest.mark.parametrize(("gamma_word", "outside_guard", "expected"), [
    (0x7F80, False, 90),  # Nonfinite before normalization.
    (0x3F80, True, 91),   # Safe exact sparse sum, invalid native coordinate.
    (0x5000, False, 96),  # Valid BF16/Q12 gamma, invalid raw affine product.
])
def test_input_rms_distinguishes_public_quantization_guard_and_affine(
        gamma_word, outside_guard, expected):
    from math import isqrt

    import numpy as np
    from examples.papers import fusefss_qwen_oracle as oracle

    row = np.zeros((1, oracle.WIDTH), dtype=np.int64)
    bound = isqrt((oracle.HALF - 2) // oracle.WIDTH)
    row[0, 0] = bound + 1 if outside_guard else oracle.ONE

    class GeneratedRows:
        def rows(self, name, shape, start, stop):
            return row

        def vector(self, name, width):
            return oracle.quantize_bf16(np.full(width, gamma_word, dtype="<u2").tobytes())

    ref = oracle.scalar_reference()
    if outside_guard:
        scalar_row = row.tolist()
        assert sum(v * v for v in scalar_row[0]) + 1 < oracle.HALF
        assert ref.norm(scalar_row, [oracle.ONE] * oracle.WIDTH, [0] * oracle.WIDTH,
                        "rms", ref.Trace(), "rms")[0][0] > 0
    with pytest.raises(SystemExit) as error:
        oracle.logits(ref, GeneratedRows(), [oracle.INPUT], None, None)
    assert str(error.value) == str(expected)
    assert error.value.__suppress_context__


@pytest.mark.parametrize(("row", "expected"), [
    ([1 << 48, 1 << 48], 92),
    ([1 << 24, 1 << 24], 93),
])
def test_exact_scalar_rms_diagnostic_distinguishes_sum_and_square_checks(row, expected):
    from examples.papers import fusefss_qwen_oracle as oracle

    ref = oracle.scalar_reference()
    with pytest.raises(SystemExit) as error:
        with oracle._literal_stage(oracle._LiteralStage.INPUT_NORM, ref):
            # Bypass the earlier native guard solely to test scalar refusal mapping.
            ref.norm([row], [oracle.ONE] * 2, [0, 0], "rms", ref.Trace(), "rms")
    assert str(error.value) == str(expected)


def test_oracle_silu_checks_full_qwen_mlp_width():
    import numpy as np
    from examples.papers.fusefss_qwen_oracle import MLP, scalar_reference, silu_activation

    ref = scalar_reference()
    table = ref.load_tables()["silu"]
    columns = np.arange(MLP, dtype=np.int64)
    gate = np.stack((columns * 67 - 130_000, 80_000 - columns * 53))
    gate[0, 4094:4098] = [-65, -64, -1, 0]
    gate[1, -3:] = [63, 64, 65]
    with pytest.raises(ValueError, match="exact bounded integer required"):
        ref.activation(gate.tolist(), table, ref.Trace(), "silu")

    def scalar_silu(value):
        # Round magnitude away from zero for negative inputs before table lookup.
        index = (abs(value) + (63 if value < 0 else 0)) // 64
        return max(value, 0) - table[min(index, len(table) - 1)]

    actual = silu_activation(ref, gate, table)
    assert actual.dtype == np.int64
    assert actual.tolist() == [[scalar_silu(value) for value in row] for row in gate.tolist()]


def test_oracle_full_geometry_logits_on_generated_checkpoint(monkeypatch):
    import json
    import struct
    from math import isqrt

    import numpy as np
    from examples.papers import fusefss_qwen_oracle as oracle

    class GeneratedWeights:
        def __init__(self):
            self.entries = {}
            self.offsets = {}
            self.size = 0

        def add(self, name, shape, fill):
            begin = self.size
            self.size += 2 * int(np.prod(shape))
            self.entries[name] = {"shape": shape, "data_offsets": [begin, self.size], "dtype": "BF16"}
            self.offsets[begin] = (shape, fill)

        def finish(self):
            self.header = json.dumps(self.entries).encode()
            self.position = 0

        def seek(self, position):
            self.position = position

        def read(self, count):
            position = self.position
            self.position += count
            if position == 0:
                return struct.pack("<Q", len(self.header))
            if position == 8:
                return self.header
            offset = position - 8 - len(self.header)
            begin = max(start for start in self.offsets if start <= offset)
            shape, fill = self.offsets[begin]
            width = shape[1] if len(shape) == 2 else 1
            start, remainder = divmod(offset - begin, 2 * width)
            rows, tail = divmod(count, 2 * width)
            assert not remainder and not tail and start + rows <= shape[0]
            words = np.full((rows, width), fill, dtype="<u2")
            if begin == 0:
                for token, word in ((oracle.INPUT, 0x3F80), (17, 0xBF80), (oracle.VOCAB - 1, 0x3F80)):
                    if start <= token < start + rows:
                        words[token - start, 0] = word
            return words.tobytes()

    weights = GeneratedWeights()
    width, mlp, kv_width = 896, 4864, 128
    weights.add("model.embed_tokens.weight", (151936, width), 0)
    for layer in range(24):
        base = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights.add(base + norm + ".weight", (width,), 0x3F80)
        for name, outputs in (("q", width), ("k", kv_width), ("v", kv_width)):
            weights.add(base + f"self_attn.{name}_proj.weight", (outputs, width), 0)
            weights.add(base + f"self_attn.{name}_proj.bias", (outputs,), 0x3D80 if name == "v" else 0)
        weights.add(base + "self_attn.o_proj.weight", (width, width), 0)
        weights.add(base + "mlp.gate_proj.weight", (mlp, width), 0x3D80)
        weights.add(base + "mlp.up_proj.weight", (mlp, width), 0xBD80)
        weights.add(base + "mlp.down_proj.weight", (width, mlp), 0)
    weights.add("model.norm.weight", (width,), 0x3F80)
    weights.finish()
    checkpoint = oracle.Checkpoint(weights)
    ref = oracle.scalar_reference()
    tables = ref.load_tables()
    rope = oracle.rotary_tables(ref, 1_000_000, 2)
    softmax = ref.softmax
    masks = []

    def check_softmax(row, position, tables, trace, name):
        result = softmax(row, position, tables, trace, name)
        assert row == [0, 0]
        assert result[0] > 0
        assert (result[1] > 0) == (position == 1)
        masks.append(position)
        return result

    monkeypatch.setattr(ref, "softmax", check_softmax)
    for prefix, sign in (([oracle.INPUT], 1), ([oracle.INPUT, 17], -1)):
        actual = oracle.logits(ref, checkpoint, prefix, tables, rope)
        # All residual updates vanish. The chosen ±1 embedding has S=2^24+1,
        # so the frozen mantissa bucket is zero and inverse is floor(sqrt(896)*4096).
        value = sign * isqrt(width * 4096**2)
        expected = np.zeros(151936, dtype=np.int64)
        expected[[oracle.INPUT, 17, oracle.VOCAB - 1]] = [value, -value, value]
        np.testing.assert_array_equal(actual, expected)
        assert int(np.argmax(actual)) == prefix[-1]
        assert masks == [0, len(prefix) - 1] * (24 * 14)
        masks.clear()


def test_exact_continuation_private_inputs_survive_owned_prompt_preflight():
    from examples.papers.fusefss import qwen_checked_tensor_private_feedback
    from pllm.metrics import BenchmarkTarget, Scenario
    from pllm.runtime.response_execution import preflight_response_inputs

    target = BenchmarkTarget.response(qwen_checked_tensor_private_feedback(),
        scenario=Scenario.cold(max_output_tokens=2), backend="native", local_dispatch=True)
    parameters = target.to_spec()["parameters"]
    supplied = [17, 19]
    owned = preflight_response_inputs(parameters, {
        "prompt": {"kind": "token_ids", "ids": [9707]}, "fss_expected_ids": supplied})
    supplied[:] = [20, 21]
    assert owned["fss_expected_ids"] == (17, 19)
    assert preflight_response_inputs(parameters, owned)["fss_expected_ids"] == (17, 19)
    with pytest.raises(ValueError, match="invalid exact FuseFSS benchmark IDs"):
        preflight_response_inputs(parameters, {**owned, "fss_expected_ids": [17, False]})


@pytest.mark.parametrize(("mismatch", "checked_energy"), [
    (None, False), ("peak", False), ("margin", False), ("pins", False),
    pytest.param(None, True, id="checked-energy-late-holder"),
])
def test_priced_response_checks_quote_and_passes_same_cutoff_to_client_transport(
        tmp_path, monkeypatch, mismatch, checked_energy):
    import json
    import time

    from examples.papers.fusefss import (
        qwen_checked_energy_tensor_private_feedback, qwen_checked_tensor_private_feedback,
    )
    from pllm.metrics import BenchmarkTarget, Sampling, Scenario
    from pllm._benchmark_contract import TargetUnavailable
    from pllm.runtime import benchmark_cli, benchmark_memory, fss_transport, response_execution
    from pllm.runtime import fss_benchmark_audit as audit
    from pllm.runtime.benchmark_response_target import execute_response
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import (
        SNAPSHOT_PINS, active_exact_check, estimated_continuation_resource_policy,
    )
    from pllm.runtime.fss_client import FssClient

    factory = (qwen_checked_energy_tensor_private_feedback if checked_energy
               else qwen_checked_tensor_private_feedback)
    policy = audit.trained_resource_policy() if checked_energy else estimated_continuation_resource_policy()
    if checked_energy:
        pins = audit._ProgramPins(source="11" * 32, program="22" * 32, tape_records=(19, 21))
        monkeypatch.setattr(audit, "_CHECKED_ENERGY_PINS", pins)
    target = BenchmarkTarget.response(factory(),
        scenario=Scenario.cold(max_output_tokens=2), backend="native", local_dispatch=True)
    measurement = SimpleNamespace(
        sampling=Sampling(processes=1, repetitions=1, warmups=0, memory_bytes=8 << 30,
                          timeout_seconds=60, resource_policy=policy),
        inputs={"prompt": {"kind": "token_ids", "ids": [9707]}, "fss_expected_ids": [17, 23]},
        directory=tmp_path, salt="fixture", details={}, admit=lambda _: None,
        run=lambda execute: [execute(None)],
    )
    cutoff = time.monotonic() + 30
    monkeypatch.setenv("_PLLM_BENCHMARK_WORK_DEADLINE", str(cutoff))
    monkeypatch.setattr(response_execution, "preflight_token_source", lambda *a, **k: None)
    quote = {
        "admitted": True,
        "estimate": {"allocation_slack_percent": 25, "fss_admission": {"source_pins": SNAPSHOT_PINS}},
        "candidates": {"native": {"required_host_bytes": 4_107_871_120, "safety_margin_bytes": 821_574_224}},
    }
    if mismatch == "peak":
        quote["candidates"]["native"]["required_host_bytes"] = 5 << 30
    elif mismatch == "margin":
        quote["candidates"]["native"]["safety_margin_bytes"] = (1 << 30) + 1
    elif mismatch == "pins":
        quote["estimate"]["fss_admission"]["source_pins"] = {}
    monkeypatch.setattr(benchmark_memory, "execution_memory_admission", lambda *a, **k: quote)
    client = SimpleNamespace(role_connections={}, timeout=60, _declaration=None)
    source = SimpleNamespace(snapshot_pins=SNAPSHOT_PINS, contract={
        "numeric_profile": audit.CHECKED_ENERGY if checked_energy else audit.CHECKED_RANGES,
    })
    admitted = []
    primary = (ProtocolError("fixture rejected late worker_b receipt") if checked_energy
               else ProtocolError("fixture expired before disclosure", 499))

    def transport(experiment, source, ids, count, connections, timeout, attempt, **options):
        assert (ids, count, timeout) == ((9707,), 2, 60)
        if checked_energy:
            verify = options.pop("admitted_manifests")
            manifests = [json.dumps(dict(source=pins.source, program=pins.program,
                                         profile=audit.CHECKED_ENERGY)).encode()] * 3
            verify(manifests)
            admitted.append(active_exact_check.get())
        assert set(options) == {"work_deadline", "completed_program"}
        assert options["work_deadline"] == cutoff
        raise primary

    def loopback(**options):
        assert mismatch is None
        assert options["_work_deadline"] == cutoff
        return FssClient._execute(client, source, (9707,), 2, lambda: False)

    monkeypatch.setattr(benchmark_cli, "run_loopback_benchmark", loopback)
    monkeypatch.setattr(fss_transport, "execute_request", transport)
    if mismatch is not None:
        with pytest.raises(TargetUnavailable, match="fss_continuation_quote_exceeds_policy"):
            execute_response(target.to_spec()["parameters"], measurement)
        assert active_exact_check.get() is None
        return
    with pytest.raises(ProtocolError) as rejected:
        execute_response(target.to_spec()["parameters"], measurement)
    assert rejected.value is primary
    assert active_exact_check.get() is None
    assert "fss_exact_continuation" not in measurement.details
    assert client._completed_program is None
    if checked_energy:
        exact, = admitted
        assert not exact.passed


@pytest.mark.parametrize("selected,records", [
    ((2, 4), (10_986_674, 10_986_674)),
    ((1, 4), (10_986_674, 10_986_674)),
    ((1, 2), (10_986_674, 10_986_673)),
])
def test_exact_continuation_rejects_either_selection_or_incomplete_tape(selected, records):
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import ExactContinuation, SNAPSHOT_PINS
    from pllm.runtime.fss_transport import FssResult

    exact = ExactContinuation((1, 2))
    source = SimpleNamespace(snapshot_pins=SNAPSHOT_PINS.copy())
    with pytest.raises(ProtocolError, match="acceptance failed"):
        exact.check(FssResult(selected, records), source, (9707,), 2)
    assert not exact.passed


def test_exact_continuation_requires_both_holders_retired():
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.fss_benchmark_audit import ExactContinuation, SNAPSHOT_PINS, TAPE_RECORDS
    from pllm.runtime.fss_transport import FssResult

    exact = ExactContinuation((1, 2))
    source = SimpleNamespace(snapshot_pins=SNAPSHOT_PINS.copy())
    exact.check(FssResult((1, 2), TAPE_RECORDS), source, (9707,), 2)
    owners = [{"roles": [role], "state": "retired"} for role in ("dealer", "worker_a", "worker_b")]
    report = {
        "owned_provider_retirement": {
            "owners": owners, "observation_complete": True, "topology_close_outcome": "completed",
        },
        "runtime_contract": {
            "completed_program_geometry": {"input_tokens": 1, "output_tokens": 2}, "kv_reuse": False,
        },
    }
    exact.require_retirement(report)
    owners[-1]["state"] = "unknown"
    with pytest.raises(ProtocolError, match="retirement failed"):
        exact.require_retirement(report)


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_FSS_QWEN_PRIVATE_FEEDBACK") != "1",
                    reason="opt in to full installed-wheel pinned FuseFSS 1+2")
def test_pinned_qwen_private_feedback():
    import pllm
    from examples.papers.fusefss_qwen_minimal import benchmark_private_feedback
    from pllm.metrics import BenchmarkRun

    root = Path(__file__).resolve().parents[1]
    assert not Path(pllm.__file__).resolve().is_relative_to(root / "python")
    output = Path(os.environ["PLLM_FSS_QWEN_REPORT"])
    assert output.parent.is_dir() and not output.exists()
    run = benchmark_private_feedback(timeout=5400, output=output)
    assert BenchmarkRun.load(output).digest == run.digest
    document = run.to_dict()
    assert document["complete"]
    row, = document["results"]
    assert row["status"] == "completed"
    assert row["oracle"] == {"kind": "fss_exact_selection", "outcome": "passed", "checked_values": 2}
    assert row["details"]["fss_exact_continuation"] == {
        "tape_records_consumed": {"worker_a": 10_986_674, "worker_b": 10_986_674},
        "selection_prefix_rows": [1, 2],
        "retired_roles": ["dealer", "worker_a", "worker_b"],
    }
