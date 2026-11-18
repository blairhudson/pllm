"""Definitions only until integration/fresh wheel; stubs test validation only.

Top-level imports already load SDK modules. Frontend guards prove no additional
frontend SDK/HE/model imports during guarded loading and CLI calls, not whole
test-module SDK inertness or transitive backend absence. Stubs do not qualify
native correctness, SDK execution or HE execution.
"""
import builtins
import importlib
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from pllm import Model, Pipeline, _native
from pllm.configuration import ComponentRef, ConfigurationError
from pllm.metrics import benchmark_operator, replay_operator_benchmark
from pllm.metrics.field_float_linear import (
    _FieldFloatLinearBenchmark, _METADATA_BOUND, _NUMERIC, _SDK_DIGEST_SOURCES,
    _bf16, _decode_result, _fp8, _oracle, _reply_bits, _rne,
)


def component(mode="fp8"):
    # Intentionally not skipped when missing: integration is a required gate.
    from pllm.operators import FieldFloatLinear
    return FieldFloatLinear(mode=mode)


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_native_exact_lengths_oracle_and_deterministic_replay(mode):
    expected = _oracle(mode)
    outputs = []
    for _ in range(2):
        result = _native.field_float_linear_benchmark(mode)
        fields, bf16, raw = result
        assert type(fields) is bytes and len(fields) == 512
        assert type(bf16) is bytes and len(bf16) == 256
        assert len(raw) <= _METADATA_BOUND
        assert struct.unpack("<128I", fields) == expected[0]
        assert struct.unpack("<128H", bf16) == expected[1]
        _decode_result(result, mode, expected)
        outputs.append((fields, bf16))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", [None, True, 8, b"fp8", "FP8", "fp8 ", "bf16\0", "x" * 1_000_000])
def test_native_mode_rejection_has_bounded_constant_diagnostic(mode):
    with pytest.raises((TypeError, ValueError)) as error:
        _native.field_float_linear_benchmark(mode)
    assert len(str(error.value)) < 256


def test_native_rejects_string_subclasses():
    class Subclass(str):
        pass
    with pytest.raises((TypeError, ValueError)):
        _native.field_float_linear_benchmark(Subclass("fp8"))


def test_oracle_exact_dyadics_and_direct_bf16_rounding():
    from fractions import Fraction
    assert _bf16(0x3f00) == Fraction(1, 2)
    assert _bf16(0xbf80) == -1
    assert _fp8(0x30) == Fraction(1, 2)
    assert _fp8(0xb8) == -1
    assert [_rne(Fraction(n, 2)) for n in (-5, -3, -1, 1, 3, 5)] == [-2, -2, 0, 0, 2, 2]
    assert _reply_bits(0) == 0
    assert _reply_bits(65536) == 0x3f80
    assert _reply_bits(2_013_265_921 - 65536) == 0xbf80
    # Midpoint and neighbors: rational rounding, not a floating oracle.
    assert _reply_bits(65792) == 0x3f80
    assert _reply_bits(65793) == 0x3f81
    assert _oracle("fp8") != _oracle("bf16")


@pytest.mark.parametrize("lanes", [0, 1, 127, 129, True, 128.0, "128"])
def test_runner_lanes_reject_before_native_stub_validation_only(monkeypatch, lanes):
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("native accessed"), raising=False)
    with pytest.raises(ConfigurationError):
        _FieldFloatLinearBenchmark(ComponentRef("pllm/field-float-linear/v1", {"mode": "fp8"}), lanes, 1)


@pytest.mark.parametrize("mode", [None, True, b"fp8", "FP8", "", "fp8\0"])
def test_runner_mode_reject_before_native_stub_validation_only(monkeypatch, mode):
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("native accessed"), raising=False)
    with pytest.raises(ConfigurationError):
        _FieldFloatLinearBenchmark(ComponentRef("pllm/field-float-linear/v1", {"mode": mode}), 128, 1)


@pytest.mark.parametrize("samples", [0, 17, True, 1.0])
def test_sample_count_rejects_before_native_stub_validation_only(monkeypatch, samples):
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("native accessed"), raising=False)
    with pytest.raises(ConfigurationError):
        _FieldFloatLinearBenchmark(ComponentRef("pllm/field-float-linear/v1", {"mode": "fp8"}), 128, samples)


@pytest.mark.parametrize("mode", [None, "FP8", b"fp8", True])
def test_component_mode_rejects_before_native_stub_validation_only(monkeypatch, mode):
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("native accessed"), raising=False)
    with pytest.raises(ConfigurationError):
        component(mode)


@pytest.mark.parametrize("argument", ["inputs", "geometry"])
@pytest.mark.parametrize("value", [{}, [], (), {"rows": 128, "columns": 128}])
def test_public_dispatch_rejects_all_supplied_inputs_geometry_before_native(monkeypatch, argument, value):
    c = component()
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("native accessed"), raising=False)
    with pytest.raises(ConfigurationError):
        benchmark_operator(c, lanes=128, samples=1, **{argument: value})
    with pytest.raises(ConfigurationError):
        _FieldFloatLinearBenchmark(c, 128, 1).run(**{argument: value})


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_report_v2_replay_resources_and_real_digest_owners(mode):
    from pllm.components import create_component, get, list_components
    from pllm.metrics.operator_benchmarks import _sdk_digest
    c = component(mode)
    assert get(c.component) is type(c)
    assert c.describe() in list_components()
    assert create_component(c.component, c.params) == c
    report = benchmark_operator(c, lanes=128, samples=1)
    replay = replay_operator_benchmark(report.configuration)
    assert report.configuration == {
        "schema": "pllm.operator_benchmark.v2", "component": c.to_spec(),
        "lanes": 128, "samples": 1, "geometry": {"rows": 128, "columns": 128},
    }
    assert replay.resources == report.resources
    assert replay.quality == report.quality
    assert replay.numeric_contract_digest == report.numeric_contract_digest
    assert replay.native_implementation_digest == report.native_implementation_digest
    assert replay.configuration_digest == report.configuration_digest
    assert report.sdk_implementation_digest == _sdk_digest("field_float_linear.py")
    assert _SDK_DIGEST_SOURCES == (("pllm.operators", "__init__.py"),)
    assert report.resources.protocol_allocation_estimate_bytes >= 3850 + 768 + 768 + 6 * _METADATA_BOUND
    assert report.resources.raw_key_payload_bytes_per_party == (0, 0)
    assert report.resources.peer_frame_bytes == 0
    assert report.quality.checked_outputs == report.quality.exact_integer_outputs == 128
    assert all(s.verification_seconds is None for s in report.samples)
    assert all(s.evaluation_seconds >= 0 and s.online_seconds >= 0 for s in report.samples)
    record = json.loads(report.to_json())
    assert record["full_wire_bytes"] is None and record["peak_memory_bytes"] is None
    assert record["whole_model_executable"] is False
    assert report.native_implementation_digest and report.sdk_implementation_digest


@pytest.mark.parametrize("package", ["pllm.operators", "pllm.metrics"])
def test_sdk_digest_includes_declaration_and_runner_owners(monkeypatch, package):
    """Resource mutation only: digest coverage test, not native numeric evidence."""
    from pllm.metrics import operator_benchmarks as common
    original = common.files
    baseline = common._sdk_digest("field_float_linear.py")

    class Resource:
        def __init__(self, resource):
            self.resource = resource
        def joinpath(self, name):
            leaf = self.resource.joinpath(name)
            return SimpleNamespace(read_bytes=lambda: leaf.read_bytes() + b"\n# digest owner mutation\n")

    monkeypatch.setattr(common, "files", lambda name: Resource(original(name))
                        if name == package else original(name))
    assert common._sdk_digest("field_float_linear.py") != baseline


def test_oracle_does_not_use_native_helpers_stub_boundary_only(monkeypatch):
    monkeypatch.setattr(_native, "field_float_linear_benchmark", lambda *_: pytest.fail("oracle called native"), raising=False)
    for mode in ("fp8", "bf16"):
        fields, bf16 = _oracle(mode)
        assert len(fields) == len(bf16) == 128
        assert all(0 <= value < 2_013_265_921 for value in fields)


@pytest.mark.parametrize("field_size,bf16_size", [(511, 256), (512, 255), (513, 256)])
def test_framing_rejection_stub_validation_only(field_size, bf16_size):
    with pytest.raises(RuntimeError, match="framing"):
        _decode_result((bytes(field_size), bytes(bf16_size), "{}"), "fp8", _oracle("fp8"))


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_numeric_discovery_does_not_admit_production_or_linear_replacement(mode):
    from pllm.numeric import SourceFloat32
    from pllm.profiles import (
        ClientOnlyCpu,
        MaskedLinearCpu,
        resolve_forward_runtime_composition,
        resolve_runtime_composition,
    )
    c = component(mode)
    numeric_baseline = ClientOnlyCpu(model=Model.tiny(), numeric=SourceFloat32())
    assert resolve_forward_runtime_composition(numeric_baseline).runtime_kind == "client_only_source_f32"
    with pytest.raises(
        ConfigurationError,
        match=r"\Aforward requires SourceFloat32, CPU, cleartext linear and client-only topology only\Z",
    ):
        Pipeline(model=numeric_baseline.model, components={**numeric_baseline.components, "numeric": c})
    baseline = MaskedLinearCpu(model=Model.tiny())
    assert resolve_runtime_composition(baseline) is not None
    replacement = Pipeline(model=baseline.model, components={**baseline.components, "linear": c})
    assert resolve_runtime_composition(replacement) is None
    # Python resolver/admission checks only; no Rust compiler rejection claim.


def _frontend():
    path = Path(__file__).resolve().parents[1] / "examples/benchmarks/field_float_linear.py"
    spec = importlib.util.spec_from_file_location("field_float_linear_frontend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _guarded_frontend(monkeypatch):
    """Block additional imports through both entrypoints before frontend load.

    Guards remain installed through CLI invocation until monkeypatch teardown.
    Existing SDK imports above are outside this frontend-only boundary.
    """
    original_import = builtins.__import__
    original_import_module = importlib.import_module
    blocked_roots = {
        "pllm", "tenseal", "_tenseal_cpp", "_sealapi_cpp", "seal", "openfhe",
        "numpy", "torch", "transformers", "safetensors", "huggingface_hub",
        "datasets", "accelerate", "examples",
    }

    def check(name):
        if isinstance(name, str) and name.split(".")[0] in blocked_roots:
            pytest.fail(f"unexpected additional frontend import: {name}")

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        resolved = name
        if isinstance(name, str) and level:
            namespace = globals or {}
            package = namespace.get("__package__")
            if package is None:
                spec = namespace.get("__spec__")
                package = getattr(spec, "parent", None)
            if package is None:
                module_name = namespace.get("__name__")
                if isinstance(module_name, str):
                    package = module_name if "__path__" in namespace else module_name.rpartition(".")[0]
            if not isinstance(package, str) or not package:
                raise ImportError("relative frontend import requires a known package")
            resolved = importlib.util.resolve_name("." * level + name, package)
        check(resolved)
        # Unknown/non-string names reach the original entrypoint's validation;
        # no resolution exception is caught and retried without the guard.
        return original_import(name, globals, locals, fromlist, level)

    def guarded_import_module(name, package=None):
        resolved = (importlib.util.resolve_name(name, package)
                    if isinstance(name, str) and name.startswith(".") else name)
        check(resolved)
        return original_import_module(name, package)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(importlib, "import_module", guarded_import_module)
    return _frontend()


def test_cli_import_list_help_are_stdlib_only(monkeypatch):
    frontend = _guarded_frontend(monkeypatch)
    assert frontend.main(["--list"]) == 0
    with pytest.raises(SystemExit) as error:
        frontend.main(["--help"])
    assert error.value.code == 0


@pytest.mark.parametrize("kind", ["existing", "dangling", "missing-parent", "missing-mode"])
def test_cli_invalid_destination_or_mode_rejects_before_sdk(monkeypatch, tmp_path, kind):
    frontend = _guarded_frontend(monkeypatch)
    output = tmp_path / "report.json"
    if kind == "existing":
        output.write_text("keep")
    elif kind == "dangling":
        output.symlink_to(tmp_path / "absent")
    elif kind == "missing-parent":
        output = tmp_path / "absent-dir" / "report.json"
    argv = ["--output", str(output)] + ([] if kind == "missing-mode" else ["--mode", "fp8"])
    with pytest.raises(SystemExit) as error:
        frontend.main(argv)
    assert error.value.code == 2
    if kind == "existing":
        assert output.read_text() == "keep"
    elif kind == "dangling":
        assert output.is_symlink()
        assert not (tmp_path / "absent").exists()
    else:
        assert not output.exists()
        if kind == "missing-parent":
            assert not output.parent.exists()


@pytest.mark.parametrize("raced", [False, True])
def test_cli_ordinary_json_and_exclusive_publication_stub_frontend_only(monkeypatch, tmp_path, raced):
    frontend = _guarded_frontend(monkeypatch)
    output = tmp_path / "report.json"
    calls = []
    payload = '{"ordinary_report":true}\n'
    marker = object()

    def construct(**kwargs):
        assert kwargs == {"mode": "bf16"}
        return marker

    def benchmark(c, **kwargs):
        assert c is marker
        calls.append(kwargs)
        if raced:
            output.symlink_to(tmp_path / "absent-race-target")
        return SimpleNamespace(to_json=lambda: payload, quality=SimpleNamespace(checked_outputs=128))

    guarded_import = builtins.__import__
    guarded_import_module = importlib.import_module
    stubs = {
        "pllm.metrics": SimpleNamespace(benchmark_operator=benchmark),
        "pllm.operators": SimpleNamespace(FieldFloatLinear=construct),
    }

    def stubbed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and isinstance(name, str) and name in stubs:
            return stubs[name]
        return guarded_import(name, globals, locals, fromlist, level)

    def stubbed_import_module(name, package=None):
        if isinstance(name, str) and name in stubs:
            return stubs[name]
        return guarded_import_module(name, package)

    # Only these two exact absolute imports bypass the installed guards.
    # Unknown SDK/HE/model/examples imports still fail; no native fallback.
    monkeypatch.setattr(builtins, "__import__", stubbed_import)
    monkeypatch.setattr(importlib, "import_module", stubbed_import_module)
    argv = ["--mode", "bf16", "--output", str(output)]
    if raced:
        with pytest.raises(FileExistsError):
            frontend.main(argv)
        assert output.is_symlink()
        assert not (tmp_path / "absent-race-target").exists()
    else:
        assert frontend.main(argv) == 0
        assert output.read_text() == payload
    assert calls == [{"lanes": 128, "samples": 1}]
