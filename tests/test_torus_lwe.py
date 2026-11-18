"""Unrun integration definitions; require fresh matching wheel, never skip missing hooks."""
import copy
import json

import pytest

from pllm import _native
from pllm.configuration import ConfigurationError
from pllm.metrics import benchmark_operator, replay_operator_benchmark
from pllm.metrics import operator_benchmarks as common
from pllm.metrics.torus_lwe import _aggregate, _CORE_ALLOCATION, _SDK_WORKSPACE, _REPORT_WORKSPACE
from pllm.protocols import TorusLweIdentityKeySwitch


# Minimum actual declaration/discovery/runner/source closure. Common scanner hashes
# ALL installed SDK .py/.pyi, not merely this test's dependency census.
_SOURCE_DEPENDENCIES = (
    "metrics/torus_lwe.py", "metrics/operator_benchmarks.py", "metrics/__init__.py",
    "protocols/__init__.py", "protocols/__init__.pyi", "components/__init__.py",
    "components/_planned.py", "configuration.py", "native.py", "_native.pyi",
)


def test_three_fresh_sessions_separate_phase_decode_counts_and_replay():
    report = benchmark_operator(TorusLweIdentityKeySwitch(), lanes=4, samples=3)
    replay = replay_operator_benchmark(report.configuration)
    assert report.quality.checked_outputs == report.quality.exact_integer_outputs == 12
    assert report.quality.base_profile_exact_outputs == 12
    assert replay.quality.exact_integer_outputs == replay.quality.base_profile_exact_outputs == 12
    assert report.resources == replay.resources
    assert report.configuration == {"schema": "pllm.operator_benchmark.v2", "component": {
        "component": "pllm/torus-lwe-identity-key-switch/v1", "params": {}},
        "lanes": 4, "samples": 3, "geometry": {}}
    exported = report.to_dict()
    assert exported["paper_coverage"] == "component-reference"
    assert exported["privacy_reviewed"] is False
    assert exported["full_wire_bytes"] is exported["peak_memory_bytes"] is None
    assert exported["whole_model_executable"] is False
    assert report.resources.combined_raw_key_payload_bytes == 38400
    assert report.resources.client_entry_exit_payload_estimate_bytes == 448
    assert len(report.samples) == 3


@pytest.mark.parametrize("options", [
    {"lanes": True}, {"lanes": 3}, {"lanes": 4.0}, {"samples": True}, {"samples": 1},
    {"samples": 3.0}, {"inputs": {}}, {"inputs": {"message": 0}},
    {"geometry": {}}, {"geometry": {"source": 8}}, {"geometry": True}, {"unrecognized": 1},
])
def test_strict_refusal_before_material(monkeypatch, options):
    monkeypatch.setattr(_native, "torus_lwe_fixture", lambda: pytest.fail("unexpected material"))
    kwargs = {"lanes": 4, "samples": 3, **options}
    with pytest.raises((ConfigurationError, TypeError, ValueError)):
        benchmark_operator(TorusLweIdentityKeySwitch(), **kwargs)


@pytest.mark.parametrize("params", [{"source": 8}, {"noise": 1}, {"production": False}, {"base_log": True}])
def test_canonical_empty_params_only(params):
    from pllm.components import create_component

    with pytest.raises((ConfigurationError, TypeError)):
        TorusLweIdentityKeySwitch(**params)
    with pytest.raises((ConfigurationError, TypeError)):
        create_component("pllm/torus-lwe-identity-key-switch/v1", params)


def test_native_preflight_and_malformed_aggregate_validation():
    baseline = _aggregate(_native.torus_lwe_preflight(), fixture=False)
    assert baseline["requested_os_bytes"] == 31952
    good = {**baseline, "decoded_matches": 4, "phase_equalities": 4, "maximum_centered_error": 0,
            "issuance_ns": 0, "switch_ns": 0, "decrypt_ns": 0, "oracle_ns": 0}
    assert _aggregate(json.dumps(good), fixture=True) == good
    for key, bad in [("decoded_matches", 3), ("phase_equalities", True),
                     ("maximum_centered_error", 8 * (1 << 31) + 66), ("switch_ns", -1),
                     ("requested_os_bytes", 31951), ("native_implementation_digest", "wrong"),
                     ("secret", [0] * 8), ("lanes", 4.0)]:
        changed = {**good, key: bad}
        with pytest.raises(RuntimeError):
            _aggregate(json.dumps(changed), fixture=True)
    for raw in ["null", "[]", "{", "x" * 8193, json.dumps(good)[:-1] + ',"lanes":4}']:
        with pytest.raises(RuntimeError):
            _aggregate(raw, fixture=True)


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_no_partial_report_when_any_fresh_session_fails(monkeypatch, failure_index):
    baseline = json.loads(_native.torus_lwe_preflight())
    good = {**baseline, "decoded_matches": 4, "phase_equalities": 4, "maximum_centered_error": 0,
            "issuance_ns": 0, "switch_ns": 0, "decrypt_ns": 0, "oracle_ns": 0}
    calls = []
    def fixture():
        index = len(calls)
        calls.append(index)
        return json.dumps({**good, "phase_equalities": 3} if index == failure_index else good)
    monkeypatch.setattr(_native, "torus_lwe_fixture", fixture)
    with pytest.raises(RuntimeError, match="phase/decode"):
        benchmark_operator(TorusLweIdentityKeySwitch(), lanes=4, samples=3)
    assert len(calls) == failure_index + 1


def test_sdk_source_digest_dependencies_and_stability():
    assert len(common._sdk_digest("torus_lwe.py")) == 64
    assert common._sdk_digest("torus_lwe.py") == common._bounded_sdk_digest()
    assert common._sdk_digest("torus_lwe.py") == common._sdk_digest("torus_lwe.py")
    assert _SDK_WORKSPACE == 4 << 20
    assert _REPORT_WORKSPACE == 256 << 10
    assert _CORE_ALLOCATION == 211036


@pytest.mark.parametrize("dependency", _SOURCE_DEPENDENCIES)
def test_each_sdk_source_dependency_changes_digest(monkeypatch, dependency):
    import io
    from pathlib import Path
    root = common.files("pllm")
    original_open = Path.open
    before = common._sdk_digest("torus_lwe.py")
    reads = set()

    def changed_open(path, mode="r", *args, **kwargs):
        if mode == "rb" and path.is_relative_to(root) and path.suffix in (".py", ".pyi"):
            relative = path.relative_to(root).as_posix()
            reads.add(relative)
            if relative == dependency:
                with original_open(path, mode, *args, **kwargs) as handle:
                    data = handle.read()
                # Same size perturbation preserves scanner's file-size contract.
                return io.BytesIO(bytes([data[0] ^ 1]) + data[1:])
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", changed_open)
    assert common._sdk_digest("torus_lwe.py") != before
    assert set(_SOURCE_DEPENDENCIES) <= reads


def test_replay_refuses_extra_geometry_and_params_before_native(monkeypatch):
    report = benchmark_operator(TorusLweIdentityKeySwitch(), lanes=4, samples=3)
    monkeypatch.setattr(_native, "torus_lwe_fixture", lambda: pytest.fail("unexpected material"))
    for path, value in [("geometry", {"source": 8}), ("geometry", None),
                        ("schema", "pllm.operator_benchmark.v1"),
                        ("lanes", True), ("samples", 2), ("extra", 0)]:
        changed = copy.deepcopy(report.configuration)
        changed[path] = value
        with pytest.raises((ConfigurationError, TypeError, ValueError)):
            replay_operator_benchmark(changed)
    changed = copy.deepcopy(report.configuration)
    changed["component"]["params"] = {"noise": 1}
    with pytest.raises((ConfigurationError, TypeError, ValueError)):
        replay_operator_benchmark(changed)


def test_production_refusal_from_valid_benchmark_baseline():
    from pllm import Model, Pipeline
    from pllm.profiles import MaskedLinearCpu, resolve_runtime_composition
    component = TorusLweIdentityKeySwitch()
    assert benchmark_operator(component, lanes=4, samples=3).quality.exact_integer_outputs == 12
    baseline = MaskedLinearCpu(model=Model.tiny())
    assert resolve_runtime_composition(baseline) is not None
    replacement = Pipeline(model=baseline.model, components={**baseline.components, "linear": component})
    assert resolve_runtime_composition(replacement) is None


@pytest.mark.parametrize("estimate", [211035, (64 << 20) - (4 << 20) - (256 << 10)])
def test_logical_ceiling_includes_separate_fingerprint_and_report_allowances(estimate):
    baseline = json.loads(_native.torus_lwe_preflight())
    assert baseline["logical_allocation_estimate_bytes"] >= _CORE_ALLOCATION
    with pytest.raises(RuntimeError, match="metadata"):
        _aggregate(json.dumps({**baseline, "logical_allocation_estimate_bytes": estimate}), fixture=False)


def test_explicit_none_matches_ordinary_omission_with_actual_hooks():
    report = benchmark_operator(TorusLweIdentityKeySwitch(), lanes=4, samples=3,
                                inputs=None, geometry=None)
    assert report.quality.exact_integer_outputs == 12
    assert all(sample.online_seconds >= sample.evaluation_seconds for sample in report.samples)
