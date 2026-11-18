"""Source-only shared integration contracts; no native qualification claims.

All native roots are hermetic. Successful dispatch tests replace only runner.run;
numeric/native correctness remains in the independently reviewed leaf suites.
"""
from dataclasses import asdict
import hashlib
import json
import sys
from types import MappingProxyType, ModuleType

import pytest

import pllm
from pllm.components import create_component, get, list_component_classes, list_components
from pllm.configuration import ComponentRef, ConfigurationError, Model, Pipeline
from pllm.metrics import operator_benchmarks as common
from pllm.metrics.field_float_linear import _FieldFloatLinearBenchmark
from pllm.metrics.gkm_primitive import _GkmPrimitiveBenchmark
from pllm.metrics.puma_primitives import _PumaPrimitivesBenchmark
from pllm.operators import FieldFloatLinear
from pllm.protocols import MaverickDelegatedLinear, OpenWeightVerifiableOutsourcing, ReplicatedSecretMultiply


class IntSubclass(int):
    pass


class StrSubclass(str):
    pass


class DictSubclass(dict):
    pass


@pytest.fixture(autouse=True)
def native_boundary(monkeypatch):
    """Never fall through to an installed native binary in source-only tests."""
    native = ModuleType("pllm._native")
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail("source-only integration reached native")

    for name in ("field_float_linear_benchmark", "puma_ring_product_benchmark", "gkm_primitive_benchmark",
                 "torus_lwe_preflight", "torus_lwe_fixture"):
        setattr(native, name, forbidden)
    monkeypatch.setitem(sys.modules, "pllm._native", native)
    monkeypatch.setattr(pllm, "_native", native, raising=False)
    yield native
    assert calls == []


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_field_real_class_discovery_schema_and_roundtrip(mode):
    component = FieldFloatLinear(mode=mode)
    assert isinstance(component, ComponentRef)
    assert type(component) is FieldFloatLinear
    assert component.component == "pllm/field-float-linear/v1"
    assert component.get_params() == component.get_params(deep=False) == {"mode": mode}
    assert type(FieldFloatLinear.from_params({"mode": mode})) is FieldFloatLinear
    assert create_component(component.component, component.params) == component
    assert type(create_component(component.component, component.params)) is FieldFloatLinear
    assert get(component.component) is FieldFloatLinear
    assert FieldFloatLinear in list_component_classes()
    assert component.describe() in list_components()
    descriptor = component.describe().to_dict()
    assert descriptor["parameter_schema"] == {
        "type": "object", "properties": {"mode": {"type": "string", "enum": ["fp8", "bf16"]}},
        "required": ["mode"], "additionalProperties": False,
    }
    assert descriptor["lifecycle_phase"] == "benchmark"
    assert descriptor["capabilities"] == ["bounded-public-numeric-benchmark"]
    assert descriptor["role_eligibility"] == []


@pytest.mark.parametrize("mode", [None, True, 1, b"fp8", "FP8", "", "q18", StrSubclass("fp8")])
def test_field_mode_exact_closed_literal(mode):
    with pytest.raises(ConfigurationError):
        FieldFloatLinear(mode=mode)
    with pytest.raises(ConfigurationError):
        FieldFloatLinear.from_params({"mode": mode})


def test_field_mode_required_keyword_only_and_closed_params():
    with pytest.raises(TypeError):
        FieldFloatLinear()
    with pytest.raises(TypeError):
        FieldFloatLinear("fp8")
    for params in ({}, {"mode": "fp8", "execution_owner": "client"}, {"mode": "fp8", "extra": 1}, None):
        with pytest.raises(ConfigurationError):
            FieldFloatLinear.from_params(params)
    with pytest.raises(ConfigurationError):
        create_component("pllm/field-float-linear/v1", {"mode": "fp8", "extra": 1})


@pytest.mark.parametrize("change", [
    {"inputs": {}}, {"inputs": {"values": [1]}}, {"geometry": {}},
    {"geometry": {"rows": 128, "columns": 128}}, {"geometry": []},
    {"lanes": True}, {"lanes": IntSubclass(128)}, {"lanes": 128.0}, {"lanes": 127},
    {"samples": True}, {"samples": IntSubclass(1)}, {"samples": 0}, {"samples": 17},
])
def test_field_guards_before_native(change):
    with pytest.raises(ConfigurationError):
        common.benchmark_operator(FieldFloatLinear(mode="fp8"), **({"lanes": 128, "samples": 1} | change))


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_field_dispatch_uses_frozen_runner(monkeypatch, mode):
    calls = []
    sentinel = object()

    def run(self, **kwargs):
        calls.append((self.component, self.lanes, self.samples, kwargs))
        return sentinel

    monkeypatch.setattr(_FieldFloatLinearBenchmark, "run", run)
    component = FieldFloatLinear(mode=mode)
    assert common.benchmark_operator(component, lanes=128, samples=2) is sentinel
    assert calls == [(component, 128, 2, {})]


def _configuration(component, geometry, lanes):
    return {"schema": "pllm.operator_benchmark.v2", "component": component.to_spec(),
            "lanes": lanes, "samples": 1, "geometry": geometry}


def test_field_replay_normalizes_only_valid_fixed_geometry(monkeypatch):
    calls = []
    sentinel = object()

    def dispatch(component, **kwargs):
        calls.append((component, kwargs))
        return sentinel

    monkeypatch.setattr(common, "benchmark_operator", dispatch)
    component = FieldFloatLinear(mode="bf16")
    configuration = _configuration(component, {"rows": 128, "columns": 128}, 128)
    before = json.dumps(configuration, sort_keys=True)
    assert common.replay_operator_benchmark(configuration) is sentinel
    assert calls == [(component, {"lanes": 128, "samples": 1, "inputs": None, "geometry": None})]
    assert json.dumps(configuration, sort_keys=True) == before


@pytest.mark.parametrize("geometry", [
    None, {}, {"rows": 128}, {"columns": 128}, {"rows": 128, "columns": 128, "extra": 1},
    {"rows": True, "columns": 128}, {"rows": 128, "columns": True},
    {"rows": IntSubclass(128), "columns": 128}, {"rows": 128, "columns": IntSubclass(128)},
    {"rows": 128.0, "columns": 128}, {"rows": 128, "columns": "128"},
    {"rows": 64, "columns": 128}, DictSubclass(rows=128, columns=128),
    MappingProxyType({"rows": 128, "columns": 128}),
])
def test_field_replay_rejects_nonexact_geometry(geometry):
    with pytest.raises(ConfigurationError):
        common.replay_operator_benchmark(_configuration(FieldFloatLinear(mode="fp8"), geometry, 128))


def test_field_replay_keeps_caller_input_rejection():
    configuration = _configuration(FieldFloatLinear(mode="fp8"), {"rows": 128, "columns": 128}, 128)
    with pytest.raises(ConfigurationError):
        common.replay_operator_benchmark(configuration, inputs={})


def test_field_replay_requires_v2_fixed_geometry():
    configuration = {"schema": "pllm.operator_benchmark.v1",
                     "component": FieldFloatLinear(mode="fp8").to_spec(), "lanes": 128, "samples": 1}
    with pytest.raises(ConfigurationError, match="128x128 geometry"):
        common.replay_operator_benchmark(configuration)


@pytest.mark.parametrize("change", [
    {"inputs": {}}, {"inputs": {"x": [1]}}, {"geometry": {}},
    {"geometry": {"primitive": "ring_product", "extra": 1}},
    {"geometry": {"primitive": "q18"}}, {"geometry": {"primitive": StrSubclass("ring_product")}},
    {"geometry": {"primitive": True}}, {"geometry": []},
    {"lanes": True}, {"lanes": IntSubclass(1)}, {"lanes": 1.0}, {"lanes": 0}, {"lanes": 5},
    {"samples": True}, {"samples": IntSubclass(1)}, {"samples": 0}, {"samples": 17},
])
def test_puma_guards_before_native(change):
    with pytest.raises(ConfigurationError):
        common.benchmark_operator(ReplicatedSecretMultiply(), **(
            {"lanes": 1, "samples": 1, "geometry": {"primitive": "ring_product"}} | change))


def test_puma_default_component_remains_unsupported():
    component = ReplicatedSecretMultiply()
    assert component.get_params() == {}
    assert component.describe().to_dict()["parameter_schema"]["properties"] == {}
    with pytest.raises(ConfigurationError, match="no operator benchmark executor"):
        common.benchmark_operator(component, lanes=1, samples=1)
    with pytest.raises(ConfigurationError):
        create_component(component.component, {"primitive": "ring_product"})


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_puma_explicit_dispatch_and_string_selector_replay(monkeypatch, lanes):
    calls = []
    sentinel = object()

    def run(self, **kwargs):
        calls.append((type(self.component), self.component.get_params(), self.lanes, self.primitive, kwargs))
        return sentinel

    monkeypatch.setattr(_PumaPrimitivesBenchmark, "run", run)
    component = ReplicatedSecretMultiply()
    geometry = {"primitive": "ring_product"}
    assert common.benchmark_operator(component, lanes=lanes, samples=1, geometry=geometry) is sentinel
    assert common.replay_operator_benchmark(_configuration(component, geometry, lanes)) is sentinel
    assert calls == [(ReplicatedSecretMultiply, {}, lanes, "ring_product", {})] * 2
    assert geometry == {"primitive": "ring_product"}


def test_puma_replay_keeps_caller_input_rejection():
    with pytest.raises(ConfigurationError):
        common.replay_operator_benchmark(
            _configuration(ReplicatedSecretMultiply(), {"primitive": "ring_product"}, 1), inputs={})


@pytest.mark.parametrize("params,geometry", [
    ({}, None), ({"capacity": "decoder"}, {"size": 2}),
    ({"execution": "source_stage_batch_v1"}, {"size": 2}),
    ({"execution": "source_stage_batch_v1"}, None),
])
def test_gkm_no_default_capacity_or_execution_fallback(params, geometry):
    with pytest.raises(ConfigurationError):
        common.benchmark_operator(OpenWeightVerifiableOutsourcing(**params), lanes=1, samples=1, geometry=geometry)


@pytest.mark.parametrize("change", [
    {"geometry": {}}, {"geometry": {"size": True}}, {"geometry": {"size": IntSubclass(2)}},
    {"geometry": {"size": 4}}, {"geometry": {"size": 2, "extra": 1}},
    {"inputs": {}}, {"lanes": True}, {"lanes": IntSubclass(1)}, {"lanes": 2},
])
def test_gkm_existing_guards_remain_before_native(change):
    with pytest.raises(ConfigurationError):
        common.benchmark_operator(OpenWeightVerifiableOutsourcing(), **(
            {"lanes": 1, "samples": 1, "geometry": {"size": 2}} | change))


@pytest.mark.parametrize("size", [2, 8])
@pytest.mark.parametrize("sharing", ["full", "seeded"])
def test_gkm_existing_explicit_route_and_replay(monkeypatch, size, sharing):
    calls = []
    sentinel = object()

    def run(self):
        calls.append((self.component.params["sharing"], self.size, self.lanes))
        return sentinel

    monkeypatch.setattr(_GkmPrimitiveBenchmark, "run", run)
    component = OpenWeightVerifiableOutsourcing(sharing=sharing)
    assert common.benchmark_operator(component, lanes=1, samples=1, geometry={"size": size}) is sentinel
    assert common.replay_operator_benchmark(_configuration(component, {"size": size}, 1)) is sentinel
    assert calls == [(sharing, size, 1)] * 2


@pytest.mark.parametrize("component,lanes,geometry,export", [
    (FieldFloatLinear(mode="fp8"), 128, None, "field_float_linear_benchmark"),
    (ReplicatedSecretMultiply(), 1, {"primitive": "ring_product"}, "puma_ring_product_benchmark"),
    (OpenWeightVerifiableOutsourcing(), 1, {"size": 2}, "gkm_primitive_benchmark"),
])
def test_missing_native_export_fails_closed(monkeypatch, native_boundary, component, lanes, geometry, export):
    monkeypatch.delattr(native_boundary, export)
    with pytest.raises(AttributeError, match=export):
        common.benchmark_operator(component, lanes=lanes, samples=1, geometry=geometry)


@pytest.mark.parametrize("mode", ["fp8", "bf16"])
def test_real_field_class_not_production_numeric_or_linear(mode):
    from pllm.numeric import SourceFloat32
    from pllm.profiles import (
        ClientOnlyCpu,
        MaskedLinearCpu,
        resolve_forward_runtime_composition,
        resolve_runtime_composition,
    )

    component = FieldFloatLinear(mode=mode)
    numeric_baseline = ClientOnlyCpu(model=Model.tiny(), numeric=SourceFloat32())
    assert resolve_forward_runtime_composition(numeric_baseline).runtime_kind == "client_only_source_f32"
    with pytest.raises(
        ConfigurationError,
        match=r"\Aforward requires SourceFloat32, CPU, cleartext linear and client-only topology only\Z",
    ):
        Pipeline(model=numeric_baseline.model, components={**numeric_baseline.components, "numeric": component})
    baseline = MaskedLinearCpu(model=Model.tiny())
    assert resolve_runtime_composition(baseline) is not None
    replacement = Pipeline(model=baseline.model, components={**baseline.components, "linear": component})
    assert resolve_runtime_composition(replacement) is None
    # Python resolver/admission only; Rust rejection is not established here.


def test_signed_i8_maverick_route_unchanged(monkeypatch):
    from pllm.metrics.coded_delegation import _CodedDelegationBenchmark

    calls = []
    sentinel = object()

    def run(self, **kwargs):
        calls.append((type(self.component), self.rows, self.columns, kwargs))
        return sentinel

    monkeypatch.setattr(_CodedDelegationBenchmark, "run", run)
    inputs = {"weights": [1, -1, 2, -2] * 1024, "vectors": [3, -3] * 32}
    assert common.benchmark_operator(MaverickDelegatedLinear(), lanes=1, samples=1,
                                     geometry={"rows": 64, "columns": 64}, inputs=inputs) is sentinel
    assert calls == [(MaverickDelegatedLinear, 64, 64, inputs)]


def _resources(three_roles):
    return common.OperatorBenchmarkResources(
        raw_key_payload_bytes_per_party=(48, 48, 48) if three_roles else (1, 2),
        raw_key_payload_bits_per_party=(384, 384, 384) if three_roles else (8, 16),
        peer_frame_bytes_by_direction=(3, 4, 5) if three_roles else (3, 4),
        peer_payload_bits=0, peer_rounds=1, public_table_bytes_per_party=0,
        protocol_allocation_estimate_bytes=0, client_mask_payload_estimate_bytes=0,
        client_entry_exit_payload_estimate_bytes=0,
        **({"role_names": ("P0", "P1", "P2"), "public_table_bytes_by_party": (0, 0, 0)} if three_roles else {}),
    )


@pytest.mark.parametrize("three_roles", [False, True])
def test_role_vectors_json_and_legacy_defaults(three_roles):
    resources = _resources(three_roles)
    phase = ((0, 0, 0),) if three_roles else ((0, 0),)
    sample = common.OperatorBenchmarkSample(0.0, 0.0, 0.0, 0.0, phase)
    report = common.OperatorBenchmarkReport(
        method="source-contract-only", configuration_json='{"schema":"test"}',
        configuration_digest="test", numeric_contract_digest="test", native_implementation_digest="unrun",
        sdk_implementation_digest="test", input_source="none", resources=resources,
        quality=common.OperatorBenchmarkQuality(0, 0, "not executed", 0.0, 0.0),
        samples=(sample,), citations=(), environment=(), limitations=("serialization test only",),
    )
    document = report.to_dict()
    result = json.loads(report.to_json())
    expected_scope = "bounded in-process operator; fresh invocation-local state/material as applicable per sample"
    assert document["scope"] == expected_scope
    assert result["scope"] == expected_scope
    assert result == document
    assert result["resources"] == json.loads(json.dumps(asdict(resources)))
    assert result["samples"][0]["peer_frame_bytes_by_phase"] == [list(phase[0])]
    assert resources.combined_raw_key_payload_bytes == (144 if three_roles else 3)
    assert resources.peer_frame_bytes == (12 if three_roles else 7)
    assert resources.public_table_bytes_per_party == 0
    assert resources.expanded_correlation_bytes_per_party is None
    assert resources.prf_field_evaluations_per_party is None
    assert sample.evaluation_seconds is None and sample.verification_seconds is None
    assert result["full_wire_bytes"] is None and result["peak_memory_bytes"] is None
    if not three_roles:
        assert resources.role_names == ("party_0", "party_1")
        assert resources.public_table_bytes_by_party is None
        assert sample.public_setup_seconds == sample.correlation_expansion_seconds == sample.input_sharing_seconds == 0.0


_DECLARATIONS = {
    "field_float_linear.py": (("pllm.operators", "__init__.py"), ("pllm.components", "__init__.py")),
    "puma_primitives.py": (("pllm.components", "__init__.py"), ("pllm.protocols", "__init__.py"),
                           ("pllm.protocols", "_replicated_declarations.py")),
    "gkm_primitive.py": (("pllm.protocols", "__init__.py"),),
}


@pytest.mark.parametrize("runner", list(_DECLARATIONS))
def test_actual_sdk_digest_reads_and_each_resource_byte_sensitivity(monkeypatch, runner):
    """Wrap actual resource reads; never replace helper or modify source files."""
    original = common.files
    reads = []
    changed = None

    class Resource:
        def __init__(self, package):
            self.package = package

        def joinpath(self, name):
            package = self.package
            resource = original(package).joinpath(name)

            class ReadBoundary:
                def read_bytes(self):
                    contents = resource.read_bytes()
                    identity = (package, name)
                    reads.append((identity, contents))
                    return contents + b"\n# independent read-boundary perturbation\n" if identity == changed else contents

            return ReadBoundary()

    monkeypatch.setattr(common, "files", Resource)
    baseline = common._sdk_digest(runner)
    expected = (("pllm.nonlinear", "__init__.py"), ("pllm.metrics", "operator_benchmarks.py"),
                ("pllm.metrics", runner)) + _DECLARATIONS[runner]
    assert tuple(identity for identity, _ in reads) == expected
    original_bytes = dict(reads)
    framed = hashlib.sha256()
    for (package, name), contents in reads:
        framed.update(f"{package}/{name}".encode() + b"\0")
        framed.update(len(contents).to_bytes(8, "little"))
        framed.update(contents)
    assert baseline == framed.hexdigest()
    for target in expected:
        reads.clear()
        changed = target
        assert common._sdk_digest(runner) != baseline
        # Underlying resource bytes remain identical for every read.
        assert dict(reads) == original_bytes
        assert tuple(identity for identity, _ in reads) == expected
    changed = None
    assert common._sdk_digest(runner) == baseline


@pytest.mark.parametrize("runner,dependencies", [
    ("activations.py", (("pllm.protocols", "__init__.py"), ("pllm.components", "_q7_activation.py"))),
    ("logrow_product.py", (("pllm.metrics", "wavelet_gated.py"), ("pllm.metrics", "activations.py"))),
    ("mixed_gated.py", (("pllm.metrics", "compact_product.py"), ("pllm.metrics", "wavelet_gated.py"),
                        ("pllm.metrics", "activations.py"))),
    ("secret_replication.py", (("pllm.correlation", "__init__.py"),)),
])
def test_legacy_sdk_dependency_order_unchanged(monkeypatch, runner, dependencies):
    original = common.files
    reads = []

    class Resource:
        def __init__(self, package):
            self.package = package

        def joinpath(self, name):
            reads.append((self.package, name))
            return original(self.package).joinpath(name)

    monkeypatch.setattr(common, "files", Resource)
    common._sdk_digest(runner)
    assert tuple(reads) == (("pllm.nonlinear", "__init__.py"), ("pllm.metrics", "operator_benchmarks.py"),
                            ("pllm.metrics", runner)) + dependencies


def test_torus_real_discovery_dispatch_replay_and_roundtrip(monkeypatch):
    from pllm.metrics.torus_lwe import _TorusLweBenchmark
    from pllm.protocols import TorusLweIdentityKeySwitch

    component = TorusLweIdentityKeySwitch()
    assert component.get_params() == component.get_params(deep=False) == {}
    assert get(component.component) is TorusLweIdentityKeySwitch
    assert TorusLweIdentityKeySwitch in list_component_classes()
    assert component.describe() in list_components()
    assert type(create_component(component.component, {})) is TorusLweIdentityKeySwitch
    assert type(TorusLweIdentityKeySwitch.from_params({})) is TorusLweIdentityKeySwitch
    descriptor = component.describe().to_dict()
    assert descriptor["lifecycle_phase"] == "benchmark"
    assert descriptor["role_eligibility"] == []
    assert descriptor["parameter_schema"] == {
        "type": "object", "properties": {}, "additionalProperties": False}
    calls, sentinel = [], object()

    def run(self):
        calls.append((type(self.component), self.component.to_spec(), self.lanes, self.samples))
        return sentinel

    monkeypatch.setattr(_TorusLweBenchmark, "run", run)
    assert common.benchmark_operator(component, lanes=4, samples=3, inputs=None, geometry=None) is sentinel
    configuration = _TorusLweBenchmark(component, 4, 3).to_dict()
    before = json.dumps(configuration, sort_keys=True)
    assert common.replay_operator_benchmark(configuration) is sentinel
    assert json.dumps(configuration, sort_keys=True) == before
    assert calls == [(TorusLweIdentityKeySwitch, component.to_spec(), 4, 3)] * 2


def test_torus_replay_empty_mapping_normalized_by_existing_dispatcher(monkeypatch):
    from pllm.protocols import TorusLweIdentityKeySwitch

    component = TorusLweIdentityKeySwitch()
    calls, sentinel = [], object()

    def dispatch(component, **kwargs):
        calls.append((component, kwargs))
        return sentinel

    monkeypatch.setattr(common, "benchmark_operator", dispatch)
    configuration = {**_configuration(component, MappingProxyType({}), 4), "samples": 3}
    assert common.replay_operator_benchmark(configuration) is sentinel
    assert calls == [(component, {"lanes": 4, "samples": 3, "inputs": None, "geometry": None})]


@pytest.mark.parametrize("change", [
    {"inputs": {}}, {"geometry": {}}, {"lanes": True}, {"lanes": IntSubclass(4)},
    {"lanes": 4.0}, {"samples": True}, {"samples": IntSubclass(3)}, {"samples": 3.0},
])
def test_torus_public_guards_before_any_native_probe(change):
    from pllm.protocols import TorusLweIdentityKeySwitch

    with pytest.raises(ConfigurationError):
        common.benchmark_operator(TorusLweIdentityKeySwitch(), **({"lanes": 4, "samples": 3} | change))


def test_torus_missing_native_hook_fails_closed(monkeypatch, native_boundary):
    from pllm.protocols import TorusLweIdentityKeySwitch

    monkeypatch.delattr(native_boundary, "torus_lwe_preflight")
    with pytest.raises(AttributeError, match="torus_lwe_preflight"):
        common.benchmark_operator(TorusLweIdentityKeySwitch(), lanes=4, samples=3)


def test_torus_production_refusal_after_valid_baselines():
    from pllm.numeric import SourceFloat32
    from pllm.profiles import (ClientOnlyCpu, MaskedLinearCpu,
                               resolve_forward_runtime_composition, resolve_runtime_composition)
    from pllm.protocols import TorusLweIdentityKeySwitch

    component = TorusLweIdentityKeySwitch()
    numeric_baseline = ClientOnlyCpu(model=Model.tiny(), numeric=SourceFloat32())
    assert resolve_forward_runtime_composition(numeric_baseline).runtime_kind == "client_only_source_f32"
    with pytest.raises(ConfigurationError, match="forward requires SourceFloat32"):
        Pipeline(model=numeric_baseline.model, components={**numeric_baseline.components, "numeric": component})
    baseline = MaskedLinearCpu(model=Model.tiny())
    assert resolve_runtime_composition(baseline) is not None
    replacement = Pipeline(model=baseline.model, components={**baseline.components, "linear": component})
    assert resolve_runtime_composition(replacement) is None
