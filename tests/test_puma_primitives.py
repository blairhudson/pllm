"""Source-defined tests, UNRUN here. Stub tests prove SDK handling, not native PUMA.

Native/integration cases skip old wheels lacking the export; a skip is not proof.
No test collection or execution is part of this source-only leaf delivery.
"""
import json
import struct

import pytest

from pllm import _native
from pllm.configuration import ComponentRef, ConfigurationError
from pllm.metrics import benchmark_operator, replay_operator_benchmark
from pllm.metrics import puma_primitives as leaf
from pllm.protocols import ReplicatedSecretMultiply


class _IntSubclass(int):
    pass


class _StrSubclass(str):
    pass


def _stub_result(n):
    """Synthetic metadata: deliberately not native resource evidence."""
    expected = [(x*y) % (2**64) for x, y in zip(leaf._X[:n], leaf._Y[:n])]
    return struct.pack(f"<{n}Q", *expected), json.dumps({
        "profile": leaf._PROFILE, "primitive": "ring_product", "lanes": n,
        "native_version": "stub-not-native-proof", "native_implementation_digest": "stub",
        "role_names": ["P0", "P1", "P2"],
        "payload_directions": ["P0→P2", "P1→P0", "P2→P1"],
        "typed_message_payload_bytes_by_direction": [8*n]*3,
        "typed_message_payload_bytes_total": 24*n,
        "actual_transport_frames": 0, "full_wire_bytes": None,
        "aes_blocks_per_role": [2*((n+1)//2)]*3, "pair_blocks_per_role": [(n+1)//2]*3,
        "core_ledger_peak_payload_bytes_per_role": [48*n]*3,
        "sum_role_core_ledger_peaks_bytes": 144*n,
        "core_ledger_live_output_payload_bytes_per_role": [24*n]*3,
        "core_admission_bytes_per_role": [4096+128*n]*3,
        "raw_resident_secret_key_payload_bytes_per_role": [48]*3,
        "wrapper_fixed_storage_estimate_bytes": 2048,
        "native_output_buffer_bytes": 32, "accepted_output_bytes": 8*n,
        "native_python_output_copy_overlap_estimate_bytes": 32+8*n,
        "metadata_storage_estimate_bytes": 16384,
        "phase_wall_seconds": {name: 0.001 for name in (
            "setup", "prss_key_exchange", "plan", "input_sharing", "online_begin_rotate",
            "local_reconstruction", "cleanup")},
        "fixture_execution_wall_seconds": 0.008,
        "whole_call_process_cpu_seconds": None,
        "scope": "synthetic stub, not native proof", "memory_scope": "per-role ledger peaks; not RSS",
    })


@pytest.fixture
def stub_native(monkeypatch):
    calls = []

    def invoke(n):
        calls.append(n)
        return _stub_result(n)

    monkeypatch.setattr(_native, "puma_ring_product_benchmark", invoke, raising=False)
    monkeypatch.setattr(leaf, "_sdk_digest", lambda name: "stub-sdk-digest")
    return calls


@pytest.fixture
def mounted_native():
    if not hasattr(_native, "puma_ring_product_benchmark"):
        pytest.skip("UNRUN: old/unmounted native wheel lacks PUMA primitive export; not native success")
    return _native.puma_ring_product_benchmark


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_stub_prefix_oracle_and_three_role_reporting(n, stub_native):
    report = leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), n, 2).run()
    assert stub_native == [n, n]
    assert report.quality.exact_integer_outputs == 2*n
    assert report.resources.role_names == ("P0", "P1", "P2")
    assert report.resources.raw_key_payload_bytes_per_party == (48, 48, 48)
    assert report.resources.peer_frame_bytes_by_direction == (0, 0, 0)
    assert report.resources.peer_frame_bytes == 0
    assert report.resources.peer_payload_bits == 24*n*8
    assert report.samples[0].peer_frame_bytes_by_phase == ((0, 0, 0),)
    assert report.samples[0].verification_seconds is None
    public = json.loads(dict(report.environment)["puma_public_resources"])
    assert public["payload_directions"] == ["P0→P2", "P1→P0", "P2→P1"]
    assert public["typed_message_payload_bytes_by_direction"] == [8*n]*3
    assert public["aes_blocks_per_role"] == [2*((n+1)//2)]*3
    assert public["sum_role_core_ledger_peaks_bytes"] == sum(public["core_ledger_peak_payload_bytes_per_role"])
    phases = json.loads(dict(report.environment)["puma_phase_wall_timings"])
    assert len(phases) == 2
    assert phases[0]["phase_wall_seconds"]["cleanup"] == 0.001
    serialized = report.to_dict()
    assert serialized["full_wire_bytes"] is None
    assert serialized["peak_memory_bytes"] is None
    assert not serialized["whole_model_executable"]
    assert not serialized["privacy_reviewed"]
    assert "\"outputs\"" not in report.to_json()
    assert "\"inputs\"" not in report.to_json()
    assert any("simultaneous/process/RSS" in item for item in report.limitations)


def test_stub_configuration_is_explicit_v2(stub_native):
    benchmark = leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 4, 2)
    config = benchmark.to_dict()
    assert config == {
        "schema": "pllm.operator_benchmark.v2",
        "component": ReplicatedSecretMultiply().to_spec(), "lanes": 4, "samples": 2,
        "geometry": {"primitive": "ring_product"},
    }
    assert benchmark.run().configuration == config
    assert stub_native == [4, 4]


@pytest.mark.parametrize("lanes", [0, 5, -1, True, False, 1.0, "1", None, _IntSubclass(1), 1 << 512])
def test_strict_lanes_reject_before_native(lanes, stub_native):
    with pytest.raises(ConfigurationError):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), lanes, 1)
    assert not stub_native


@pytest.mark.parametrize("samples", [0, 17, True, 1.0, _IntSubclass(1)])
def test_strict_samples_reject_before_native(samples, stub_native):
    with pytest.raises(ConfigurationError):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 1, samples)
    assert not stub_native


@pytest.mark.parametrize("primitive", [None, True, "multiply", "q18", _StrSubclass("ring_product")])
def test_wrong_primitive_reject_before_native(primitive, stub_native):
    with pytest.raises(ConfigurationError):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 1, 1, primitive)
    assert not stub_native


@pytest.mark.parametrize("component", [None, object(), ComponentRef("pllm/replicated-secret-multiply/v1", {"rescale": True})])
def test_wrong_component_params_reject_before_native(component, stub_native):
    with pytest.raises(ConfigurationError):
        leaf._PumaPrimitivesBenchmark(component, 1, 1)
    assert not stub_native


@pytest.mark.parametrize("inputs", [{}, [], False, {"x": [0], "y": [9]}, b""])
def test_all_caller_inputs_reject_before_native(inputs, stub_native):
    benchmark = leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 1, 1)
    with pytest.raises(ConfigurationError):
        benchmark.run(inputs=inputs)
    assert not stub_native


@pytest.mark.parametrize("geometry", [{}, {"primitive": "q18"}, {"primitive": "ring_product", "lanes": 1},
                                      {"primitive": True}, {"primitive": _StrSubclass("ring_product")}, []])
def test_other_geometry_reject_before_native(geometry, stub_native):
    benchmark = leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 1, 1)
    with pytest.raises(ConfigurationError):
        benchmark.run(geometry=geometry)
    assert not stub_native


def test_default_component_remains_unsupported(stub_native):
    assert ReplicatedSecretMultiply().get_params() == {}
    with pytest.raises(ConfigurationError):
        benchmark_operator(ReplicatedSecretMultiply(), lanes=4, samples=1)
    assert not stub_native


@pytest.mark.parametrize("output", [b"", bytes(31), bytes(33), bytes(64), struct.pack("<4Q", 0, 3, 5, 77)])
def test_stub_wrong_output_count_or_oracle_reject(output, monkeypatch):
    _, raw = _stub_result(4)
    monkeypatch.setattr(_native, "puma_ring_product_benchmark", lambda n: (output, raw), raising=False)
    with pytest.raises(RuntimeError):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 4, 1).run()


@pytest.mark.parametrize("field,value", [
    ("role_names", ["P0", "P1"]),
    ("payload_directions", ["P0→P1", "P1→P2", "P2→P0"]),
    ("typed_message_payload_bytes_by_direction", [64, 64, 64]),
    ("aes_blocks_per_role", [2, 2, 2]),
    ("sum_role_core_ledger_peaks_bytes", 1),
    ("full_wire_bytes", 96),
    ("actual_transport_frames", 3),
])
def test_stub_false_resource_labels_reject(field, value, monkeypatch):
    output, raw = _stub_result(4)
    data = json.loads(raw)
    data[field] = value
    monkeypatch.setattr(_native, "puma_ring_product_benchmark", lambda n: (output, json.dumps(data)), raising=False)
    with pytest.raises(RuntimeError):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 4, 1).run()


def test_stub_metadata_is_bounded_before_json_parse(monkeypatch):
    output, _ = _stub_result(4)
    monkeypatch.setattr(_native, "puma_ring_product_benchmark", lambda n: (output, " "*16385), raising=False)
    with pytest.raises(RuntimeError, match="fixed wrapper bound"):
        leaf._PumaPrimitivesBenchmark(ReplicatedSecretMultiply(), 4, 1).run()


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_native_exact_prefix_and_accepted_bytecount(n, mounted_native):
    output, raw = mounted_native(n)
    expected = [(x*y) % (2**64) for x, y in zip((0, 1, -1, 7)[:n], (9, -3, -5, 11)[:n])]
    assert type(output) is bytes and len(output) == 8*n
    assert list(struct.unpack(f"<{n}Q", output)) == expected
    if n == 4:
        assert expected == [0, 18446744073709551613, 5, 77]
    measured = json.loads(raw)
    assert measured["accepted_output_bytes"] == 8*n
    assert measured["aes_blocks_per_role"] == [2*((n+1)//2)]*3
    assert measured["typed_message_payload_bytes_total"] == 24*n
    assert len(raw.encode()) <= 16384


@pytest.mark.parametrize("lanes", [0, 5, -1, True, False, 1.0, "1", None, _IntSubclass(1), 1 << 512])
def test_native_exact_type_and_range_gate(lanes, mounted_native):
    with pytest.raises(ValueError):
        mounted_native(lanes)


def test_integrated_v2_replay_invokes_fresh_native_each_sample(mounted_native, monkeypatch):
    # Instrument calls, but execute real native OS entropy every time. No seeds,
    # session IDs, shares or handles are exported to demonstrate uniqueness.
    calls = []

    def invoke(n):
        calls.append(n)
        return mounted_native(n)

    monkeypatch.setattr(_native, "puma_ring_product_benchmark", invoke)
    report = benchmark_operator(ReplicatedSecretMultiply(), lanes=4, samples=2,
                                geometry={"primitive": "ring_product"})
    replay = replay_operator_benchmark(report.configuration)
    assert calls == [4, 4, 4, 4]
    assert report.configuration["schema"] == "pllm.operator_benchmark.v2"
    assert report.configuration["geometry"] == {"primitive": "ring_product"}
    assert replay.quality == report.quality
    assert replay.resources == report.resources
    assert report.samples[0].verification_seconds is None


def test_integrated_rejects_caller_inputs_and_other_geometry(mounted_native, monkeypatch):
    monkeypatch.setattr(_native, "puma_ring_product_benchmark", lambda *args: pytest.fail("unexpected native call"))
    for geometry in ({}, {"primitive": "q18"}, {"primitive": "ring_product", "other": 1}):
        with pytest.raises(ConfigurationError):
            benchmark_operator(ReplicatedSecretMultiply(), lanes=4, samples=1, geometry=geometry)
    for inputs in ({}, {"x": [0]}, False):
        with pytest.raises(ConfigurationError):
            benchmark_operator(ReplicatedSecretMultiply(), lanes=4, samples=1,
                               geometry={"primitive": "ring_product"}, inputs=inputs)
