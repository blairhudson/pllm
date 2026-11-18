"""Source-defined tests only: fixture oracle, dispatch admission, optional native.

Oracle perturbations test oracle sensitivity, NOT native fault injection.
"""
import json
import struct

import pytest

from pllm import _native
from pllm.configuration import ConfigurationError
from pllm.metrics import benchmark_operator, replay_operator_benchmark
from pllm.metrics.gkm_primitive import (
    _NUMERIC, _fixture_bits, _oracle, _q11, _rescaled_bits,
)
from pllm.protocols import OpenWeightVerifiableOutsourcing


class IntSubclass(int):
    pass


_SIGNED = {
    2: [33554434, -33554434],
    8: [33554446, -33554446, 33554448, -33554448,
        33554450, -33554450, 33554452, -33554452],
}
_BITS = {
    2: [0x41000000, 0xc1000000],
    8: [0x41000004, 0xc1000004, 0x41000004, 0xc1000004,
        0x41000004, 0xc1000004, 0x41000005, 0xc1000005],
}


def test_literal_binary32_q11_ties_and_integer_before_scale():
    assert [_q11(bits) for bits in (0x3a400000, 0xba400000, 0x3a000000,
                                  0xba000000, 0x46000000)] == [2, -2, 1, -1, 16777216]
    assert [_q11(bits) for bits in (0x3a000000, 0x3a800000, 0x3ac00000, 0x3b000000)] == [1, 2, 3, 4]
    assert [_rescaled_bits(value) for value in (33554434, -33554434)] == _BITS[2]
    assert [_rescaled_bits(value) for value in _SIGNED[8]] == _BITS[8]


@pytest.mark.parametrize("size", [2, 8])
def test_literal_fixture_encoded_inputs_rows_and_outputs(size):
    inputs, rows = _fixture_bits(size)
    encoded_inputs = [_q11(bits) for bits in inputs]
    encoded_rows = [[_q11(bits) for bits in row] for row in rows]
    if size == 2:
        assert inputs == [0x46000000, 0x3a400000]
        assert rows == [[0x3a400000, 0x3a000000], [0xba400000, 0xba000000]]
        assert encoded_inputs == [16777216, 2]
        assert encoded_rows == [[2, 1], [-2, -1]]
    else:
        assert encoded_inputs == [16777216, 2, -2, 2, -2, 2, -2, 2]
        for pair in range(4):
            positive = [2, 1, -1, 1, -1, 1, -1, pair + 1]
            assert encoded_rows[2 * pair] == positive
            assert encoded_rows[2 * pair + 1] == [-value for value in positive]
            assert all(weight * value > 0 for weight, value in zip(positive, encoded_inputs, strict=True))
    assert _oracle(inputs, rows) == (_SIGNED[size], _BITS[size])


@pytest.mark.parametrize("size", [2, 8])
def test_oracle_every_matrix_element_perturbation_is_visible(size):
    inputs, rows = _fixture_bits(size)
    baseline, _ = _oracle(inputs, rows)
    # Every row AND column, including outside top-left 2x2. Oracle-only test.
    for row in range(size):
        for column in range(size):
            changed = [values.copy() for values in rows]
            changed[row][column] ^= 0x80000000
            signed, _ = _oracle(inputs, changed)
            assert signed[row] != baseline[row]
            assert all(signed[index] == baseline[index] for index in range(size) if index != row)


@pytest.mark.parametrize("size", [2, 8])
def test_oracle_every_input_column_perturbation_is_visible(size):
    inputs, rows = _fixture_bits(size)
    baseline, _ = _oracle(inputs, rows)
    for column in range(size):
        changed = inputs.copy()
        changed[column] ^= 0x80000000
        signed, _ = _oracle(changed, rows)
        assert all(actual != before for actual, before in zip(signed, baseline, strict=True))


def _forbid_native(monkeypatch):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail("invalid primitive configuration reached native")

    monkeypatch.setattr(_native, "gkm_primitive_benchmark", forbidden, raising=False)
    return calls


@pytest.mark.parametrize("geometry", [{}, {"size": 2, "extra": 1}, {"size": True},
    {"size": IntSubclass(2)}, {"size": 2.0}, {"size": "2"}, {"size": 0},
    {"size": 4}, {"size": 1 << 100}, [], "size"])
def test_bad_geometry_rejects_before_native(monkeypatch, geometry):
    calls = _forbid_native(monkeypatch)
    with pytest.raises(ConfigurationError):
        benchmark_operator(OpenWeightVerifiableOutsourcing(), lanes=1, samples=1, geometry=geometry)
    assert calls == []


@pytest.mark.parametrize("change", [
    {"lanes": True}, {"lanes": IntSubclass(1)}, {"lanes": 2}, {"lanes": 0},
    {"samples": True}, {"samples": IntSubclass(1)}, {"samples": 0}, {"samples": 17},
    {"inputs": {}}, {"inputs": {"input": [1, 2]}},
])
def test_bad_call_shape_rejects_before_native(monkeypatch, change):
    calls = _forbid_native(monkeypatch)
    with pytest.raises(ConfigurationError):
        benchmark_operator(OpenWeightVerifiableOutsourcing(), **(
            {"lanes": 1, "samples": 1, "geometry": {"size": 2}} | change))
    assert calls == []


@pytest.mark.parametrize("params,geometry", [
    ({}, None), ({"capacity": "decoder"}, {"size": 2}),
    ({"execution": "source_stage_batch_v1"}, {"size": 2}),
    ({"execution": "source_stage_batch_v1"}, None),
])
def test_no_implicit_primitive_or_execution_fallback(monkeypatch, params, geometry):
    calls = _forbid_native(monkeypatch)
    with pytest.raises(ConfigurationError):
        benchmark_operator(OpenWeightVerifiableOutsourcing(**params), lanes=1, samples=1, geometry=geometry)
    assert calls == []


def _stub(monkeypatch, *, corrupt=None):
    calls = []

    def native(size, seeded):
        calls.append((size, seeded))
        signed, bits = _SIGNED[size].copy(), _BITS[size].copy()
        if corrupt == "signed":
            signed[-1] += 1
        if corrupt == "float":
            bits[-1] ^= 1
        metadata = {
            "size": size, "seeded": seeded, "numeric_profile": _NUMERIC,
            "native_implementation_digest": "stub-only-not-native-evidence",
            "native_version": "stub", "public_setup_ns": 0, "issuance_ns": 0,
            "input_sharing_ns": 0, "evaluation_ns": 0, "verification_ns": 0, "online_ns": 0,
            "actual_transport_frames": 0, "protocol_allocation_estimate_bytes": 1000,
            "logical_input_share_payload_estimate_bytes": (8 if seeded else 16) * size,
            "logical_worker_reply_payload_estimate_bytes": 16 * size,
        }
        raw = json.dumps(metadata)
        if corrupt == "metadata":
            raw = " " * 16385
        return struct.pack(f"<{size}q", *signed), struct.pack(f"<{size}I", *bits), raw

    monkeypatch.setattr(_native, "gkm_primitive_benchmark", native, raising=False)
    return calls


@pytest.mark.parametrize("sharing", ["full", "seeded"])
@pytest.mark.parametrize("size", [2, 8])
def test_stub_report_serialization_and_fresh_replay(monkeypatch, sharing, size):
    calls = _stub(monkeypatch)
    component = OpenWeightVerifiableOutsourcing(sharing=sharing)
    report = benchmark_operator(component, lanes=1, samples=2, geometry={"size": size})
    replay = replay_operator_benchmark(report.configuration)
    assert calls == [(size, sharing == "seeded")] * 4
    assert replay.configuration_digest == report.configuration_digest
    assert report.configuration == {
        "schema": "pllm.operator_benchmark.v2", "component": component.to_spec(),
        "lanes": 1, "samples": 2, "geometry": {"size": size},
    }
    assert "capacity" not in report.configuration["component"]["params"]
    assert report.quality.exact_integer_outputs == 2 * size
    assert "binary32 bits compared" in report.quality.float_reference
    assert report.resources.protocol_allocation_estimate_bytes == 525288
    assert report.resources.peer_frame_bytes == 0
    assert report.resources.raw_key_payload_bytes_per_party == (0, 0)
    assert report.resources.client_mask_payload_estimate_bytes == (8 if sharing == "seeded" else 16) * size
    serialized = json.loads(report.to_json())
    assert serialized["full_wire_bytes"] is None
    assert serialized["peak_memory_bytes"] is None
    assert serialized["whole_model_executable"] is False
    assert serialized["independent_role_transport"] is False
    assert any("BOUNDED public Q11 linear-core fixture" in value for value in serialized["limitations"])
    assert all(name not in serialized for name in ("outputs", "signed_outputs", "input_hash"))
    mutated = report.configuration
    mutated["geometry"]["size"] = 8 if size == 2 else 2
    assert report.configuration["geometry"]["size"] == size


@pytest.mark.parametrize("corrupt", ["signed", "float", "metadata"])
def test_stub_runner_checks_both_outputs_and_metadata_bound(monkeypatch, corrupt):
    _stub(monkeypatch, corrupt=corrupt)
    with pytest.raises(RuntimeError):
        benchmark_operator(OpenWeightVerifiableOutsourcing(), lanes=1, samples=1, geometry={"size": 8})


_native_available = pytest.mark.skipif(
    not hasattr(_native, "gkm_primitive_benchmark"), reason="requires installed native primitive wrapper")


@_native_available
@pytest.mark.parametrize("seeded", [False, True])
@pytest.mark.parametrize("size", [2, 8])
def test_native_exact_signed_and_float_bits_with_fresh_calls(size, seeded):
    for _ in range(2):
        signed, floats, raw = _native.gkm_primitive_benchmark(size, seeded)
        assert list(struct.unpack(f"<{size}q", signed)) == _SIGNED[size]
        assert list(struct.unpack(f"<{size}I", floats)) == _BITS[size]
        assert len(raw) <= 16384
        metadata = json.loads(raw)
        assert metadata["actual_transport_frames"] == 0
        assert metadata["native_output_buffer_bytes"] == 12 * size
        assert metadata["python_output_copy_bytes"] == 12 * size
        assert metadata["source_backing_bytes_in_core_quote"] == 2 * size * size + 16 * size + 4
        assert metadata["protocol_allocation_estimate_bytes"] == (
            metadata["core_publication_quote_bytes"] + metadata["wrapper_workspace_quote_bytes"] + 24 * size)


@_native_available
@pytest.mark.parametrize("sharing", ["full", "seeded"])
@pytest.mark.parametrize("size", [2, 8])
def test_native_report_replay_exact_profile_and_scope(sharing, size):
    report = benchmark_operator(OpenWeightVerifiableOutsourcing(sharing=sharing),
                                lanes=1, samples=1, geometry={"size": size})
    replay = replay_operator_benchmark(report.configuration)
    assert replay.configuration_digest == report.configuration_digest
    assert replay.numeric_contract_digest == report.numeric_contract_digest
    assert replay.native_implementation_digest == report.native_implementation_digest
    assert replay.resources == report.resources
    assert replay.quality == report.quality
    assert report.quality.exact_integer_outputs == size
    sample = report.samples[0]
    assert sample.online_seconds >= sample.input_sharing_seconds
    assert sample.evaluation_seconds is not None
    assert sample.verification_seconds is not None
    assert sample.native_call_process_cpu_seconds >= 0
    assert json.loads(report.to_json())["privacy_reviewed"] is False


@_native_available
@pytest.mark.parametrize("size,seeded", [
    (True, False), (IntSubclass(2), False), (2.0, False), ("2", False),
    (None, False), (4, False), (-2, False), (1 << 100, False),
    (2, 0), (2, 1), (2, "full"), (2, None),
])
def test_native_strict_exact_scalar_boundary(size, seeded):
    with pytest.raises((ValueError, TypeError, OverflowError)):
        _native.gkm_primitive_benchmark(size, seeded)
