"""Source-defined tests; execution needs a separately authorized rebuilt wheel."""
from decimal import Decimal, localcontext
import json
import math
import struct

import pytest

from pllm import _native
from pllm.configuration import ComponentRef, ConfigurationError
from pllm.metrics import benchmark_operator, replay_operator_benchmark
from pllm.metrics import operator_benchmarks as common
from pllm.metrics import polynomial_reference as adapter
from pllm.operators import PolynomialSoftmaxReference


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _configuration():
    return {"schema": "pllm.operator_benchmark.v2", "component": PolynomialSoftmaxReference().to_spec(),
            "lanes": 1, "samples": 3, "geometry": {"width": 4}}


@pytest.mark.parametrize("scores", [(-16, -2, 0, 16), (-16,), (16,), (0, 0, 0, 0), (-16, -16, 16, 16)])
def test_decimal_direct_power_oracle_and_fixed_error_bound(scores):
    # Separate literal transcription, not a Native export nor adapter constant.
    literals = (9.9999e-1, 9.9999e-1, 5.0002e-1, 1.6667e-1, 4.1653e-2, 8.3316e-3,
                1.3920e-3, 1.9871e-4, 2.4471e-5, 2.7286e-6, 2.9466e-7, 2.6438e-8,
                1.4896e-9, 1.2104e-10, 2.0777e-11, 1.3376e-12)
    with localcontext() as context:
        context.prec = 80
        c = tuple(Decimal.from_float(x) for x in literals)
        half = Decimal("0.5")
        absolute_sum = sum(abs(value) * half ** i for i, value in enumerate(c))
        assert absolute_sum < Decimal("1.65")
        assert c[0] - sum(abs(value) * half ** i for i, value in enumerate(c[1:], 1)) > Decimal(".35")
        gamma32 = 32 * Decimal(2) ** -53 / (1 - 32 * Decimal(2) ** -53)
        error = gamma32 * absolute_sum / Decimal(".35")
        assert error < Decimal("2e-14")
        error = 2 * error + Decimal("1e-14")
        for _ in range(5):
            error = 4 * error + Decimal("1e-14")
        assert error < Decimal("1e-9")
        assert error + Decimal(2) ** -24 < Decimal(2) ** -23
        values = []
        for score in scores:
            y = Decimal(score) / 32
            monomials = [c[0]] + [c[i] * y ** i for i in range(1, 16)]
            values.append(sum(monomials) ** 32)
        expected = tuple(value / sum(values) for value in values)
        actual, exact = adapter._oracle(scores)
        assert actual == expected
        assert abs(sum(actual) - 1) < Decimal("1e-75")
        assert all(0 <= x <= 1 for x in actual + exact)
        assert adapter._TOLERANCE == 2 ** -23


@pytest.mark.parametrize("scores", [(), (True,), (float("nan"),), (float("inf"),),
                                   (16.01,), (-16.01,), (0,) * 5, ("0",)])
def test_oracle_rejects_invalid_domain(scores):
    with pytest.raises(ConfigurationError):
        adapter._oracle(scores)


@pytest.mark.parametrize("change", [
    {"lanes": True}, {"lanes": 4}, {"samples": True}, {"samples": 1},
    {"geometry": {}}, {"geometry": {"width": True}}, {"geometry": {"width": 5}},
    {"geometry": {"width": 4, "extra": 0}}, {"inputs": {}}, {"inputs": {"scores": [-16, -2, 0, 16]}},
])
def test_strict_admission_precedes_probe_fingerprint_and_oracle(monkeypatch, change):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid configuration reached material or Native probe")

    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight", forbidden, raising=False)
    monkeypatch.setattr(_native, "polynomial_softmax_reference_benchmark", forbidden, raising=False)
    monkeypatch.setattr(adapter, "_oracle", forbidden)
    monkeypatch.setattr(adapter, "_sdk_digest", forbidden)
    with pytest.raises(ConfigurationError):
        benchmark_operator(PolynomialSoftmaxReference(), **({"lanes": 1, "samples": 3} | change))


@pytest.mark.parametrize("change", [
    {"schema": "pllm.operator_benchmark.v1", "geometry": None}, {"extra": 1},
    {"geometry": {}}, {"geometry": {"width": True}}, {"lanes": True}, {"samples": 2},
    {"component": {"component": "pllm/polynomial-softmax-reference/v1", "params": {"mode": True}}},
])
def test_replay_refusal_precedes_native(monkeypatch, change):
    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight",
                        lambda: pytest.fail("invalid replay reached probe"), raising=False)
    config = _configuration() | change
    if config.get("geometry", False) is None:
        config.pop("geometry")
    with pytest.raises(ConfigurationError):
        replay_operator_benchmark(config)


@pytest.mark.parametrize("outputs", [None, [], [0.0] * 3, [0.0] * 5, (0.0,) * 4,
                                    ["0", 0.0, 0.0, 1.0], [True, 0.0, 0.0, 1.0],
                                    [float("nan"), 0.0, 0.0, 1.0], [float("inf"), 0.0, 0.0, 1.0],
                                    [-1e-12, 0.0, 0.0, 1.0], [0.0] * 4])
def test_malformed_nonfinite_negative_or_inaccurate_outputs_refuse(outputs):
    expected, _ = adapter._oracle()
    with pytest.raises(RuntimeError):
        adapter._decode((outputs, "a" * 64), "a" * 64, expected)


def test_native_errors_and_missing_exports_propagate_identity(monkeypatch):
    monkeypatch.setattr(adapter, "_sdk_digest", lambda name: "b" * 64)
    error = ValueError("core coefficient bits changed")

    def fail():
        raise error

    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight", fail, raising=False)
    with pytest.raises(ValueError) as caught:
        benchmark_operator(PolynomialSoftmaxReference(), lanes=1)
    assert caught.value is error
    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight", lambda: ("a" * 64, 65536))
    error = AttributeError("Native module missing polynomial benchmark export")
    monkeypatch.setattr(_native, "polynomial_softmax_reference_benchmark", fail, raising=False)
    with pytest.raises(AttributeError) as caught:
        benchmark_operator(PolynomialSoftmaxReference(), lanes=1)
    assert caught.value is error


@pytest.mark.parametrize("probe", [None, (), ("a" * 64,), ("a" * 64, True),
                                  ("a" * 64, 1), ("bad", 65536), ("A" * 64, 65536)])
def test_bounded_preflight_rejects_before_fingerprint_or_oracle(monkeypatch, probe):
    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight", lambda: probe, raising=False)
    monkeypatch.setattr(adapter, "_sdk_digest", lambda name: pytest.fail("invalid probe reached fingerprint"))
    monkeypatch.setattr(adapter, "_oracle", lambda: pytest.fail("invalid probe reached oracle"))
    with pytest.raises(RuntimeError):
        benchmark_operator(PolynomialSoftmaxReference(), lanes=1)


@pytest.mark.parametrize("result", [None, (), ([0.0] * 4,), ([0.0] * 4, "bad"),
                                   ([0.0] * 4, "b" * 64)])
def test_native_framing_and_digest_refuse(result):
    expected, _ = adapter._oracle()
    with pytest.raises(RuntimeError):
        adapter._decode(result, "a" * 64, expected)


def test_common_dispatch_replay_and_twelve_position_report(monkeypatch):
    calls = []
    expected, _ = adapter._oracle()

    def probe():
        calls.append("probe")
        return "a" * 64, 65536

    def sdk(name):
        assert name == "polynomial_reference.py"
        calls.append("fingerprint")
        return "b" * 64

    def native():
        calls.append("evaluate")
        return [_f32(x) for x in expected], "a" * 64

    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight", probe, raising=False)
    monkeypatch.setattr(_native, "polynomial_softmax_reference_benchmark", native, raising=False)
    monkeypatch.setattr(adapter, "_sdk_digest", sdk)
    first = benchmark_operator(PolynomialSoftmaxReference(), lanes=1, geometry={"width": 4})
    assert calls == ["probe", "fingerprint", "evaluate", "evaluate", "evaluate"]
    replay = replay_operator_benchmark(first.configuration)
    assert replay.configuration == first.configuration == _configuration()
    assert replay.configuration_digest == first.configuration_digest
    assert first.quality.checked_outputs == first.quality.outputs_within_tolerance == 12
    assert first.quality.exact_integer_outputs == 0
    assert first.quality.absolute_tolerance == 2 ** -23
    assert first.quality.maximum_profile_absolute_error <= 2 ** -23
    assert first.quality.maximum_absolute_error >= 0  # EXP error is descriptive, not a gate.
    assert len(first.samples) == 3
    assert first.resources.protocol_allocation_estimate_bytes == 5_832_704
    document = json.loads(first.to_json())
    assert document["paper_coverage"] == "component-reference"
    assert document["full_wire_bytes"] is None and document["peak_memory_bytes"] is None
    assert not document["whole_model_executable"] and not document["privacy_reviewed"]


def test_sdk_fingerprint_covers_transitive_code_and_stream_caps(monkeypatch, tmp_path):
    root = tmp_path / "pllm"
    root.mkdir()
    paths = ("__init__.py", "configuration.py", "operators/__init__.py", "operators/__init__.pyi",
             "components/__init__.py", "metrics/operator_benchmarks.py", "metrics/polynomial_reference.py")
    for name in paths:
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"# source\n")
    monkeypatch.setattr(common, "files", lambda package: root)
    baseline = common._sdk_digest("polynomial_reference.py")
    for name in paths:
        path = root / name
        path.write_bytes(b"# changed\n")
        assert common._sdk_digest("polynomial_reference.py") != baseline
        path.write_bytes(b"# source\n")
    oversized = root / "too_big.py"
    oversized.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(ConfigurationError, match="fixed bounds"):
        common._sdk_digest("polynomial_reference.py")


def test_actual_native_fixture_and_digest_match_independent_oracle():
    # Requires separately built Native hooks; no skip/fallback to stale wheel.
    identity, workspace = _native.polynomial_softmax_reference_preflight()
    assert workspace == 65536
    expected, _ = adapter._oracle()
    outputs, errors = adapter._decode(_native.polynomial_softmax_reference_benchmark(), identity, expected)
    assert len(outputs) == 4 and max(errors) <= 2 ** -23
    assert math.isclose(sum(outputs), 1.0, abs_tol=4 * 2 ** -23)


def test_forged_component_params_refuse_before_probe(monkeypatch):
    monkeypatch.setattr(_native, "polynomial_softmax_reference_preflight",
                        lambda: pytest.fail("forged component reached probe"), raising=False)
    for params in ({"mode": True}, {"mode": "normalized_squaring", "extra": 1}):
        with pytest.raises(ConfigurationError):
            benchmark_operator(ComponentRef("pllm/polynomial-softmax-reference/v1", params), lanes=1)
