"""Fixed public numeric fixture, not signed-i8 RAA or a production profile.

Unmounted until the sole integration writer registers the component, runner,
native function and digest declaration resources. No native quantizer is an
oracle. One sample is exactly one complete 128x128 matvec.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import struct
import time

from pllm.configuration import ConfigurationError
from .operator_benchmarks import (
    _OperatorBenchmark, _sdk_digest, OperatorBenchmarkQuality,
    OperatorBenchmarkReport, OperatorBenchmarkResources, OperatorBenchmarkSample,
)

_FIELD = 2_013_265_921
_N = 128
_FIXTURE_FORMULA_VERSION = 1
_METADATA_BOUND = 4096
_NUMERIC = (
    "field-float-linear.fixture-v1.e4m3fn-positive-bf16-scale-or-direct-bf16."
    "q8-rne.babybear.centered-div65536-direct-bf16"
)
# Integration must add this declaration owner to the common SDK digest helper.
_SDK_DIGEST_SOURCES = (("pllm.operators", "__init__.py"),)


def _mode(value: object) -> str:
    if type(value) is not str or value not in ("fp8", "bf16"):
        raise ConfigurationError("mode must be exact literal fp8 or bf16")
    return value


def _rne(value: Fraction) -> int:
    quotient, remainder = divmod(value.numerator, value.denominator)
    return quotient + int(2 * remainder > value.denominator or
                          (2 * remainder == value.denominator and quotient % 2 == 1))


def _dyadic(coefficient: int, exponent: int) -> Fraction:
    return Fraction(coefficient << exponent) if exponent >= 0 else Fraction(coefficient, 1 << -exponent)


def _bf16(word: int) -> Fraction:
    exponent, fraction = (word >> 7) & 255, word & 127
    if exponent == 255:
        raise ValueError("nonfinite BF16 oracle input")
    value = _dyadic(fraction if exponent == 0 else 128 + fraction,
                    -133 if exponent == 0 else exponent - 134)
    return -value if word & 0x8000 else value


def _fp8(byte: int) -> Fraction:
    exponent, fraction = (byte >> 3) & 15, byte & 7
    if exponent == 15 and fraction == 7:
        raise ValueError("nonfinite E4M3FN oracle input")
    value = _dyadic(fraction if exponent == 0 else 8 + fraction,
                    -9 if exponent == 0 else exponent - 10)
    return -value if byte & 128 else value


def _reply_bits(residue: int) -> int:
    """Direct rational -> BF16 RNE, no binary32 intermediate/double rounding."""
    if not 0 <= residue < _FIELD:
        raise ValueError("noncanonical field oracle input")
    centered = residue if residue <= (_FIELD - 1) // 2 else residue - _FIELD
    if centered == 0:
        return 0
    value = Fraction(abs(centered), 65536)
    # Locate the exact normal binade by rational comparisons, independent of
    # native leading-bit/integer conversion implementation.
    exponent = 0
    while value < _dyadic(1, exponent):
        exponent -= 1
    while value >= _dyadic(1, exponent + 1):
        exponent += 1
    significand = _rne(value / _dyadic(1, exponent - 7))
    if significand == 256:
        significand, exponent = 128, exponent + 1
    if not -126 <= exponent <= 127:
        raise ValueError("canonical field reply must be BF16 normal")
    return (int(centered < 0) << 15) | ((exponent + 127) << 7) | (significand - 128)


def _input_word(column: int) -> int:
    return (0x3f00 if column % 3 == 0 else 0x3f80) | (0x8000 if (column + column // 7) % 2 else 0)


def _coefficient_word(mode: str, row: int, column: int) -> int:
    half = (row + 2 * column) % 3 == 0
    negative = (row + column // 3 + row * column) % 2 == 1
    if mode == "fp8":
        return (0x30 if half else 0x38) | (0x80 if negative else 0)
    return (0x3f00 if half else 0x3f80) | (0x8000 if negative else 0)


def _oracle(mode: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Formula v1: stream coefficients, exact promotion/Q8, unbounded dots."""
    mode = _mode(mode)
    inputs = tuple(_rne(256 * _bf16(_input_word(c))) for c in range(_N))
    fields = []
    for row in range(_N):
        dot = 0
        for column, value in enumerate(inputs):
            word = _coefficient_word(mode, row, column)
            # E4M3FN * BF16 0.5 is exactly representable in binary32 for this
            # bounded fixture. No binary32 bridge or native helper is needed.
            weight = _fp8(word) * _bf16(0x3f00) if mode == "fp8" else _bf16(word)
            dot += _rne(256 * weight) * value
        if abs(dot) > 8_388_608:
            raise RuntimeError("fixture-only absolute dot bound violated")
        fields.append(dot % _FIELD)
    return tuple(fields), tuple(_reply_bits(value) for value in fields)


def _decode_result(result: object, mode: str, expected: tuple) -> tuple[dict, dict]:
    if type(result) is not tuple or len(result) != 3:
        raise RuntimeError("field-float fixture returned invalid framing")
    fields, bf16, raw = result
    if (type(fields) is not bytes or len(fields) != 512 or
            type(bf16) is not bytes or len(bf16) != 256 or
            type(raw) is not str or len(raw) > _METADATA_BOUND):
        raise RuntimeError("field-float fixture returned invalid bounded output framing")
    if (struct.unpack("<128I", fields), struct.unpack("<128H", bf16)) != expected:
        raise RuntimeError("field-float fixture differs from independent field/BF16-bit oracle")
    metadata = json.loads(raw)
    if type(metadata) is not dict:
        raise RuntimeError("field-float fixture metadata must be an object")
    fixed = {
        "mode": mode, "rows": 128, "columns": 128, "outputs": 128,
        "fixture_formula_version": _FIXTURE_FORMULA_VERSION, "numeric_profile": _NUMERIC,
        "input_preparation_work": 384, "session_required_work": 263680,
        "bands": 64, "windows": 128, "maximum_staged_coefficients": 128,
        "fixture_absolute_dot_bound": 8388608, "nominal_numeric_buffer_bytes": 3850,
        "native_serialization_bytes_in_workspace": 768, "python_output_copy_bytes": 768,
        "metadata_bound_bytes": _METADATA_BOUND, "actual_transport_frames": 0,
        "metadata_overlap_estimate_bytes": 5 * _METADATA_BOUND,
        "metadata_construction_estimate_bytes": _METADATA_BOUND,
    }
    if any(type(metadata.get(k)) is not type(v) or metadata.get(k) != v for k, v in fixed.items()):
        raise RuntimeError("field-float fixture topology/numeric contract mismatch")
    timings = {}
    for name in ("public_setup_seconds", "evaluation_seconds", "finish_seconds"):
        value = metadata.pop(name, None)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise RuntimeError("field-float fixture returned invalid timing")
        timings[name] = value
    workspace = metadata.get("workspace_including_serialization_bytes")
    if type(workspace) is not int or workspace < 3850 + 768:
        raise RuntimeError("field-float fixture omitted private workspace")
    if metadata.get("protocol_allocation_estimate_bytes") != workspace + 768 + 6 * _METADATA_BOUND:
        raise RuntimeError("field-float fixture allocation estimate mismatch")
    digest = metadata.get("native_implementation_digest")
    if type(digest) is not str or not digest or len(digest) > 256:
        raise RuntimeError("field-float fixture omitted implementation digest")
    return metadata, timings


@dataclass(frozen=True, slots=True)
class _FieldFloatLinearBenchmark(_OperatorBenchmark):
    def __post_init__(self) -> None:
        _OperatorBenchmark.__post_init__(self)
        if type(self.lanes) is not int or self.lanes != 128:
            raise ConfigurationError("field-float linear requires exact int lanes=128")
        if set(self.component.params) != {"mode"}:
            raise ConfigurationError("field-float linear requires only mode")
        _mode(self.component.params["mode"])

    def to_dict(self) -> dict:
        return {**_OperatorBenchmark.to_dict(self), "schema": "pllm.operator_benchmark.v2",
                "geometry": {"rows": 128, "columns": 128}}

    def run(self, *, inputs=None, geometry=None) -> OperatorBenchmarkReport:
        # Public dispatch must reject supplied inputs/geometry, INCLUDING empty
        # collections, before passing through here. Replay's fixed v2 geometry
        # belongs to configuration validation, not caller-supplied geometry.
        if inputs is not None or geometry is not None:
            raise ConfigurationError("field-float linear accepts only its fixed public fixture")
        mode = _mode(self.component.params["mode"])
        from pllm import _native

        expected = _oracle(mode)
        # Same ordinary warmup pattern: fresh invocation, validated but untimed.
        resources, _ = _decode_result(_native.field_float_linear_benchmark(mode), mode, expected)
        samples = []
        for _ in range(self.samples):
            wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
            result = _native.field_float_linear_benchmark(mode)
            cpu = (time.process_time_ns() - cpu_start) / 1e9
            wall = (time.perf_counter_ns() - wall_start) / 1e9
            measured, timings = _decode_result(result, mode, expected)
            if measured != resources:
                raise RuntimeError("field-float fixture resources changed across fresh invocations")
            samples.append(OperatorBenchmarkSample(
                issuance_seconds=0.0, online_seconds=wall, clear_seconds=0.0,
                native_call_process_cpu_seconds=cpu, peer_frame_bytes_by_phase=(),
                public_setup_seconds=timings["public_setup_seconds"],
                evaluation_seconds=timings["evaluation_seconds"], verification_seconds=None,
            ))
        count = 128 * self.samples
        return OperatorBenchmarkReport(
            method="field-float-linear-public-numeric-fixture",
            configuration_json=json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
            configuration_digest=self.digest,
            numeric_contract_digest=hashlib.sha256(_NUMERIC.encode()).hexdigest(),
            native_implementation_digest=resources["native_implementation_digest"],
            sdk_implementation_digest=_sdk_digest("field_float_linear.py"),
            input_source="fixed-public-formula-v1-bf16-input-and-fp8-or-bf16-coefficients",
            resources=OperatorBenchmarkResources(
                raw_key_payload_bytes_per_party=(0, 0), raw_key_payload_bits_per_party=(0, 0),
                peer_frame_bytes_by_direction=(0, 0), peer_payload_bits=0, peer_rounds=0,
                public_table_bytes_per_party=0,
                protocol_allocation_estimate_bytes=resources["protocol_allocation_estimate_bytes"],
                client_mask_payload_estimate_bytes=0, client_entry_exit_payload_estimate_bytes=0,
                role_names=("local_numeric_reference", "no_remote_role"),
                public_metadata_bytes_estimate=_METADATA_BOUND,
            ),
            quality=OperatorBenchmarkQuality(
                count, count, "Independent exact dyadic promotion/Q8 RNE; unbounded dot modulo BabyBear; direct centered rational-to-BF16 bits",
                0.0, 0.0, count, 0,
            ),
            samples=tuple(samples), citations=(), environment=(),
            limitations=(
                "Conditional public numeric FP8/BF16 fixture ONLY; not signed-i8 RAA, cryptographic Maverick verification, source authentication, whole-graph/trained-model/security or production eligibility",
                "FP8 E4M3FN coefficients use explicit positive BF16 0.5 original-block scale; BF16 coefficients import directly without scaling/reencoding",
                "Fixture-only 128*256**2=8388608 centered no-wrap bound, NOT a universal no-wrap certificate",
                "Fresh invocation state per warmup/sample/replay, NOT fresh one-use MPC material; common report scope wording does not imply MPC material here",
                "Zero communication/key/material fields mean LOCAL NUMERIC reference only; actual deployment wire unknown, no transport implemented",
                "Setup is input fixture/preparation; evaluation is fused coefficient import plus ordered contraction including band setup/finish; no invented subtraction or verification timing",
                "Native finish_seconds includes final session finish and serialization; no separate optional report field yet; whole-call wall and process CPU include cleanup, digest, metadata and Python byte copies",
                "Whole-call wall overlaps setup/evaluation/finish: do not add phase times; process CPU is whole native call, not a fabricated phase sum",
                "3850B nominal numeric baseline; actual Workspace size includes source enum alignment and 768B serialization; estimate adds 768B accepted Python copies, 4096B metadata construction plus 5*4096B Rust/Python overlap",
                "Estimate excludes allocator headers, Python runner/oracle/JSON/report objects, code/digest caches and transient digest construction, stack owner handles; NOT full-wrapper 64MiB or peak/RSS proof",
                "Wrapper wipes full private buffers on success/error/drop/unwind; accepted public Python bytes survive; no cryptographic erasure claim",
                "Core work quote/check precedes wrapper buffer growth; input preparation 384 separate from session 263680; actual core band deductions unchanged, no OriginalSource prepayment/cap/rate claim",
                "Exact zero error measures field/BF16-bit profile parity, not unquantized model accuracy; diagnostics deferred",
            ),
        )
