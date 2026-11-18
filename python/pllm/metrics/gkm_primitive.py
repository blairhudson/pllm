"""Bounded public Q11 linear-core fixture; independent integer/bit oracle.

One process, local workers and trusted publisher. Dummy zero table is publication
infrastructure only: no lookup performance, checkpoint, trained model, full GKM,
production security, RSS or full-wire qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import struct
import time

from pllm.configuration import ConfigurationError
from .operator_benchmarks import (
    _OperatorBenchmark, _sdk_digest, OperatorBenchmarkQuality,
    OperatorBenchmarkReport, OperatorBenchmarkResources, OperatorBenchmarkSample,
)

_NUMERIC = (
    "gkm.nearest-even.2048.i16.ring64.signed.f32-before-div22."
    "le-finite-f32.sha256.secp256k1.v1"
)
_SCOPE = "BOUNDED public Q11 linear-core fixture; ONE PROCESS local workers/trusted publisher"
_METADATA_BOUND = 16_384
# Separate conservative allowance for bounded Python JSON/validation/report
# construction, including temporary decoded integers and output comparisons.
# Ordinary report retention across samples is not a core publication debit.
_PYTHON_WORKSPACE_QUOTE = 524_288


def _round_ratio_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    return quotient + (2 * remainder > denominator or
                       (2 * remainder == denominator and quotient % 2 == 1))


def _q11(bits: int) -> int:
    """Decode binary32 dyadic, scale by 2**11, integer-only nearest-even."""
    exponent = (bits >> 23) & 255
    if exponent == 255:
        raise ValueError("nonfinite oracle input")
    mantissa = (bits & 0x7fffff) | (0x800000 if exponent else 0)
    power = (exponent - 127 - 23 if exponent else -149) + 11
    magnitude = (mantissa << power if power >= 0 else
                 _round_ratio_even(mantissa, 1 << -power))
    return -magnitude if bits >> 31 else magnitude


def _rescaled_bits(value: int) -> int:
    """Integer-to-binary32 RNE FIRST, then exact exponent decrement by 22.

    Fixture results are normal, nonzero binary32. No Python float conversion,
    production encoder, native arithmetic helper or model library is an oracle.
    """
    if value == 0:
        return 0
    magnitude = abs(value)
    exponent = magnitude.bit_length() - 1
    shift = max(0, exponent - 23)
    significand = _round_ratio_even(magnitude, 1 << shift)
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    significand <<= max(0, 23 - exponent)
    biased = exponent - 22 + 127
    if not 1 <= biased <= 254:
        raise ValueError("oracle fixture must produce normal binary32")
    return ((int(value < 0) << 31) | (biased << 23) |
            (significand & 0x7fffff))


def _fixture_bits(size: int) -> tuple[list[int], list[list[int]]]:
    if type(size) is not int or size not in (2, 8):
        raise ConfigurationError("GKM primitive size must be exact int 2 or 8")
    if size == 2:
        return [0x46000000, 0x3a400000], [
            [0x3a400000, 0x3a000000], [0xba400000, 0xba000000],
        ]
    inputs = [0x46000000, 0x3a400000, 0xba400000, 0x3a400000,
              0xba400000, 0x3a400000, 0xba400000, 0x3a400000]
    rows = []
    for last in (0x3a000000, 0x3a800000, 0x3ac00000, 0x3b000000):
        row = [0x3a400000, 0x3a000000, 0xba000000, 0x3a000000,
               0xba000000, 0x3a000000, 0xba000000, last]
        rows.extend((row, [bits ^ 0x80000000 for bits in row]))
    return inputs, rows


def _oracle(input_bits: list[int], matrix_bits: list[list[int]]) -> tuple[list[int], list[int]]:
    inputs = [_q11(bits) for bits in input_bits]
    signed = [sum(_q11(weight) * value for weight, value in zip(row, inputs, strict=True))
              for row in matrix_bits]
    return signed, [_rescaled_bits(value) for value in signed]


@dataclass(frozen=True, slots=True)
class _GkmPrimitiveBenchmark(_OperatorBenchmark):
    size: int = 2

    def __post_init__(self) -> None:
        # Explicit base call avoids zero-argument super with slots dataclasses.
        _OperatorBenchmark.__post_init__(self)
        if type(self.lanes) is not int or self.lanes != 1:
            raise ConfigurationError("GKM primitive requires exact int lanes=1")
        if type(self.size) is not int or self.size not in (2, 8):
            raise ConfigurationError("GKM primitive size must be exact int 2 or 8")
        if "capacity" in self.component.params or self.component.params.get("execution") is not None:
            raise ConfigurationError("GKM primitive requires omitted capacity and execution")

    def to_dict(self) -> dict:
        return {**_OperatorBenchmark.to_dict(self), "schema": "pllm.operator_benchmark.v2",
                "geometry": {"size": self.size}}

    def run(self) -> OperatorBenchmarkReport:
        # All configuration validation happened before native access.
        from pllm import _native

        expected_signed, expected_bits = _oracle(*_fixture_bits(self.size))
        seeded = self.component.params["sharing"] == "seeded"
        samples = []
        resources = None
        for _ in range(self.samples):
            wall_start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
            signed, floats, raw = _native.gkm_primitive_benchmark(self.size, seeded)
            call_wall = time.perf_counter_ns() - wall_start
            cpu = (time.process_time_ns() - cpu_start) / 1e9
            if (type(signed) is not bytes or type(floats) is not bytes or
                    type(raw) is not str or len(raw) > _METADATA_BOUND or
                    len(signed) != 8 * self.size or len(floats) != 4 * self.size):
                raise RuntimeError("GKM primitive returned invalid bounded output framing")
            measured = json.loads(raw)
            if (list(struct.unpack(f"<{self.size}q", signed)) != expected_signed or
                    list(struct.unpack(f"<{self.size}I", floats)) != expected_bits):
                raise RuntimeError("GKM primitive differs from independent signed-i64/binary32-bit oracle")
            if (measured["size"] != self.size or measured["seeded"] is not seeded or
                    measured["numeric_profile"] != _NUMERIC or
                    measured["actual_transport_frames"] != 0):
                raise RuntimeError("GKM primitive topology or numeric profile mismatch")
            timing_names = ("public_setup_ns", "issuance_ns", "input_sharing_ns",
                            "evaluation_ns", "verification_ns", "online_ns")
            timings = {name: measured.pop(name) for name in timing_names}
            if any(type(value) is not int or value < 0 for value in timings.values()):
                raise RuntimeError("GKM primitive returned invalid timing")
            if resources is not None and measured != resources:
                raise RuntimeError("GKM primitive topology changed between fresh samples")
            resources = measured
            # Native online_ns ends after accepted Python output-byte copies.
            # Outer wall minus disjoint setup/issuance additionally includes
            # metadata serialization/publication, wrapper entry and digest work.
            online_ns = max(timings["online_ns"], call_wall - timings["public_setup_ns"] - timings["issuance_ns"])
            samples.append(OperatorBenchmarkSample(
                issuance_seconds=timings["issuance_ns"] / 1e9,
                online_seconds=online_ns / 1e9, clear_seconds=0.0,
                native_call_process_cpu_seconds=cpu, peer_frame_bytes_by_phase=(),
                public_setup_seconds=timings["public_setup_ns"] / 1e9,
                input_sharing_seconds=timings["input_sharing_ns"] / 1e9,
                evaluation_seconds=timings["evaluation_ns"] / 1e9,
                verification_seconds=timings["verification_ns"] / 1e9,
            ))
        assert resources is not None
        return OperatorBenchmarkReport(
            method="gkm-public-q11-linear-core-fixture",
            configuration_json=json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
            configuration_digest=self.digest,
            numeric_contract_digest=hashlib.sha256(_NUMERIC.encode()).hexdigest(),
            native_implementation_digest=resources["native_implementation_digest"],
            sdk_implementation_digest=_sdk_digest("gkm_primitive.py"),
            input_source="fixed-public-binary32-boundary-fixture",
            resources=OperatorBenchmarkResources(
                # No worker-key serialization occurs. Publication commitment
                # points are not keys. Opaque seeded owner size is not invented.
                raw_key_payload_bytes_per_party=(0, 0), raw_key_payload_bits_per_party=(0, 0),
                peer_frame_bytes_by_direction=(0, 0), peer_payload_bits=0, peer_rounds=0,
                public_table_bytes_per_party=0,
                protocol_allocation_estimate_bytes=(resources["protocol_allocation_estimate_bytes"] +
                                                    _PYTHON_WORKSPACE_QUOTE),
                client_mask_payload_estimate_bytes=resources["logical_input_share_payload_estimate_bytes"],
                client_entry_exit_payload_estimate_bytes=(
                    resources["logical_input_share_payload_estimate_bytes"] +
                    resources["logical_worker_reply_payload_estimate_bytes"]),
                role_names=("local_worker_zero", "local_worker_one"),
                public_metadata_bytes_estimate=_METADATA_BOUND,
            ),
            quality=OperatorBenchmarkQuality(
                self.size * self.samples, self.size * self.samples,
                "Independent exact binary32 dyadic/Q11 RNE, unbounded integer dot; integer-bit RN32 then exponent -22; signed-i64 AND binary32 bits compared",
                0.0, 0.0, self.size * self.samples, 0,
            ),
            samples=tuple(samples), citations=(), environment=(),
            limitations=(
                _SCOPE,
                "No lookup/table performance: one dummy 1x1 zero table is publication infrastructure only (4 bytes, once in source backing)",
                "No source checkpoint, trained model, full GKM/paper execution or production-security qualification",
                "Local trusted publisher digest pin is not remote publisher authentication",
                "Fresh publication/client/window/material every sample and replay; core process/window ledgers, burns and poison/drop rules unchanged",
                "PublicationResources.for_shapes is a quote, not reservation/debit; bounded standalone matrix/table construction precedes publish reservation",
                "Allocation estimate = core publication quote (source backing once) + 262144 native wrapper workspace + native output 12n + Python output copy 12n + separate Python JSON/validation/report workspace quote 524288; not measured peak/RSS",
                "Native wrapper workspace includes fixed fixture stack bound 1024 and bounded metadata Rust/Python overlap 5*16384; Python workspace additionally covers JSON parsing/comparison temporaries and report construction; allocator headers and retained reports across calls excluded",
                "No actual transport frames; client payload fields are logical estimates only, exclude seeded-owner/key delivery; full wire unknown",
                "Zero raw-key fields mean no serialized worker-key payload measured, not absence of seeded internal key state; commitments are not keys",
                "Setup covers encoding/matrix/table/publication/client; issuance covers begin; verification covers consuming freezes and finish",
                "Online covers linear through accepted Python output bytes AND metadata serialization/publication via outer-call wall minus setup/issuance; includes wrapper entry/digest overhead",
                "Sharing/evaluation/verification overlap online; do not add components to online; total native-call process CPU includes all phases and metadata, not role-isolated CPU",
                "clear_seconds=0 means no clear execution timed; exact oracle runs outside native timing; zero quality errors mean profile parity, not unquantized-model accuracy",
                "No retries, network latency, full-wire measurement, deployment privacy review or RSS qualification",
            ),
        )
