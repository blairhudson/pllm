"""THOR-derived CLEAR component reference, not HE or full-paper fidelity.

Independent Decimal80 oracle uses direct powers P(x/32)**32 / sum. It does not
reproduce native Horner, initial normalization, or square/normalize rounds.

Fixed implementation tolerance proof (absolute, not EXP approximation): for
|x/32| <= .5, sum(abs(c_i)*.5**i) < 1.65 and P > .35. Binary64 Horner gamma32
therefore gives relative error < 2e-14. Initial normalization amplifies relative
error by about two; each of five square/normalize rounds by at most four, plus
fresh multiply, four-term sum and division rounding terms. Even bounding each
round's fresh term by 1e-14 gives total binary64 error < 1e-9. Probabilities lie
in [0,1]; final binary32 absolute rounding <=2**-24. Hence fixed 2**-23 is
conservative. Decimal80 rounding is negligible at this scale. Exact EXP-softmax
error is descriptive only, never a paper/source-fidelity admission gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
import hashlib
import json
import math
import struct
import time

from pllm.configuration import ConfigurationError
from .operator_benchmarks import (
    _OperatorBenchmark, _sdk_digest, OperatorBenchmarkQuality,
    OperatorBenchmarkReport, OperatorBenchmarkResources, OperatorBenchmarkSample, OperatorCitation,
)

# Independent transcription of the 16 published/core literals. from_float uses
# their ACTUAL binary64 values, not ideal decimal coefficients or Native exports.
_COEFFICIENTS = (
    9.9999e-1, 9.9999e-1, 5.0002e-1, 1.6667e-1, 4.1653e-2, 8.3316e-3, 1.3920e-3, 1.9871e-4,
    2.4471e-5, 2.7286e-6, 2.9466e-7, 2.6438e-8, 1.4896e-9, 1.2104e-10, 2.0777e-11, 1.3376e-12,
)
_FIXTURE = (-16, -2, 0, 16)
_TOLERANCE = 2.0 ** -23
_NATIVE_BYTES = 64 * 1024
_BASE_BYTES = _NATIVE_BYTES + 256 * 1024 + 256 * 1024 + 1024 * 1024
_FINGERPRINT_BYTES = 4 * 1024 * 1024
_NUMERIC = "clear.normalized-squaring.binary64-coefficients.x-div32.p-power32.binary32-output.abs2^-23.v1"


def _oracle(scores=_FIXTURE):
    """Private test seam, bounded domain; public runner never accepts inputs."""
    if (type(scores) not in (tuple, list) or not 1 <= len(scores) <= 4
            or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 16 for x in scores)):
        raise ConfigurationError("oracle requires one to four finite public scores in [-16,16]")
    with localcontext() as context:
        context.prec = 80
        coefficients = tuple(Decimal.from_float(x) for x in _COEFFICIENTS)
        powers = []
        exponentials = []
        for score in scores:
            x = Decimal(score) if type(score) is int else Decimal.from_float(score)
            y = x / 32
            # Explicit monomials; 0**0 is avoided, not delegated to Decimal.
            polynomial = coefficients[0] + sum(c * y ** i for i, c in enumerate(coefficients[1:], 1))
            powers.append(polynomial ** 32)
            exponentials.append(x.exp())
        denominator = sum(powers)
        exact_denominator = sum(exponentials)
        return (tuple(x / denominator for x in powers),
                tuple(x / exact_denominator for x in exponentials))


def _identity(value):
    if (type(value) is not str or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise RuntimeError("polynomial reference returned invalid implementation digest")
    return value


def _decode(result, identity, expected):
    if type(result) is not tuple or len(result) != 2:
        raise RuntimeError("polynomial reference returned invalid framing")
    outputs, digest = result
    if _identity(digest) != identity:
        raise RuntimeError("polynomial reference implementation identity changed")
    if type(outputs) is not list or len(outputs) != 4:
        raise RuntimeError("polynomial reference requires four actual f32 outputs")
    if any(type(x) is not float or not math.isfinite(x) or not 0 <= x <= 1 for x in outputs):
        raise RuntimeError("polynomial reference returned invalid probability")
    if any(struct.unpack("<f", struct.pack("<f", x))[0] != x for x in outputs):
        raise RuntimeError("polynomial reference output is not an actual binary32 value")
    with localcontext() as context:
        context.prec = 80
        errors = tuple(abs(Decimal.from_float(x) - y) for x, y in zip(outputs, expected, strict=True))
        if any(x > Decimal.from_float(_TOLERANCE) for x in errors):
            raise RuntimeError("polynomial reference exceeds fixed implementation tolerance")
    return tuple(outputs), tuple(float(x) for x in errors)


@dataclass(frozen=True, slots=True)
class _PolynomialReferenceBenchmark(_OperatorBenchmark):
    def __post_init__(self):
        if type(self.lanes) is not int or self.lanes != 1:
            raise ConfigurationError("polynomial reference requires exact int lanes=1")
        if type(self.samples) is not int or self.samples != 3:
            raise ConfigurationError("polynomial reference requires exact int samples=3")
        if (set(self.component.params) != {"mode"}
                or type(self.component.params["mode"]) is not str
                or self.component.params["mode"] != "normalized_squaring"):
            raise ConfigurationError("polynomial reference requires only mode='normalized_squaring'")

    def to_dict(self):
        return {**_OperatorBenchmark.to_dict(self), "schema": "pllm.operator_benchmark.v2",
                "geometry": {"width": 4}}

    def run(self):
        # Admission above precedes Native probe, fixture/oracle and fingerprint
        # material. Missing exports/errors propagate unchanged, without fallback.
        from pllm import _native

        probe = _native.polynomial_softmax_reference_preflight()
        if (type(probe) is not tuple or len(probe) != 2
                or type(probe[1]) is not int or probe[1] != _NATIVE_BYTES):
            raise RuntimeError("polynomial reference returned invalid bounded preflight")
        identity = _identity(probe[0])
        sdk_digest = _sdk_digest("polynomial_reference.py")
        expected, exact = _oracle()
        samples, implementation_errors, approximation_errors = [], [], []
        normalization_error = 0.0
        for _ in range(3):
            wall, cpu = time.perf_counter_ns(), time.process_time_ns()
            result = _native.polynomial_softmax_reference_benchmark()
            cpu = (time.process_time_ns() - cpu) / 1e9
            wall = (time.perf_counter_ns() - wall) / 1e9
            outputs, errors = _decode(result, identity, expected)
            implementation_errors.extend(errors)
            with localcontext() as context:
                context.prec = 80
                approximation_errors.extend(float(abs(Decimal.from_float(x) - y))
                                            for x, y in zip(outputs, exact, strict=True))
            normalization_error = max(normalization_error, abs(sum(outputs) - 1))
            samples.append(OperatorBenchmarkSample(
                issuance_seconds=0.0, online_seconds=wall, clear_seconds=0.0,
                native_call_process_cpu_seconds=cpu, peer_frame_bytes_by_phase=(),
            ))
        report = OperatorBenchmarkReport(
            method="polynomial-softmax-clear-normalized-squaring-reference",
            configuration_json=json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
            configuration_digest=self.digest,
            numeric_contract_digest=hashlib.sha256((_NUMERIC + repr(_COEFFICIENTS) + repr(_FIXTURE)).encode()).hexdigest(),
            native_implementation_digest=identity, sdk_implementation_digest=sdk_digest,
            input_source="fixed-public-scores-minus16-minus2-zero16",
            resources=OperatorBenchmarkResources(
                raw_key_payload_bytes_per_party=(0,), raw_key_payload_bits_per_party=(0,),
                peer_frame_bytes_by_direction=(), peer_payload_bits=0, peer_rounds=0,
                public_table_bytes_per_party=0,
                protocol_allocation_estimate_bytes=_BASE_BYTES + _FINGERPRINT_BYTES,
                client_mask_payload_estimate_bytes=0, client_entry_exit_payload_estimate_bytes=0,
                role_names=("local_clear_reference",), public_metadata_bytes_estimate=4096,
            ),
            quality=OperatorBenchmarkQuality(
                checked_outputs=12, exact_integer_outputs=0,
                float_reference="Decimal80 direct monomials using independent binary64 coefficients; P(x/32)^32/sum",
                maximum_absolute_error=max(approximation_errors),
                mean_absolute_error=sum(approximation_errors) / 12,
                absolute_tolerance=_TOLERANCE, outputs_within_tolerance=12,
                maximum_profile_absolute_error=max(implementation_errors),
                mean_profile_absolute_error=sum(implementation_errors) / 12,
                maximum_normalization_error=normalization_error,
            ),
            samples=tuple(samples), environment=(),
            citations=(OperatorCitation(
                "thor", "THOR: Secure Transformer Inference with Homomorphic Encryption",
                "https://eprint.iacr.org/2024/1881",
                "ddb57004b56ee8e00beffc4f563fd0921242753fda6c704065d4900b792439cd",
                "Appendix C coefficients / Algorithm 3 motif only; CLEAR adaptation fixes delta1=1, delta2=32, five exact-divide normalization rounds; not paper tuning, HE reciprocal schedule, source fidelity or full THOR",
            ),),
            limitations=(
                "THOR-derived CLEAR component-reference only; not full THOR, HE, source fidelity, trained-model quality, numeric/provider/profile or production authority",
                "Implementation gate is fixed abs 2^-23 versus independent Decimal80 polynomial; EXP-softmax maximum/mean absolute error is descriptive only",
                "12 evaluated positions = 3 fresh calls * 4 actual f32 outputs; no exact-integer claim, warmup or one-use keys/material",
                "Zero local frames/keys is not a deployment wire claim; full wire and RSS unknown",
                "Logical live inventory: Native 64KiB (two 4-element numeric vectors, returned list/digest overlap, streamed borrowed-source hashing); Decimal 256KiB (16 coefficients, <=4 powers/exp/probabilities, <=16 monomial temporaries at precision80); Python 256KiB (3 samples, 12 errors per kind, <=2 overlapping four-float native returns/output tuples plus probe)",
                "Report/digest/serialization allowance 1MiB: fixed fields, <=4096 metadata chars, <=65536 serialized UTF-8 bytes, bounded asdict/JSON overlap; base 1.5625MiB is NOT whole-call estimate",
                "Separate 4MiB SDK fingerprint allowance: <=1024 filesystem entries, paths bounded, <=64KiB streaming chunks, <=1MiB/code file and <=32MiB aggregate; no fullfile dependency copies. Combined logical estimate 5.5625MiB, not reservation/prepayment, hard physical cap, full-wrapper64MiB proof or peak/RSS",
                "Interpreter/module imports, allocator overhead, loaded code/embedded static sources and external hashing/Decimal library internals excluded; dependency changes fail closed at bounded inventory/read checks; frozen code review and separate build/test/run authorization required",
                "Native digest covers actual embedded core, wrapper constants and shared digest implementation; SDK digest covers all local .py/.pyi dependencies without importing them; neither is installed artifact attestation",
            ),
        )
        # All variable-size inputs to the common serializer are already fixed or
        # bounded. This final check caps accepted publication, not RSS allocation.
        metadata = (
            report.method, report.configuration_json, report.input_source,
            report.configuration_digest, report.numeric_contract_digest,
            report.native_implementation_digest, report.sdk_implementation_digest,
            report.quality.float_reference, *report.limitations,
            *(value for citation in report.citations for value in (
                citation.paper_id, citation.title, citation.url, citation.source_sha256, citation.scope)),
        )
        if len(metadata) > 32 or sum(len(value) for value in metadata) > 4096:
            raise RuntimeError("polynomial reference report exceeds metadata bound")
        if len(report.to_json().encode("utf-8")) > 65536:
            raise RuntimeError("polynomial reference report exceeds serialization bound")
        return report
