"""Local three-role raw-ring fixture; unmounted until native/dispatcher integration.

ReplicatedSecretMultiply's empty declaration is not silently narrowed here.
The common dispatcher must require geometry={'primitive': 'ring_product'};
its default whole-component call must remain unsupported.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import platform
import struct
import time

from pllm.configuration import ConfigurationError
from pllm.protocols import ReplicatedSecretMultiply
from .operator_benchmarks import (
    _OperatorBenchmark, _sdk_digest, OperatorBenchmarkQuality, OperatorBenchmarkReport,
    OperatorBenchmarkResources, OperatorBenchmarkSample, OperatorCitation,
)

_PROFILE = "puma.spu-a42c261.mul-aa.ring64.replicated3.v1"
_X = (0, 1, -1, 7)
_Y = (9, -3, -5, 11)
_ROLES = ("P0", "P1", "P2")
_DIRECTIONS = ("P0→P2", "P1→P0", "P2→P1")
_METADATA_BOUND = 16 * 1024
_SOURCE = OperatorCitation(
    "puma", "PUMA: Secure Inference of LLaMA-7B in Five Minutes",
    "https://arxiv.org/abs/2307.12533",
    "84c82810a16be95b41200ba8e0071c39a8cadb15a45008ff8e75e295e0960973",
    "SPU a42c261 MulAA raw-ring rotation with YACL 5418371 call-reset PRSS; "
    "bounded local trusted-dealer fixture, not whole-paper reproduction",
)


def _geometry(value: object) -> None:
    if (not isinstance(value, Mapping) or set(value) != {"primitive"}
            or type(value["primitive"]) is not str or value["primitive"] != "ring_product"):
        raise ConfigurationError("PUMA primitive geometry requires exactly primitive='ring_product'")


@dataclass(frozen=True, slots=True)
class _PumaPrimitivesBenchmark(_OperatorBenchmark):
    primitive: str = "ring_product"

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if type(self.component) is not ReplicatedSecretMultiply or self.component.get_params() != {}:
            raise ConfigurationError("PUMA ring_product requires empty ReplicatedSecretMultiply params")
        for name, maximum in (("lanes", 4), ("samples", 16)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ConfigurationError(f"{name} must be an exact integer in [1, {maximum}]")
        _geometry({"primitive": self.primitive})

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "pllm.operator_benchmark.v2", "component": self.component.to_spec(),
            "lanes": self.lanes, "samples": self.samples,
            "geometry": {"primitive": self.primitive},
        }

    def run(self, *, inputs: object = None, geometry: object = None) -> OperatorBenchmarkReport:
        # Reject everything caller-owned before importing/calling native.
        self._validate()
        if inputs is not None:
            raise ConfigurationError("PUMA primitive accepts only its fixed public fixture")
        if geometry is not None:
            _geometry(geometry)
        from pllm import _native, __version__

        samples, phase_records = [], []
        resources = None
        for _ in range(self.samples):
            start = time.perf_counter()
            expected = tuple((x * y) % (2**64) for x, y in zip(_X[:self.lanes], _Y[:self.lanes]))
            clear_seconds = time.perf_counter() - start
            start_cpu = time.process_time_ns()
            output, raw = _native.puma_ring_product_benchmark(self.lanes)
            cpu = (time.process_time_ns() - start_cpu) / 1e9
            if (type(output) is not bytes or len(output) != 8 * self.lanes
                    or struct.unpack(f"<{self.lanes}Q", output) != expected):
                raise RuntimeError("PUMA differs from independent Python multiplication modulo 2**64")
            if type(raw) is not str or len(raw.encode()) > _METADATA_BOUND:
                raise RuntimeError("PUMA metadata exceeds fixed wrapper bound")
            measured = json.loads(raw)
            n = self.lanes
            if (measured["profile"] != _PROFILE or measured["primitive"] != self.primitive
                    or measured["lanes"] != n or measured["accepted_output_bytes"] != 8*n
                    or tuple(measured["role_names"]) != _ROLES
                    or tuple(measured["payload_directions"]) != _DIRECTIONS
                    or measured["typed_message_payload_bytes_by_direction"] != [8*n]*3
                    or measured["typed_message_payload_bytes_total"] != 24*n
                    or measured["aes_blocks_per_role"] != [2*((n+1)//2)]*3
                    or measured["pair_blocks_per_role"] != [(n+1)//2]*3
                    or measured["actual_transport_frames"] != 0 or measured["full_wire_bytes"] is not None):
                raise RuntimeError("PUMA public raw-ring resource contract differs")
            peaks = measured["core_ledger_peak_payload_bytes_per_role"]
            live = measured["core_ledger_live_output_payload_bytes_per_role"]
            if (len(peaks) != 3 or len(live) != 3
                    or any(type(v) is not int or not 0 <= v <= 128*n for v in peaks)
                    or any(type(v) is not int or not 16*n <= v <= 128*n for v in live)
                    or measured["sum_role_core_ledger_peaks_bytes"] != sum(peaks)
                    or measured["core_admission_bytes_per_role"] != [4096+128*n]*3
                    or measured["raw_resident_secret_key_payload_bytes_per_role"] != [48]*3):
                raise RuntimeError("PUMA per-role ledger or resident key contract differs")
            phases = measured.pop("phase_wall_seconds")
            execution = measured.pop("fixture_execution_wall_seconds")
            if (set(phases) != {"setup", "prss_key_exchange", "plan", "input_sharing",
                               "online_begin_rotate", "local_reconstruction", "cleanup"}
                    or any(type(v) not in (float, int) or not 0 <= v < float("inf") for v in phases.values())
                    or type(execution) not in (float, int) or not 0 <= execution < float("inf")):
                raise RuntimeError("PUMA invalid phase wall timings")
            phase_records.append({"phase_wall_seconds": phases, "fixture_execution_wall_seconds": execution})
            if resources is not None and measured != resources:
                raise RuntimeError("PUMA public resources changed between fresh invocations")
            resources = measured
            samples.append(OperatorBenchmarkSample(
                issuance_seconds=phases["setup"] + phases["prss_key_exchange"] + phases["plan"] + phases["input_sharing"],
                online_seconds=phases["online_begin_rotate"], clear_seconds=clear_seconds,
                native_call_process_cpu_seconds=cpu, peer_frame_bytes_by_phase=((0, 0, 0),),
                public_setup_seconds=phases["setup"], input_sharing_seconds=phases["input_sharing"],
                evaluation_seconds=phases["online_begin_rotate"], verification_seconds=None,
            ))
        assert resources is not None
        numeric = {
            "profile": _PROFILE, "primitive": self.primitive, "ring_bits": 64,
            "output": "unsigned (signed_x * signed_y) modulo 2**64, little endian",
            "bounds": "public signed singleton operands; all product corners fit i64",
            "rescale": False, "fixture": "prefix of x=(0,1,-1,7), y=(9,-3,-5,11)",
        }
        digest = "sha256:" + hashlib.sha256(json.dumps(numeric, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        keys = tuple(resources["raw_resident_secret_key_payload_bytes_per_role"])
        estimate = (3*4096 + resources["sum_role_core_ledger_peaks_bytes"]
                    + resources["wrapper_fixed_storage_estimate_bytes"])
        return OperatorBenchmarkReport(
            method="puma-raw-ring-product",
            configuration_json=json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
            configuration_digest=self.digest, numeric_contract_digest=digest,
            native_implementation_digest=resources["native_implementation_digest"],
            sdk_implementation_digest=_sdk_digest("puma_primitives.py"), input_source="public-fixture",
            resources=OperatorBenchmarkResources(
                raw_key_payload_bytes_per_party=keys,
                raw_key_payload_bits_per_party=tuple(v*8 for v in keys),
                peer_frame_bytes_by_direction=(0, 0, 0), peer_payload_bits=24*self.lanes*8,
                peer_rounds=1, public_table_bytes_per_party=0,
                protocol_allocation_estimate_bytes=estimate,
                client_mask_payload_estimate_bytes=0,
                client_entry_exit_payload_estimate_bytes=resources["native_python_output_copy_overlap_estimate_bytes"],
                role_names=_ROLES, public_metadata_bytes_estimate=resources["metadata_storage_estimate_bytes"],
                public_table_bytes_by_party=(0, 0, 0),
            ),
            quality=OperatorBenchmarkQuality(
                self.lanes*self.samples, self.lanes*self.samples,
                "Exact independent Python signed multiplication modulo 2**64; no floating approximation", 0.0, 0.0,
            ),
            samples=tuple(samples), citations=(_SOURCE,),
            environment=(("platform", platform.platform()), ("python", platform.python_version()),
                         ("pllm", __version__), ("native", resources["native_version"]),
                         ("puma_public_resources", json.dumps(resources, sort_keys=True, separators=(",", ":"))),
                         ("puma_phase_wall_timings", json.dumps(phase_records, sort_keys=True, separators=(",", ":")))),
            limitations=(
                "Local three-role trusted-dealer raw-ring core-resource fixture; each native invocation/sample/replay draws a fresh OS session, setup keys and operand shares",
                "Party runtimes hold only adjacent replicated pairs; local trusted dealer temporarily sees all input components, wipes originals after Plan.share copies",
                "Local reconstruction outside runtimes is reference arithmetic, not cryptographic verification or privacy evidence",
                "No Q18 truncation/rescale, quarter-gap qualification, complete PUMA, source authentication, production noncollusion security or whole-model activation",
                "Three typed payloads, P0→P2/P1→P0/P2→P1, each 8*lanes bytes; peer payload bits are typed payload only, not serialized/authenticated wire",
                "Actual transport frames zero; full wire bytes unknown. One logical rotation is not measured network latency",
                "AES counters are actual per-role core work, 2*ceil(lanes/2), with expansion inside online begin; no invented role CPU split or field-PRF count",
                "Key payload counts three resident 16-byte secret fields per role, not allocator sizes, seed-message peaks or expanded AES schedules",
                "Core limits admit 4096 bytes plus 16 words/lane per role; they do not cap wrapper/process memory",
                "Per-role core ledger peaks and their sum are not a simultaneous/process/RSS peak; wrapper, native/Python output overlap and metadata estimates separate",
                "Phase metadata separates setup, PRSS key exchange, plan, sharing, online begin/rotate, local reconstruction and cleanup; whole native-call process CPU includes cleanup",
                "Estimates are not hard RSS bounds, full 64 MiB qualification or source-funding evidence; no independent-role transport or security claim",
            ),
        )
