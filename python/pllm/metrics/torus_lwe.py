"""Fixed NONSECURE toy identity-key-switch benchmark; source-only qualification."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import platform
import re
import time

from pllm.configuration import ConfigurationError
from .operator_benchmarks import (
    _OperatorBenchmark, OperatorBenchmarkQuality, OperatorBenchmarkReport,
    OperatorBenchmarkResources, OperatorBenchmarkSample,
    _sdk_digest,
)

IDENTITY = "pllm/torus-lwe-identity-key-switch/v1"
CONTRACT = "toy-torus64-lwe-8-to-4-radix16-high8-halfup-pm1-v1"
ERROR_BOUND = 8 * (1 << 31) + 65
_SDK_WORKSPACE = 4 << 20  # common bounded streaming source fingerprint, separately priced
_REPORT_WORKSPACE = 256 << 10  # bounded aggregate/report/config overlap allowance
_CORE_ALLOCATION = 211036  # whole Core estimate, NOT the 71772-byte subtotal
_META = {"contract", "lanes", "requested_os_bytes", "logical_key_table_bytes",
         "logical_input_output_payload_bytes", "logical_allocation_estimate_bytes",
         "work_units", "error_bound", "native_implementation_digest", "native_version"}
_RESULT = {"decoded_matches", "phase_equalities", "maximum_centered_error",
           "issuance_ns", "switch_ns", "decrypt_ns", "oracle_ns"}


def _aggregate(raw, *, fixture):
    if type(raw) is not str or len(raw) > 8192:
        raise RuntimeError("toy native aggregate must be bounded JSON")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate aggregate field")
            result[key] = value
        return result
    try:
        value = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("malformed toy native aggregate") from exc
    if type(value) is not dict or set(value) != _META | (_RESULT if fixture else set()):
        raise RuntimeError("unexpected toy aggregate fields")
    for key in set(value) - {"contract", "native_implementation_digest", "native_version"}:
        if type(value[key]) is not int or not 0 <= value[key] < 1 << 63:
            raise RuntimeError("toy aggregate integer contract violated")
    if (value["contract"] != CONTRACT or value["lanes"] != 4
            or value["requested_os_bytes"] != 31952
            or value["logical_key_table_bytes"] != 38400
            or value["logical_input_output_payload_bytes"] != 448
            or value["error_bound"] != ERROR_BOUND
            or not _CORE_ALLOCATION <= value["logical_allocation_estimate_bytes"] < (
                (64 << 20) - _SDK_WORKSPACE - _REPORT_WORKSPACE)
            or value["work_units"] == 0
            or type(value["native_implementation_digest"]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", value["native_implementation_digest"]) is None
            or type(value["native_version"]) is not str or not 1 <= len(value["native_version"]) <= 128):
        raise RuntimeError("toy native metadata contract violated")
    if fixture and (value["decoded_matches"] != 4 or value["phase_equalities"] != 4
                    or value["maximum_centered_error"] > ERROR_BOUND):
        raise RuntimeError("toy independent phase/decode checks failed")
    return value


@dataclass(frozen=True, slots=True)
class _TorusLweBenchmark(_OperatorBenchmark):
    lanes: int = 4
    samples: int = 3

    def __post_init__(self):
        from pllm.protocols import TorusLweIdentityKeySwitch
        if (type(self.component) is not TorusLweIdentityKeySwitch
                or self.component.to_spec() != {"component": IDENTITY, "params": {}}
                or type(self.lanes) is not int or self.lanes != 4
                or type(self.samples) is not int or self.samples != 3):
            raise ConfigurationError("toy requires canonical empty-params component, lanes=4, samples=3")

    def to_dict(self):
        result = _OperatorBenchmark.to_dict(self)
        result.update(schema="pllm.operator_benchmark.v2", geometry={})
        return result

    def run(self, **kwargs):
        # Shared dispatcher normalizes ordinary None omissions; no private overrides.
        if kwargs:
            raise ConfigurationError("toy accepts no inputs, geometry or extra options")
        self.__post_init__()
        from pllm import __version__, _native
        start = time.perf_counter_ns()
        sdk_digest = _sdk_digest("torus_lwe.py")  # common source-only setup BEFORE material
        preflight = _aggregate(_native.torus_lwe_preflight(), fixture=False)
        setup = (time.perf_counter_ns() - start) / 1e9
        samples, maximum, decoded, phases = [], 0, 0, 0
        for index in range(3):
            start = time.process_time_ns()
            measured = _aggregate(_native.torus_lwe_fixture(), fixture=True)
            cpu = (time.process_time_ns() - start) / 1e9
            if {key: measured[key] for key in _META} != preflight:
                raise RuntimeError("toy native metadata changed between fresh sessions")
            decoded += measured["decoded_matches"]
            phases += measured["phase_equalities"]
            maximum = max(maximum, measured["maximum_centered_error"])
            samples.append(OperatorBenchmarkSample(
                issuance_seconds=measured["issuance_ns"] / 1e9,
                online_seconds=(measured["switch_ns"] + measured["decrypt_ns"]) / 1e9,
                clear_seconds=measured["oracle_ns"] / 1e9,
                native_call_process_cpu_seconds=cpu, peer_frame_bytes_by_phase=(),
                public_setup_seconds=setup if index == 0 else 0.0,
                evaluation_seconds=measured["switch_ns"] / 1e9))
        return OperatorBenchmarkReport(
            method="toy-torus-lwe-identity-key-switch",
            configuration_json=json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")),
            configuration_digest=self.digest,
            numeric_contract_digest=hashlib.sha256(CONTRACT.encode()).hexdigest(),
            native_implementation_digest=preflight["native_implementation_digest"],
            sdk_implementation_digest=sdk_digest, input_source="native-fixed-public-messages-0-through-3",
            resources=OperatorBenchmarkResources(
                raw_key_payload_bytes_per_party=(0, 38400), raw_key_payload_bits_per_party=(0, 307200),
                peer_frame_bytes_by_direction=(0, 0), peer_payload_bits=0, peer_rounds=0,
                public_table_bytes_per_party=0,
                protocol_allocation_estimate_bytes=(preflight["logical_allocation_estimate_bytes"]
                                                    + _SDK_WORKSPACE + _REPORT_WORKSPACE),
                client_mask_payload_estimate_bytes=0, client_entry_exit_payload_estimate_bytes=448,
                role_names=("trusted_native_clients", "evaluator"),
                public_metadata_bytes_estimate=8192,
                key_payload_bytes_by_operation=(("reusable_identity_key_table", 0, 38400),)),
            quality=OperatorBenchmarkQuality(
                checked_outputs=12, exact_integer_outputs=decoded,
                float_reference="No float reference; decoded message matches separate from independent exact phase equalities",
                maximum_absolute_error=0.0, mean_absolute_error=0.0,
                base_profile_exact_outputs=phases, maximum_encoded_profile_error=maximum),
            samples=tuple(samples), citations=(),
            environment=(("platform", platform.platform()), ("python", platform.python_version()),
                         ("pllm", __version__), ("native", preflight["native_version"])),
            limitations=(
                "NONSECURE TOY; uniform +/-1 errors, not Gaussian, paper parameters or production cryptography",
                "HE3DB 1d8d7827baf32b4094b7547aeeaa9faf59253b26 keyswitch.cpp IdentityKeySwitch: provenance only; independent same-width 64->64 equations, not upstream 64->32",
                "Three fresh sessions; four public messages reuse each session key; selected row errors correlate outputs",
                "base_profile_exact_outputs counts independent native phase equalities; exact_integer_outputs counts decoded messages separately",
                "31952 requested OS bytes per session, NOT entropy bits; all fills and input encryption included in issuance",
                 "Native JSON decoded_matches and phase_equalities remain separate counts, each 12 across three samples",
                 "non-evaluation online tail (native phase extraction + decode), calculated as online_seconds - evaluation_seconds; process CPU around native fixture plus aggregate parsing/validation, not isolated native or independent-role CPU",
                "38400-byte key table and 448-byte input/output payload are logical per-session sizes, not physical wire",
                 "64MiB logical ceiling is estimate only: no memory reservation, enforced RSS, full-wrapper-fit or constant-time guarantee",
                 "Whole Core estimate 211036 bytes plus Native embedded-source workspace; four input error bytes fit existing 4096-byte scratch allowance",
                 "Separate 4MiB streaming SDK fingerprint and 256KiB aggregate/report overlap allowances; SDK .py/.pyi and Native embedded core/helper/Cargo.lock fingerprints are SOURCE-ONLY, not binary identity, authentication or security proof",
                "Owned buffers wipe on ordinary drop/unwind; abort, registers, compiler copies and saved copies excluded",
                "No production executor, transport, checkpoint, BFV, PBS, HomComp, source-exact ROSETTA or security-profile adoption"))
