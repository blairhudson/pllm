"""Measure generated CKKS residual and RMS identity floors with no evaluator arithmetic."""

import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    CONTINUATION_LAUNCH_FLOOR, SLOTS, _encode_report, supervise_ckks_control,
)
from examples.benchmarks.openfhe_post_mlp_42 import (
    ENTRY_TOWERS, RMS_TOWERS, ROWS, STRIDE, WIDTH, _generated_fixture_inputs, _pack, _rms_oracle, _row_preflight,
)
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote, run_roles


ARMS = ("residual_at_entry", "clear_rms_at_terminal")
REPLICATES = 2
TIMEOUT = 285


def fixture():
    gamma, phases = _generated_fixture_inputs()
    operands = []
    for rows in phases:
        _row_preflight(rows)
        normalized, _ = _rms_oracle(rows, gamma)
        operands.append(np.stack((_pack(rows), _pack(normalized))).astype("<f8"))
    return gamma, operands


def error_components(actual, reference, *, rows=ROWS, split_padding=False):
    """Relative active-row error components, with optional 4-column padding split."""
    actual = actual.reshape(WIDTH, STRIDE)
    reference = reference.reshape(WIDTH, STRIDE)
    difference = actual - reference
    active = reference[:, :rows]
    error = difference[:, :rows]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        norm = np.linalg.norm(active, axis=0)
        parallel = np.sum(error * active, axis=0) / norm**2
        orthogonal = np.linalg.norm(error - parallel * active, axis=0) / norm

    def padding_stats(padding):
        # Rescale before squaring finite padding, including near-float-limit
        # numerics which still have a valid complete-miss verdict.
        peak = float(np.max(np.abs(padding), initial=0))
        return {"max_abs": peak, "rms": peak * float(np.sqrt(np.mean((padding / peak)**2))) if peak else 0.0}

    if split_padding:
        def finite_rows(values):
            return [float(value) if np.isfinite(value) else None for value in values]

        return {
            "signed_parallel_per_row": finite_rows(parallel),
            "orthogonal_relative_l2_per_row": finite_rows(orthogonal),
            "padding_inactive_active_columns": padding_stats(difference[:, rows:ROWS]),
            "padding_columns_4_to_31": padding_stats(difference[:, ROWS:]),
        }

    padding = padding_stats(difference[:, rows:])
    return {
        "relative_l2_per_row": np.hypot(parallel, orthogonal).tolist(),
        "signed_parallel_per_row": parallel.tolist(),
        "orthogonal_relative_l2_per_row": orthogonal.tolist(),
        "padding_max_abs": padding["max_abs"],
        "padding_rms": padding["rms"],
    }


def compare(output, reference, gamma):
    actual = np.frombuffer(output, dtype="<f8").reshape(reference.shape)
    if not np.isfinite(actual).all():
        raise ValueError("nonfinite identity floor output")
    result = {name: error_components(actual[i], reference[i]) for i, name in enumerate(ARMS)}
    # A clear sensitivity check only: no CKKS reduction, inverse or mask;
    # inactive slot noise is deliberately excluded from this projection.
    decoded_rows = actual[0].reshape(WIDTH, STRIDE)[:, :ROWS].T
    propagated, _ = _rms_oracle(decoded_rows, gamma)
    sensitivity = error_components(_pack(propagated), reference[1])
    result["clear_rms_sensitivity_to_active_entry_error"] = {
        name: value for name, value in sensitivity.items() if not name.startswith("padding_")
    }
    return result


def resource_quote(payload_bytes):
    mib = 1 << 20
    # Separate client and evaluator contexts (including native setup/exit
    # working space); evaluator retains both frames until input EOF. The client
    # overlaps its fresh keypair, encoding or REAL decoding, and a live frame.
    basis_mib = {
        "controller_and_monitor": 128,
        "client_context_setup_and_exit": 512,
        "evaluator_context_setup_and_exit": 512,
        "client_keygen_and_full_basis_scratch": 4 * 74,
        "evaluator_both_echo_frames": 2 * (ENTRY_TOWERS + RMS_TOWERS),
        "client_frame_and_codec_decode_scratch": 6 * ENTRY_TOWERS,
    }
    quote = refresh_memory_quote(sum(basis_mib.values()) * mib, 5 * payload_bytes + mib)
    quote["launch_available_bytes"] = max(CONTINUATION_LAUNCH_FLOOR, quote["launch_available_bytes"])
    return {
        **quote, "status": "provisional identity-only serial role estimate",
        "overlapping_role_basis_bytes": {name: size * mib for name, size in basis_mib.items()},
        "evaluation_keys": 0,
        "minimally_framed_ciphertext_bytes_per_direction": 8 * len(ARMS) + 2 * 131072 * 8 * (ENTRY_TOWERS + RMS_TOWERS),
    }


def measure_identity(probe, resources, gamma, operands):
    """Run the generated pairs inside the caller's already-active resource scope."""
    start = perf_counter()
    runs = []
    for replicate in range(REPLICATES):
        for phase, expected in enumerate(operands):
            payload = expected.tobytes()
            print(f"CKKS identity: replicate={replicate} fixture_phase={phase}", file=sys.stderr, flush=True)
            launch = perf_counter()
            remaining = TIMEOUT - (launch - start)
            if remaining <= 0:
                raise TimeoutError("identity floor campaign deadline expired")
            output = run_roles(
                probe, payload, identity_floor_42=True, resources=resources,
                continuation_evaluator_threads=1, timeout=remaining,
            )
            retired = perf_counter()
            runs.append({
                "replicate": replicate, "fixture_phase": phase,
                "fixture_sha256": hashlib.sha256(payload).hexdigest(),
                "role_launch_through_both_joins_seconds": retired - launch,
                **compare(output, expected, gamma),
            })
    return {
        "scope": "generated zero-operation diagnostics; no composed precision qualification",
        "profile": {"ring": 131072, "slots": SLOTS, "scale_bits": 42, "scaling": "FLEXIBLEAUTO", "decode": "REAL"},
        "arms": dict(zip(ARMS, ({"towers": towers, "level": 54 - towers, "degree": 1}
                                 for towers in (ENTRY_TOWERS, RMS_TOWERS)), strict=True)),
        "elapsed_seconds": perf_counter() - start,
        "runs": runs,
    }


def live(probe):
    gamma, operands = fixture()
    quote = resource_quote(sum(expected.nbytes for expected in operands))
    return supervise_ckks_control(
        lambda resources: measure_identity(probe, resources, gamma, operands), quote, stage_report=_encode_report,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfhe-probe", type=Path, required=True)
    args = parser.parse_args()
    print(live(args.openfhe_probe.resolve(strict=True)), end="")


if __name__ == "__main__":
    main()
