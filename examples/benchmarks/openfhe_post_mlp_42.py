"""Fixed checkpoint-free, two-role 42-bit post-RMSNorm → MLP control."""

import argparse
import hashlib
import math
import os
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    CONTINUATION_LAUNCH_FLOOR, KEY_SPOOL_CACHE_ALLOWANCE, SLOTS, TRAINED_LIVE_SCRATCH_FLOOR,
    TRAINED_POST_RMS, _encode_report, _schedule_quote, supervise_ckks_control,
)
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_rms_domain_control import PLAN_LIMIT, RELATIVE_TARGET, chebyshev_seed
from examples.benchmarks.openfhe_post_rms_replacement_control import (
    REPEATED_CONTROL, REPEATED_ENERGY, UPSTREAM_L2_MARGIN, blocked_chebyshev, inflate_energy, replacement_plan,
)
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote, run_roles
from pllm.runtime.ckks_diagonal_chain import CONTEXT_CKKS_ATOL
from pllm.runtime.ckks_mlp import GATE_RANGE, mlp_projection_diagonals, packed_silu


WIDTH, STRIDE, ROWS = 128, 32, 4
ENTRY_TOWERS, RMS_TOWERS, TERMINAL_TOWERS = 20, 10, 2
LIVE_CAP = 195
TIMEOUT = 285
ROTATIONS = (32, 64, 256, 512, 2048)


def _pack(rows):
    if rows.ndim != 2 or rows.shape[1] != WIDTH or not 1 <= len(rows) <= STRIDE:
        raise ValueError("invalid generated post-MLP pack shape")
    slots = np.zeros((WIDTH, STRIDE))
    slots[:, :len(rows)] = rows.T
    return slots.ravel()


def _generated_rows(energies, *, phase):
    # Dyadic directions give equal squared length while exercising signs,
    # nonuniform feature magnitudes, and all BSGS diagonals.
    features = np.arange(WIDTH)
    directions = np.stack([
        np.roll(np.tile([0.5, -1.5, -0.5, 1.5], WIDTH // 4), row) *
        np.where((features >> (row + phase)) & 1, -1, 1)
        for row in range(ROWS)
    ])
    profile = TRAINED_POST_RMS
    rms = np.sqrt(np.asarray(energies) / profile.gain**2 - profile.epsilon)
    return directions * (rms / math.sqrt(1.25))[:, None]


def _row_preflight(residual, *, active_rows=ROWS):
    low, high = REPEATED_CONTROL
    if residual.shape != (active_rows, WIDTH) or not np.isfinite(residual).all():
        raise ValueError("invalid generated post-MLP rows")
    # Mirror the native client: enclose the real energy of the binary64
    # payload with pairwise outward-rounded sums, including each square.
    bounds = []
    with np.errstate(over="ignore", under="ignore"):
        squares = np.square(residual)
        for endpoint, direction in ((low, -np.inf), (high, np.inf)):
            bound = np.nextafter(squares, direction)
            while bound.shape[1] > 1:
                bound = np.nextafter(bound[:, ::2] + bound[:, 1::2], direction)
            bound = np.nextafter(2 * bound[:, 0] + 256 * TRAINED_POST_RMS.epsilon, direction)
            if not np.all(bound >= endpoint if direction < 0 else bound <= endpoint):
                raise ValueError("generated post-MLP input energy outside or uncertain at the fixed domain")
            bounds.append(bound)
    return np.stack(bounds, axis=1)


def _rms_oracle(residual, gamma):
    profile = TRAINED_POST_RMS
    energy = np.array([
        (math.fsum(float(x)**2 for x in row) / WIDTH + profile.epsilon) * profile.gain**2
        for row in residual
    ])
    normalized = (profile.gain * residual / np.sqrt(energy)[:, None]) * gamma
    return normalized, energy


def _oracle(residual, gamma, weights, *, active_rows=ROWS):
    _row_preflight(residual, active_rows=active_rows)
    normalized, energy = _rms_oracle(residual, gamma)
    gate, up = (normalized @ weight.T for weight in weights[:2])
    if not np.all(np.abs(gate) <= GATE_RANGE):
        raise ValueError("generated gate outside the fixed SiLU domain")
    activated = gate / (1 + np.exp(-gate))
    return np.stack((_pack(normalized), _pack(residual + (activated * up) @ weights[2].T))), energy


def _generated_fixture_inputs():
    low, high = REPEATED_CONTROL
    # Closest intended endpoint fixtures allow a small margin for outward rounding.
    endpoint_guard = 16 * np.finfo(float).eps
    energies = (
        [low * (1 + endpoint_guard), low + 2**-20, high - 2**-20, high * (1 - endpoint_guard)],
        [*REPEATED_ENERGY, *inflate_energy(REPEATED_ENERGY, UPSTREAM_L2_MARGIN)],
    )
    gamma = _generated_gamma()
    return gamma, tuple(_generated_rows(target, phase=phase) for phase, target in enumerate(energies))


def _generated_gamma():
    return np.linspace(0.75, 1.25, WIDTH)


def _generated_weights():
    rng = np.random.default_rng(1043)
    return [np.eye(WIDTH) * strength + rng.choice((-2**-12, 2**-12), (WIDTH, WIDTH))
            for strength in (0.75, 0.5, 0.25)]


def _mlp_suffix(weights):
    silu = PackedSchedule(SLOTS, RMS_TOWERS - 1, unary=True)
    activated = packed_silu(silu, 0)
    silu_quote = _schedule_quote(silu, activated)
    if silu_quote["operations"] != 26 or silu_quote["operations"] > PLAN_LIMIT or silu_quote["live_towers"] > LIVE_CAP:
        raise ValueError("generated SiLU schedule exceeds the packed limits")
    parts = [silu.encode(activated, output_towers=TERMINAL_TOWERS + 2)]
    parts.extend(table.astype("<f8").tobytes() for table in mlp_projection_diagonals(*weights, WIDTH, 8))
    return b"".join(parts), silu_quote


def fixture():
    gamma, residuals = _generated_fixture_inputs()
    weights = _generated_weights()
    coeff, approximation_bound = chebyshev_seed(REPEATED_CONTROL)
    inputs, parts, expected, measured_energy, quotes, retained_quotes = [], [], [], [], [], []
    for rows in residuals:
        result, energy = _oracle(rows, gamma, weights)
        plan, out, _ = replacement_plan(
            lambda a, t, _: blocked_chebyshev(a, t, coeff),
            REPEATED_CONTROL, 0, ENTRY_TOWERS, gamma, ROWS,
        )
        quotes.append(_schedule_quote(plan, out))
        retained_quotes.append(_schedule_quote(plan, out, retained_inputs=(0,)))
        parts.append(plan.encode(out, output_towers=RMS_TOWERS))
        inputs.append(_pack(rows))
        expected.append(result)
        measured_energy.append(energy.tolist())

    suffix, silu_quote = _mlp_suffix(weights)
    parts.append(suffix)
    if any(q["operations"] != 114 or q["operations"] > PLAN_LIMIT or q["live_towers"] != 193
           or q["live_towers"] > LIVE_CAP or not set(q["logical_rotations"]) <= set(ROTATIONS) for q in quotes):
        raise ValueError("generated RMS schedule differs from the fixed control")
    return np.asarray(inputs, dtype="<f8").tobytes(), b"".join(parts), np.asarray(expected), {
        "scaled_energies": measured_energy,
        "series_relative_bound_before_coefficient_rounding": approximation_bound,
        "rms": quotes,
        "rms_with_original_retained_skip": retained_quotes,
        "silu": silu_quote,
        "packed_operation_limit": PLAN_LIMIT,
        "rms_live_tower_limit": LIVE_CAP,
        "dense_bsgs_operations_per_projection": {"rotation": 22, "multiply_plain": 128, "add": 127, "rescale": 1},
        "tower_path": [ENTRY_TOWERS, RMS_TOWERS, 9, 4, 3, TERMINAL_TOWERS],
    }


def resource_quote(data, plan, schedule, *, plan_copies=2, private_reply=False):
    mib = 1 << 20
    key_bytes = 4 * (54 + 20) * mib
    # Keep full allowance for both role contexts, streaming one key, HYBRID
    # and native arithmetic scratch. Only the spooled arm retires prior pairs.
    pair_towers = RMS_TOWERS + TERMINAL_TOWERS
    retained = 0 if private_reply else pair_towers
    rms_live = max(q["live_towers"] for q in schedule["rms"])
    # Dense: eight baby operands, up to three accumulators/terms, and a held
    # gate. SiLU also retains RMS and up. The skip is read at terminal add.
    dense_live = 8 * RMS_TOWERS + 3 * 9 + 9
    silu_live = schedule["silu"]["live_towers"] + RMS_TOWERS + 9
    skip_live = RMS_TOWERS + 2 * ENTRY_TOWERS + 3 * TERMINAL_TOWERS
    live = max(rms_live, dense_live, silu_live, skip_live) + retained
    if live > LIVE_CAP + retained:
        raise ValueError("post-MLP phase exceeds its live-tower allowance")
    common = (640 + 128) * mib
    # One streaming hash/reader, two digests, and bounded basis metadata.
    # Coefficient decoder scratch and its single ciphertext are already charged.
    replay_binding = 16 << 10
    phases = {
        "key_spooling": key_bytes + 512 * mib,
        "key_import": (len(ROTATIONS) + 1) * key_bytes + (416 + 320) * mib + 2 * ENTRY_TOWERS * mib,
        "evaluation": ((len(ROTATIONS) + 2) * key_bytes + (416 + 320) * mib +
                       2 * (live + ENTRY_TOWERS) * mib + replay_binding),
        "reply_after_keys_retire": (416 + 320) * mib + 4 * retained * mib,
    }
    scratch_payload = (len(ROTATIONS) + 1) * key_bytes + len(plan)
    private = {}
    if private_reply:
        phase_towers = [max(q["live_towers"], dense_live, silu_live, skip_live) for q in schedule["rms"]]
        if phase_towers != [193, 193, 193]:
            raise ValueError("generated private reply phase quote drift")
        pair_bytes = 2 * pair_towers * mib + 16
        spool_bytes = len(phase_towers) * pair_bytes
        prior_spool = spool_bytes - pair_bytes
        # Price the whole spool as potential cache despite Darwin F_NOCACHE;
        # charge the peak append, including the last write's cache and pair.
        # One MiB covers both pipes, stdio/codec blocks, and bounded metadata.
        buffers = mib
        client_ciphertext = 2 * RMS_TOWERS * mib
        phases["key_spooling"] += buffers
        phases["key_import"] += prior_spool + buffers
        phases["evaluation"] += spool_bytes + buffers
        phases["reply_after_keys_retire"] += spool_bytes + spool_bytes + client_ciphertext + buffers
        scratch_payload += spool_bytes
        private = {
            "evaluation_live_towers_per_phase": phase_towers,
            "prior_reply_ciphertext_towers": 0,
            "serialized_pair_towers": pair_towers,
            "serialized_pair_bytes": pair_bytes,
            "prior_reply_spool_bytes": prior_spool,
            "final_reply_spool_bytes": spool_bytes,
            "client_raw_reply_allowance_bytes": spool_bytes,
            "client_decoded_ciphertext_allowance_bytes": client_ciphertext,
            "private_reply_buffers_allowance_bytes": buffers,
            "key_spool_records": len(ROTATIONS) + 1,
            "key_spool_bytes": (len(ROTATIONS) + 1) * key_bytes,
            "scratch_payload_bytes": scratch_payload,
        }
    quote = refresh_memory_quote(common + max(phases.values()), 3 * len(data) + plan_copies * len(plan) + 2 * mib)
    quote["launch_available_bytes"] = max(
        CONTINUATION_LAUNCH_FLOOR, quote["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
    )
    return {
        **quote, "status": "provisional isolated-control estimate",
        "prior_composed_estimated_peak_gib": 6.96,
        "phase_basis_bytes": phases, "common_basis_bytes": common,
        "peak_evaluation_live_towers_including_held_results": live,
        "original_peak_evaluation_live_towers_with_retained_skip":
            max(q["live_towers"] for q in schedule["rms_with_original_retained_skip"]) + retained,
        "client_replay_ciphertext_allowance_bytes": 2 * ENTRY_TOWERS * mib,
        "replay_binding_allowance_bytes": replay_binding,
        "additional_request_wire_bytes": (len(schedule["rms"]) if private_reply else 2) *
                                         (8 + 2 * ENTRY_TOWERS * mib),
        "minimum_scratch_disk_bytes": max(TRAINED_LIVE_SCRATCH_FLOOR, scratch_payload),
        "rotation_keys": ROTATIONS, "relinearization_keys": 1,
        **private,
    }


def terminal_metrics(actual, expected):
    if not np.isfinite(actual).all():
        raise ValueError("nonfinite post-MLP output")
    rms_actual, rms_expected = (x[:, 0].reshape(-1, WIDTH, STRIDE) for x in (actual, expected))
    difference = rms_actual - rms_expected
    relative = np.linalg.norm(difference[:, :, :ROWS], axis=1) / np.linalg.norm(rms_expected[:, :, :ROWS], axis=1)
    padding = np.max(np.abs(difference[:, :, ROWS:]), axis=(1, 2))
    mlp = np.max(np.abs(actual[:, 1] - expected[:, 1]), axis=1)
    return {
        "checked_terminal_slots": actual.size,
        "rms_relative_l2_per_row": relative.tolist(),
        "rms_padding_abs_error_per_phase": padding.tolist(),
        "mlp_max_abs_error_per_phase": mlp.tolist(),
    }


def verify(output, expected, *, fixture_payload=None):
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    metrics = terminal_metrics(actual, expected)
    relative = metrics["rms_relative_l2_per_row"]
    padding = metrics["rms_padding_abs_error_per_phase"]
    mlp = metrics["mlp_max_abs_error_per_phase"]
    rms_failed = np.any(np.asarray(relative) > RELATIVE_TARGET) or max(padding) > RELATIVE_TARGET
    if rms_failed or max(mlp) > CONTEXT_CKKS_ATOL:
        stage = "RMS" if rms_failed else "MLP"
        detail = f"relative={relative}, padding_max={padding}, mlp_max={mlp}"
        if fixture_payload is not None:
            from examples.benchmarks.openfhe_post_mlp_clear_replay import replay, row_components

            clear = replay(*fixture_payload)
            rms_actual = actual[:, 0].reshape(clear.shape)
            parallel, orthogonal = row_components(rms_actual, clear)
            difference = rms_actual - expected[:, 0].reshape(clear.shape)
            padding_rms = np.sqrt(np.mean(difference[:, :, ROWS:]**2, axis=(1, 2)))
            detail += (f", generated_clear_signed_parallel={parallel.tolist()}, "
                       f"generated_clear_orthogonal_l2={orthogonal.tolist()}, padding_rms={padding_rms.tolist()}")
        raise ValueError(f"encrypted {stage} exceeds output bounds: {detail}")
    return metrics


def live(probe):
    data, plan, expected, schedule = fixture()
    quote = resource_quote(data, plan, schedule)

    def measure(resources):
        if shutil.disk_usage(os.environ.get("TMPDIR", "/tmp")).free < quote["minimum_scratch_disk_bytes"]:
            raise ValueError("insufficient temporary disk space for post-MLP evaluation keys")
        start = perf_counter()
        output = run_roles(
            probe, data, packed_plan=plan, resources=resources, post_mlp_42=True,
            continuation_evaluator_threads=1, timeout=TIMEOUT,
        )
        return {
            "scope": "measured generated post-RMSNorm and MLP only; mixed-token domain uncertified",
            "schedule": schedule,
            "packed_plan_sha256": hashlib.sha256(plan).hexdigest(),
            "fixture_sha256": hashlib.sha256(data).hexdigest(),
            "rms_target": RELATIVE_TARGET, "mlp_target": CONTEXT_CKKS_ATOL,
            "elapsed_seconds": perf_counter() - start,
            **verify(output, expected, fixture_payload=(data, plan)),
        }

    return supervise_ckks_control(measure, quote, stage_report=_encode_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfhe-probe", type=Path, required=True)
    args = parser.parse_args()
    # Resource scope and both roles retire before any success report is printed.
    print(live(args.openfhe_probe.resolve(strict=True)), end="")


if __name__ == "__main__":
    main()
