"""Compare two packed RMS gamma orders on the frozen generated 42-bit fixture."""

import hashlib
import json
from collections import Counter
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic, _schedule_quote
from examples.benchmarks.openfhe_identity_floor_42 import error_components
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_mlp_42 import (
    ENTRY_TOWERS, LIVE_CAP, RMS_TOWERS, ROWS, SLOTS, STRIDE, TRAINED_POST_RMS,
    _generated_fixture_inputs, _pack, _rms_oracle, fixture, resource_quote,
)
from examples.benchmarks.openfhe_post_rms_domain_control import RELATIVE_TARGET, chebyshev_seed
from examples.benchmarks.openfhe_post_rms_replacement_control import (
    REPEATED_CONTROL, blocked_chebyshev, replacement_plan,
)
from pllm.runtime.ckks_diagonal_chain import CONTEXT_CKKS_ATOL


def parallel_gamma(plan):
    """Build (gamma_mask * scaled_residual) * inverse from the same prefix."""
    product_op, scaled, inverse = unpack_from("<HHH", plan.records[-2])
    gamma_op, product, reserved = unpack_from("<HHH", plan.records[-1])
    if product_op != 1 or (gamma_op, product, reserved) != (3, len(plan.towers) - 2, 0):
        raise ValueError("expected RMS product followed by the gamma mask")
    gamma = np.frombuffer(plan.records[-1], dtype="<f8", offset=6)
    candidate = PackedSchedule(SLOTS, ENTRY_TOWERS, unary=True)
    candidate.records = plan.records[:-2]
    candidate.towers = plan.towers[:-2]
    result = candidate.multiply(candidate.multiply_plain(scaled, gamma), inverse)
    return candidate, result, inverse


def replay(plan, source):
    """Round each packed operation at 42 bits; omit CKKS FFT and RLWE error."""
    arithmetic = RoundedArithmetic(42)
    values = [arithmetic.encode(source)]
    for record in plan.records:
        op, left, right = unpack_from("<HHH", record)
        value = values[left]
        if op == 0:
            result = arithmetic.add(value, values[right])
        elif op == 1:
            result = arithmetic.multiply(value, values[right])
        elif op == 2:
            result = arithmetic.add_plain(value, unpack_from("<d", record, 6)[0])
        elif op in (3, 6):
            coefficients = np.frombuffer(record, dtype="<f8", offset=6)
            operation = arithmetic.multiply_plain if op == 3 else arithmetic.add_plain
            result = operation(value, coefficients)
        elif op == 4:
            result = arithmetic.negate(value)
        elif op == 5:
            result = np.roll(value, -right)
        else:
            raise ValueError(f"unsupported packed opcode {op}")
        values.append(result)
    return values


def comparison():
    data, frozen_plan, expected, schedule = fixture()
    gamma, residuals = _generated_fixture_inputs()
    coefficients, _ = chebyshev_seed(REPEATED_CONTROL)
    phases = []
    serialized = []
    for phase, rows in enumerate(residuals):
        source = _pack(rows)
        reference = expected[phase, 0]
        _, energy = _rms_oracle(rows, gamma)
        plan, output, _ = replacement_plan(
            lambda a, t, _: blocked_chebyshev(a, t, coefficients),
            REPEATED_CONTROL, 0, ENTRY_TOWERS, gamma, ROWS,
        )
        serialized.append(plan.encode(output, output_towers=RMS_TOWERS))
        candidate, result, inverse = parallel_gamma(plan)
        original = replay(plan, source)
        moved = replay(candidate, source)
        if not np.array_equal(original[inverse], moved[inverse]):
            raise ValueError("candidate changed the inverse circuit")
        exact_inverse = energy**-0.5
        # Hold the rounded inverse fixed to isolate the two terminal operators.
        gain_gamma_x = _pack(rows * (TRAINED_POST_RMS.gain * gamma))
        ideal_tail = gain_gamma_x * moved[inverse]
        baseline_quote = _schedule_quote(plan, output)
        candidate_quote = _schedule_quote(candidate, result)
        counts = Counter(unpack_from("<H", record)[0] for record in candidate.records)
        if (plan.records[:-2] != candidate.records[:-2]
                or Counter(unpack_from("<H", record)[0] for record in plan.records) != counts
                or candidate_quote["live_towers"] > LIVE_CAP
                or candidate_quote["output_towers"] != baseline_quote["output_towers"] + 1):
            raise ValueError("unexpected candidate operation mix, depth or live-tower cost")
        phase_result = {
            "baseline_schedule": baseline_quote,
            "candidate_schedule": candidate_quote,
            "shared_inverse_max_relative_error": float(np.max(np.abs(moved[inverse][:ROWS] / exact_inverse - 1))),
            "baseline_rms": error_components(original[-1], reference),
            "candidate_rms": error_components(moved[-1], reference),
            "baseline_tail_max_abs_rounding": float(np.max(np.abs(original[-1] - ideal_tail))),
            "candidate_tail_max_abs_rounding": float(np.max(np.abs(moved[-1] - ideal_tail))),
            "reorder_max_abs_delta": float(np.max(np.abs(original[-1] - moved[-1]))),
            "rms_operations_by_kind": {
                name: counts[opcode]
                for opcode, name in enumerate((
                    "add", "multiply", "add_scalar", "multiply_slots", "negate", "rotate", "add_slots",
                ))
            },
        }
        # A slotwise additive fault at the output of the final CT×CT product
        # still has a gamma mask in the baseline, but not in the candidate.
        gamma_mask = np.frombuffer(plan.records[-1], dtype="<f8", offset=6)
        phase_result["final_product_additive_error_padding_gain"] = {
            "baseline": float(np.max(np.abs(gamma_mask.reshape(-1, STRIDE)[:, ROWS:]))),
            "candidate": 1.0,
        }
        square_output = candidate.multiply(result, result)
        square_quote = _schedule_quote(candidate, square_output)
        if square_quote["output_towers"] != RMS_TOWERS or square_quote["live_towers"] > LIVE_CAP:
            raise ValueError("rounded continuation square exceeded its planned tower budget")
        phase_result["candidate_with_square_schedule"] = square_quote
        arithmetic = RoundedArithmetic(42)
        square = arithmetic.multiply(moved[-1], moved[-1])
        phase_result["candidate_square_max_abs_error"] = float(np.max(np.abs(square - reference**2)))
        for arm in ("baseline_rms", "candidate_rms"):
            rms = phase_result[arm]
            if max(*rms["relative_l2_per_row"], rms["padding_max_abs"]) > RELATIVE_TARGET:
                raise ValueError(f"{arm} failed unchanged RMS bounds on phase {phase}")
        if phase_result["candidate_square_max_abs_error"] > CONTEXT_CKKS_ATOL:
            raise ValueError(f"rounded continuation square failed fixture bound on phase {phase}")
        phases.append(phase_result)

    if not frozen_plan.startswith(b"".join(serialized)) or data != np.asarray(
        [_pack(rows) for rows in residuals], dtype="<f8",
    ).tobytes():
        raise ValueError("replay differs from the generated control inputs or RMS records")
    return {
        "scope": "generated rounded-slot control; no CKKS encryption, resource measurement or native acceptance",
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "baseline_full_plan_sha256": hashlib.sha256(frozen_plan).hexdigest(),
        "rms_target": RELATIVE_TARGET,
        "square_target": CONTEXT_CKKS_ATOL,
        "surrogate_scale_bits": 42,
        "baseline_estimated_aggregate_peak_bytes": resource_quote(data, frozen_plan, schedule)["estimated_peak_bytes"],
        "native_admission": (
            "source audit only: fixed PostMlp42 requires 114 RMS records and a 10-tower output; "
            "candidate RMS yields 11 towers, and appending the square uses 115 records"
        ),
        "phases": phases,
    }


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2, allow_nan=False))
