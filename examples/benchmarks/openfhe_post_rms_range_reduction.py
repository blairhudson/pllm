"""Checkpoint-free broad Newton and conditional private-factor cost comparison."""

import json
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic, TRAINED_POST_RMS, _schedule_quote
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_rms_replacement_control import (
    BROAD_ENERGY, SLOTS, _candidate, blocked_chebyshev, newton_seed, replacement_plan,
)


def compare():
    low, high = 1 / 64, 5 / 16
    profile = TRAINED_POST_RMS
    gamma = np.linspace(0.75, 1.25, profile.width)
    coeff, tail = newton_seed((low, high), 0)
    base, _, _ = replacement_plan(lambda a, t, _: blocked_chebyshev(a, t, coeff),
                                  (low, high), 0, 20, gamma, 4)
    # Three ciphertext inputs at entry: residual, 2*s/(width*(high-low)),
    # sqrt(s). Factor ingress/conversion is absent; this quotes CKKS only.
    plan = PackedSchedule(SLOTS, 20)
    values = [0]
    for record in base.records:
        op, left, right = unpack_from("<HHH", record)
        if op == 3:
            break
        if op == 1:
            scaled_residual = values[left]
        rhs = values[right] if op in (0, 1) else right
        values.append(plan._append(op, values[left], rhs, base.towers[len(values)], record[6:]))
    active = np.tile(np.arange(profile.row_stride) < 4, profile.width)
    summed = plan.add_plain(values[-1], active * (profile.width * profile.epsilon * profile.gain**2))
    scaled = plan.multiply(scaled_residual, 2)
    t = plan.add_plain(plan.multiply(summed, 1), -active.astype(float) * ((high + low) / (high - low)))
    inverse = blocked_chebyshev(plan, t, coeff)
    gamma_mask = np.frombuffer(base.records[-1], dtype="<f8", offset=6)
    output = plan.multiply_plain(plan.multiply(scaled, inverse), gamma_mask)
    quote = _schedule_quote(plan, output)

    rounded = RoundedArithmetic(42)
    maximum = 0.0
    for factor in (64, 4, 0.25):
        energy = np.linspace(low / factor, high / factor, 16385)
        coordinate = rounded.add_plain(
            rounded.multiply_plain(rounded.encode(energy * profile.width),
                                   2 * factor / (profile.width * (high - low))),
            -(high + low) / (high - low),
        )
        prediction = np.sqrt(factor) * blocked_chebyshev(rounded, coordinate, coeff)
        maximum = max(maximum, float(np.max(np.abs(np.sqrt(energy) * prediction - 1))))
    return {
        "broad_newton": _candidate(BROAD_ENERGY, blocked_chebyshev, 42, rounds=1),
        "conditional_exact_factor_ckks_only": quote,
        "conditional_terminal_towers": quote["output_towers"] - 8,
        "conditional_ideal_inverse_relative_bound": tail,
        "conditional_sampled_relative_error": maximum,
        "conversion_status": "absent: one CKKS energy export and two correlated factor returns per phase",
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
