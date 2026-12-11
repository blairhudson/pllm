"""Generated post-RMS comparison with an ideal, public energy-band selector."""

import json
import math

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic, SLOTS
from examples.benchmarks.openfhe_post_rms_domain_control import BROAD_ENERGY, RELATIVE_TARGET
from examples.benchmarks.openfhe_post_rms_mixed_control import generated_control
from examples.benchmarks.openfhe_post_rms_replacement_control import (
    REPEATED_ENERGY, UPSTREAM_L2_MARGIN, _candidate, blocked_chebyshev,
    inflate_energy, newton_seed,
)
from examples.benchmarks.openfhe_post_rms_single_distractor import generated_full_count_control


def compare():
    # Adjacent bands overlap. Each condition number is 20; the polynomial
    # sees the same affine coordinate in all three. Band choice is an oracle
    # in this experiment: revealing a secret row's band would leak energy.
    bands = [(scale / 64, scale * 5 / 16) for scale in (1 / 64, 1 / 4, 4)]
    low, high = BROAD_ENERGY
    assert bands[0][0] <= low and high <= bands[-1][1]
    assert all(left[1] >= right[0] for left, right in zip(bands, bands[1:]))
    mixed = generated_control()["mixed"]
    dense = generated_full_count_control()
    points = [*REPEATED_ENERGY, *inflate_energy(REPEATED_ENERGY, UPSTREAM_L2_MARGIN)]
    for result in (mixed, dense):
        for name in ("ideal_minimum", "ideal_maximum", "error_ball_minimum", "error_ball_maximum"):
            points.extend(result[name])
    assert all(any(a <= x <= b for a, b in bands) for x in points)
    rounded = RoundedArithmetic(42)
    arms = []
    for a, b in bands:
        coeff, tail = newton_seed((a, b), 0)
        probes = [a, b, *(x for band in bands for x in band if a <= x <= b),
                  *(x for x in points if a <= x <= b)]
        encoded = rounded.encode(np.asarray(probes))
        t = rounded.add_plain(rounded.multiply_plain(encoded, 2 / (b - a)), -(a + b) / (b - a))
        inverse = blocked_chebyshev(rounded, t, coeff)
        error = float(np.max(np.abs(np.sqrt(probes) * inverse - 1)))
        arm = _candidate((a, b), blocked_chebyshev, 42)
        if max(error, arm["max_sampled_relative_error"]) > RELATIVE_TARGET:
            raise ValueError("generated band arithmetic exceeds target")
        # For exact input x and perturbed energy x+delta inside this band:
        # |(1+poly_error)/sqrt(1+delta/x)-1| <= (1+tail)/sqrt(1-d)-1.
        # Reserve half the target for all remaining normalized-output error.
        d = -math.expm1(2 * (math.log1p(tail) - math.log1p(RELATIVE_TARGET / 2)))
        arms.append({"band": (a, b), **arm, "selected_probe_error": error,
                     "energy_abs_error_allowance_if_both_in_band": a * d})
    return {
        "scope": "ideal public selector; no encrypted selection, RLWE error or trained coverage",
        "repeated_ideal": REPEATED_ENERGY, "mixed_ideal": [mixed["ideal_minimum"], mixed["ideal_maximum"]],
        "dense_generated_ideal": [dense["ideal_minimum"], dense["ideal_maximum"]],
        "direct_broad": _candidate(BROAD_ENERGY, blocked_chebyshev, 42),
        "bands": arms, "slots_per_ciphertext": SLOTS,
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
