"""Checkpoint-free cost of blending three inverse roots with ideal encrypted labels."""

import json
import math
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    RoundedArithmetic, SLOTS, TRAINED_POST_RMS, _schedule_quote,
)
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_mlp_42 import ROWS, WIDTH, fixture
from examples.benchmarks.openfhe_post_rms_domain_control import (
    BROAD_ENERGY, RELATIVE_TARGET, degree_error_floor,
)
from examples.benchmarks.openfhe_post_rms_replacement_control import (
    _candidate, blocked_chebyshev, newton_seed, replacement_plan,
)
from pllm.runtime.ckks_mlp import ACTIVATION_SCALE, GATE_RANGE, packed_silu


def generated_terminal_error():
    inputs, _, expected, schedule = fixture()
    residual = np.frombuffer(inputs, "<f8").reshape(2, WIDTH, -1)[:, :, :ROWS].transpose(0, 2, 1)
    reference = expected.reshape(2, 2, WIDTH, -1)[:, :, :, :ROWS].transpose(0, 1, 3, 2)
    rng = np.random.default_rng(1043)
    gate_w, up_w, down_w = [
        np.eye(WIDTH) * strength + rng.choice((-2**-12, 2**-12), (WIDTH, WIDTH))
        for strength in (0.75, 0.5, 0.25)
    ]
    energy = np.array(schedule["scaled_energies"])
    low, high = BROAD_ENERGY
    rounded = RoundedArithmetic(42)
    t = rounded.add_plain(rounded.multiply_plain(rounded.encode(energy), 2 / (high-low)),
                          -(high+low) / (high-low))
    inverse = blocked_chebyshev(rounded, t, newton_seed(BROAD_ENERGY, 0)[0])
    normalized = rounded.multiply_plain(
        rounded.multiply(residual * TRAINED_POST_RMS.gain, inverse[:, :, None]),
        np.linspace(0.75, 1.25, WIDTH),
    )
    gate = normalized @ gate_w.T
    assert np.max(np.abs(gate)) <= GATE_RANGE
    activated = ACTIVATION_SCALE * packed_silu(rounded, rounded.encode(gate / GATE_RANGE))
    result = residual + ((normalized @ up_w.T) * activated) @ down_w.T
    return {
        "max_rms_relative_row_l2": float(np.max(np.linalg.norm(normalized-reference[:, 0], axis=2)
                                                / np.linalg.norm(reference[:, 0], axis=2))),
        "max_mlp_skip_absolute": float(np.max(np.abs(result-reference[:, 1]))),
    }


def compare():
    bands = [(scale / 64, scale * 5 / 16) for scale in (1 / 64, 1 / 4, 4)]
    gamma = np.ones(TRAINED_POST_RMS.width)
    # Reuse the exact RMS programs, sharing their identical reduction prefix.
    # Inputs: residual plus three free, exact, encrypted one-hot masks.
    blend = PackedSchedule(SLOTS, 20, unary=True)
    blend.towers.extend([20] * 3)
    common = {}
    selected = None
    roots = []
    for band, domain in enumerate(bands):
        coeff, _ = newton_seed(domain, 0)
        roots.append(coeff)
        plan, out, _ = replacement_plan(
            lambda a, t, _: blocked_chebyshev(a, t, coeff), domain, 0, 20, gamma, 4,
        )
        mapping = [0]
        for record, towers in zip(plan.records, plan.towers[1:], strict=True):
            op, left, right = unpack_from("<HHH", record)
            left = mapping[left]
            if op in (0, 1):
                right = mapping[right]
            key = (op, left, right, record[6:])
            if key not in common:
                common[key] = blend._append(op, left, right, towers, record[6:])
            mapping.append(common[key])
        masked = blend.multiply(mapping[out], band + 1)
        selected = masked if selected is None else blend.add(selected, masked)
    quote = _schedule_quote(blend, selected)
    broad = _candidate(BROAD_ENERGY, blocked_chebyshev, 42)
    # At the broad upper endpoint, transfer eta of the correct label to the
    # lowest band. Even with perfect branch arithmetic the relative error
    # changes by eta * sqrt(E) * (p_low(E) - p_high(E)).
    energy = BROAD_ENERGY[1]
    predictions = [
        math.sqrt(energy) * np.polynomial.chebyshev.chebval((2*energy-a-b)/(b-a), coeff)
        for (a, b), coeff in zip(bands, roots, strict=True)
    ]
    slope = abs(predictions[0] - predictions[-1])
    return {
        "single_interval": broad,
        "single_interval_generated_active_rows_clear_projections": generated_terminal_error(),
        "three_band_degrees": [len(c) - 1 for c in roots],
        "ideal_encrypted_label_blend": quote,
        "terminal_towers_after_eight_more_drops": quote["output_towers"] - 8,
        "off_band_label_error_slope_at_upper_endpoint": slope,
        "label_transfer_for_one_relative_error_budget": RELATIVE_TARGET / slope,
        # Even discarding the affine-coordinate drop, raw summed squares at
        # 19 towers must deliver an inverse at 12 for residual and gamma at 10.
        "optimistic_max_degree_in_energy": 2**(19-12),
        "degree_128_uniform_relative_error_floor": degree_error_floor(BROAD_ENERGY, 128),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
