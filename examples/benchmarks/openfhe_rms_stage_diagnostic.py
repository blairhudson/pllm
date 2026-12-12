"""Clear stage references for the fixed generated OpenFHE RMS diagnostic."""

from hashlib import sha256
import json
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_identity_floor_42 import error_components
from examples.benchmarks.openfhe_post_mlp_42 import (
    ROWS, SLOTS, STRIDE, TRAINED_POST_RMS, WIDTH, fixture,
)


FIXTURE_SHA256 = "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
PLAN_SHA256 = "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"
# One-based result IDs in each serialized RMS program, after the normal rescale.
STAGES = {"square": (5, 19), "reduced": (21, 19), "pre_mask": (113, 11), "masked": (114, 10)}


def _clear_stages(data, plan):
    if sha256(data).hexdigest() != FIXTURE_SHA256 or sha256(plan).hexdigest() != PLAN_SHA256:
        raise ValueError("not the reviewed generated RMS fixture and plan")
    offset = 0
    stages = []
    gamma = []
    for residual in np.frombuffer(data, dtype="<f8").reshape(2, SLOTS):
        count, = unpack_from("<H", plan, offset)
        offset += 2
        values = [residual]
        for record in range(1, count + 1):
            op, left, rhs = unpack_from("<HHH", plan, offset)
            offset += 6
            source = values[left]
            if op in (2, 3, 6):
                size = 1 if op == 2 else SLOTS
                coefficients = np.frombuffer(plan, dtype="<f8", count=size, offset=offset)
                offset += size * 8
                value = source * coefficients if op == 3 else source + coefficients
                if record == STAGES["masked"][0]:
                    gamma.append(coefficients)
            elif op == 0:
                value = source + values[rhs]
            elif op == 1:
                value = source * values[rhs]
            elif op == 4:
                value = -source
            elif op == 5:
                value = np.roll(source, -rhs)
            else:
                raise ValueError("unknown packed RMS operation")
            values.append(value)
        stages.append([values[record] for record, _ in STAGES.values()])
    return np.asarray(stages), np.asarray(gamma)


def _summarize(actual, reference, gamma, ideal):
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("expected finite two-phase generated RMS stage observations")
    results = []
    for observed, clear, mask, oracle in zip(actual, reference, gamma, ideal, strict=True):
        square, reduced, pre_mask, masked = observed
        # The 128-feature binary-tree reduction sums every feature once per
        # lane. Use an independent sum of decoded squares, not a second copy
        # of the evaluator's rotate/add sequence.
        square_sum = np.sum(square.reshape(WIDTH, STRIDE), axis=0)
        return_to_rms_units = pre_mask * mask
        results.append({
            **{name: error_components(value, expected) for name, value, expected
               in zip(STAGES, observed, clear, strict=True)},
            "reduction_vs_decoded_square_sum": error_components(reduced, np.tile(square_sum, WIDTH)),
            "reduction_active_row_spread": np.ptp(reduced.reshape(WIDTH, STRIDE)[:, :ROWS], axis=0).tolist(),
            "mask_vs_decoded_pre_mask": error_components(masked, return_to_rms_units),
            "masked_vs_ideal_rms": error_components(masked, oracle),
        })
    return results


def clear_report():
    data, plan, expected, _ = fixture()
    reference, gamma = _clear_stages(data, plan)
    # Independently check square, energy broadcast and final gamma geometry.
    scaled = TRAINED_POST_RMS.gain * np.frombuffer(data, dtype="<f8").reshape(2, WIDTH, STRIDE)
    square = scaled**2
    np.testing.assert_array_equal(reference[:, 0], square.reshape(2, SLOTS))
    np.testing.assert_allclose(reference[:, 1].reshape(2, WIDTH, STRIDE),
                               np.broadcast_to(square.sum(axis=1, keepdims=True), square.shape),
                               rtol=1e-14, atol=0)
    np.testing.assert_array_equal(reference[:, 2] * gamma, reference[:, 3])
    return {
        "scope": "clear generated references; no native observations",
        "fixture_sha256": FIXTURE_SHA256,
        "plan_sha256": PLAN_SHA256,
        "stage_record_and_towers": STAGES,
        "phases": _summarize(reference, reference, gamma, expected[:, 0]),
    }


if __name__ == "__main__":
    print(json.dumps(clear_report(), indent=2, allow_nan=False))
