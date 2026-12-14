"""Binary64 replay of both serialized RMS plans, generated 044f1d80 fixture only."""

import hashlib
import json

import numpy as np

from examples.benchmarks.openfhe_packed_schedule import packed_records
from examples.benchmarks.openfhe_post_mlp_42 import ROWS, SLOTS, STRIDE, WIDTH, fixture


def replay(data, plan):
    if (hashlib.sha256(data).hexdigest() != "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
            or hashlib.sha256(plan).hexdigest() != "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"):
        raise ValueError("not the reviewed generated RMS fixture")
    outputs = []
    offset = 0
    for residual in np.frombuffer(data, dtype="<f8").reshape(2, SLOTS):
        values = [residual]
        for op, left, rhs, coeff, offset in packed_records(plan, offset, 114, SLOTS):
            x = values[left]
            if op == 0:
                result = x + values[rhs]
            elif op == 1:
                result = x * values[rhs]
            elif op in (2, 6):
                result = x + coeff
            elif op == 3:
                result = x * coeff
            elif op == 4:
                result = -x
            else:  # EvalRotate with positive index rotates slots left.
                result = np.roll(x, -rhs)
            values.append(result)
        outputs.append(values[-1])
    return np.asarray(outputs).reshape(2, WIDTH, STRIDE)


def row_components(actual, reference):
    """Signed projection and orthogonal L2, both relative to the reference norm."""
    ref = reference[:, :, :ROWS]
    error = actual[:, :, :ROWS] - ref
    norm = np.linalg.norm(ref, axis=1)
    parallel = np.sum(error * ref, axis=1) / norm**2
    orthogonal = error - parallel[:, None, :] * ref
    return parallel, np.linalg.norm(orthogonal, axis=1) / norm


def comparison():
    data, plan, expected, _ = fixture()
    clear = replay(data, plan)
    oracle = expected[:, 0].reshape(clear.shape)
    parallel, orthogonal = row_components(clear, oracle)
    return {
        "scope": "generated binary64 serialized RMS vs same-input ideal",
        "fixture_sha256": hashlib.sha256(data).hexdigest(), "plan_sha256": hashlib.sha256(plan).hexdigest(),
        "records_per_phase": [114, 114],
        "active_relative_l2": np.hypot(parallel, orthogonal).tolist(),
        "active_signed_parallel": parallel.tolist(), "active_orthogonal_l2": orthogonal.tolist(),
        "padding_max_abs": np.max(np.abs((clear - oracle)[:, :, ROWS:]), axis=(1, 2)).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2, allow_nan=False))
