"""Packed CKKS SwiGLU over feature-major slots with interleaved rows."""

import numpy as np

from .ckks_diagonal_chain import dense_projection_diagonals
from .ckks_normalization import packed_rms_norm
from .ckks_softmax import polynomial


GATE_RANGE = 3.0
ACTIVATION_SCALE = 2.0

# Chebyshev interpolation of 3*sqrt(z)*tanh(3*sqrt(z)/2)/4 on [0, 1],
# converted to the power basis with the constant forced to zero.
_SILU_EVEN = (
    0.0,
    1.1249768163454372,
    -0.8431140887682553,
    0.752483477024406,
    -0.6528294750206579,
    0.5014490363495411,
    -0.298128107658867,
    0.11447817051076625,
    -0.02045485528975001,
)


def packed_silu(arithmetic, scaled_gate):
    """Evaluate SiLU(gate)/2 from encrypted gate/3, on the public gate interval."""
    even = polynomial(arithmetic, arithmetic.multiply(scaled_gate, scaled_gate), _SILU_EVEN)
    odd = arithmetic.multiply_plain(scaled_gate, GATE_RANGE / (2 * ACTIVATION_SCALE))
    return arithmetic.add(even, odd)


def mlp_projection_diagonals(gate, up, down, width, baby_count):
    """Return gate, up and down BSGS coefficients with public SiLU gains folded."""
    def diagonals(weight, scale):
        padded = np.zeros((width, width))
        padded[:weight.shape[0], :weight.shape[1]] = weight * scale
        return dense_projection_diagonals(
            padded, input_width=width, tile_width=width, baby_count=baby_count,
        )[0, 0]

    return diagonals(gate, 1 / GATE_RANGE), diagonals(up, 1), diagonals(down, ACTIVATION_SCALE)


def _dense_tiles(a, source, diagonals, active_rows, row_stride, baby_count):
    """Apply public BSGS tiles, sharing baby rotations and encoding one mask at a time."""
    babies = [source]
    for _ in range(1, baby_count):
        babies.append(a.rotate(babies[-1], row_stride))

    slots = a.encoder.slot_count()
    for tile in diagonals:
        result = None
        for start in reversed(range(0, len(tile), baby_count)):
            if result is not None:
                result = a.rotate(result, row_stride * baby_count)
            for baby, weights in zip(babies, tile[start:start + baby_count], strict=True):
                if not weights.any():
                    continue
                coefficients = np.zeros((slots // row_stride, row_stride))
                coefficients[:, :active_rows] = weights[:, None]
                term = a.multiply_plain(baby, coefficients.ravel().tolist())
                result = term if result is None else a.add(result, term)
        if result is None:
            result = a.multiply_plain(source, [0.0] * slots)
        yield result


def packed_mlp_residual(a, residual, gamma, gate, up, down, *, active_rows, row_stride,
                        epsilon, input_gain, rotation_keys, baby_count=8):
    """Execute post-attention RMSNorm, gated MLP and residual in one ciphertext context.

    This one-tile recipe accepts public weights shaped (intermediate, hidden)
    for gate/up and (hidden, intermediate) for down. It requires padding at
    ingress and prior admission of the public RMS energy and gate intervals.
    The evaluator does not inspect private activation ranges.
    """
    slots = a.encoder.slot_count()
    if row_stride < 1 or slots % row_stride or not 1 <= active_rows <= row_stride:
        raise ValueError("invalid packed MLP row layout")
    width = slots // row_stride
    gamma = np.asarray(gamma, dtype=np.float64)
    gate, up, down = (np.asarray(weight, dtype=np.float64) for weight in (gate, up, down))
    if (gamma.ndim != 1 or not 1 <= gamma.size <= width
            or gate.ndim != 2 or gate.shape[1] != gamma.size or not 1 <= gate.shape[0] <= width
            or up.shape != gate.shape or down.shape != gate.T.shape):
        raise ValueError("weights do not fit the packed MLP tile")
    rotation_keys = tuple(rotation_keys)
    if (not 1 <= baby_count < width or width % baby_count
            or row_stride not in rotation_keys or row_stride * baby_count not in rotation_keys):
        raise ValueError("invalid packed MLP baby/giant rotations")

    gate_tile, up_tile, down_tile = mlp_projection_diagonals(gate, up, down, width, baby_count)
    normalized = packed_rms_norm(
        a, residual, gamma, active_rows=active_rows, row_stride=row_stride,
        epsilon=epsilon, input_gain=input_gain, rotation_keys=rotation_keys,
    )
    gate_ct, up_ct = _dense_tiles(a, normalized, (gate_tile, up_tile), active_rows, row_stride, baby_count)
    gated = a.multiply(packed_silu(a, gate_ct), up_ct)
    delta, = _dense_tiles(a, gated, (down_tile,), active_rows, row_stride, baby_count)
    return a.add(residual, delta)
