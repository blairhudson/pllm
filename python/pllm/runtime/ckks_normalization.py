"""Packed CKKS RMSNorm over feature-major slots with interleaved token rows."""

import math

import numpy as np

from .ckks_softmax import double_to, polynomial


# Degree-12 Chebyshev interpolant of (1.25 + 0.75*t)^(-1/2) on [-1, 1],
# expressed in the power basis. The interval is for scaled mean-square + epsilon.
SCALED_ENERGY_RANGE = (0.5, 2.0)
_INVERSE_RMS = (
    0.8944271909999162,
    -0.2683261085947328,
    0.12074647863795637,
    -0.06043050416008386,
    0.031729237895521276,
    -0.01667629448551148,
    0.009157972878413675,
    -0.006669119017341419,
    0.003778726221886821,
    0.0004677113613087585,
    -0.000291172442617747,
    -0.0019188368226843102,
    0.0011115983624432164,
)


def packed_rms_norm(a, source, weight, *, active_rows, row_stride, epsilon, input_gain, rotation_keys,
                    inverse_root=None, inverse_gain=1):
    """Normalize encrypted rows; inactive rows and padded features stay zero.

    The caller admits a numeric profile with scaled active row energies in
    ``SCALED_ENERGY_RANGE``. This circuit performs no private range check.
    Input features beyond ``weight`` must be zero. ``input_gain`` is a public
    power of two and cancels in RMSNorm. An optional ``inverse_root(a, t)``
    evaluates ``inverse_gain`` times the inverse root of midpoint + radius*t
    on the same domain. The final product divides the input gain by this
    power of two; energy always uses the full input gain.
    """
    slots = a.encoder.slot_count()
    weight = np.asarray(weight, dtype=np.float64)
    if (row_stride < 1 or slots % row_stride or not 1 <= active_rows <= row_stride
            or (slots // row_stride).bit_count() != 1 or weight.ndim != 1
            or not 1 <= weight.size <= slots // row_stride or not np.isfinite(weight).all()
            or not math.isfinite(epsilon) or epsilon < 0
            or input_gain < 1 or input_gain.bit_count() != 1
            or type(inverse_gain) is not int or not 1 <= inverse_gain <= input_gain
            or inverse_gain.bit_count() != 1 or (inverse_gain != 1 and inverse_root is None)):
        raise ValueError("invalid packed RMSNorm profile")

    # Each doubling sums a new disjoint group of features for every row.
    # Compose the rotation from a smaller admitted key if necessary.
    rotation_keys = tuple(rotation_keys)
    rotations = []
    for bit in range((slots // row_stride).bit_length() - 1):
        step = row_stride << bit
        key = max((key for key in rotation_keys if 0 < key <= step and step % key == 0), default=0)
        if not key:
            raise ValueError("packed RMSNorm requires an unavailable rotation")
        rotations.append((key, step // key))

    direct = double_to(a, source, input_gain // inverse_gain)
    scaled = double_to(a, direct, inverse_gain)
    energy = a.multiply(scaled, scaled)
    for key, count in rotations:
        rotated = energy
        for _ in range(count):
            rotated = a.rotate(rotated, key)
        energy = a.add(energy, rotated)

    low, high = SCALED_ENERGY_RANGE
    midpoint, radius = (high + low) / 2, (high - low) / 2
    active = np.tile(np.arange(row_stride) < active_rows, slots // row_stride)
    t = a.multiply_plain(energy, (active / (radius * weight.size)).tolist())
    t = a.add_plain(t, (active * ((epsilon * input_gain**2 - midpoint) / radius)).tolist())
    inverse = polynomial(a, t, _INVERSE_RMS) if inverse_root is None else inverse_root(a, t)
    normalized = a.multiply(direct, inverse)
    gamma = np.zeros((slots // row_stride, row_stride))
    gamma[:weight.size, :active_rows] = weight[:, None]
    return a.multiply_plain(normalized, gamma.ravel().tolist())
