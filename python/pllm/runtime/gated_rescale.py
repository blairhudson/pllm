"""Bounded shared Q24-to-Q12 rescale inside the trusted client."""

import json
from secrets import token_bytes

import numpy as np

from pllm import _native


CHANNELS = 32
_SETTINGS = (32, 12, "floor", "fused", "interval_dcf")


def client_work_bytes(rows, width):
    resources = json.loads(_native.shared_rescale_resources(_SETTINGS, rows * CHANNELS))
    # Full replacement tensor plus conversion, packed input and returned words.
    return resources["protocol_allocation_estimate_bytes"] + rows * (4 * width + 64 * CHANNELS)


def rescale_activation(activation, binding):
    if (activation.ndim not in {2, 3} or (activation.ndim == 3 and activation.shape[0] != 1)
            or not 1 <= activation.shape[-2] <= 8 or activation.shape[-1] < CHANNELS
            or activation.dtype != np.float32):
        raise ValueError("gated rescale requires a batch-one FP32 activation with one to eight rows")
    selected = activation[..., :CHANNELS]
    scaled = np.floor(selected.astype(np.float64) * (1 << 24))
    limit = 1 << 31
    if not np.isfinite(scaled).all() or ((scaled < -limit) | (scaled >= limit)).any():
        raise ValueError("MLP activation exceeds the signed Q24 input range")
    codes = scaled.astype("<i8")
    encoded, _ = _native.shared_rescale_benchmark(
        codes.tobytes(), _SETTINGS, binding, token_bytes(32),
    )
    # Native verifies both floor and sign before returning either. Only the
    # rescaled activation enters the prepared projection.
    recovered = np.frombuffer(encoded, dtype="<i4").reshape(*codes.shape, 2)
    output = activation.copy()
    output[..., :CHANNELS] = recovered[..., 0].astype(np.float32) / (1 << 12)
    return output
