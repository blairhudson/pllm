"""Bounded binary64 interval scans for the post-RMS public domain."""

import math

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import GENERATED_POST_RMS, HIDDEN, WIDTH
from examples.benchmarks.openfhe_post_rms_certificate import hash_shape, source_hasher


MAX_BATCH_ROWS = 256
HEAD_WIDTH = WIDTH // 2
# Include the exact reference's square-root grid enclosure as well.
REFERENCE_ROOT_SLACK = 2.0**-80


def _down(value):
    return np.nextafter(value, -np.inf)


def _up(value):
    return np.nextafter(value, np.inf)


def _squares_sum(values, outward):
    total = np.zeros(len(values))
    for column in values.T:
        total = outward(total + outward(column * column))
    return np.maximum(0, total)


def _root_lower(bound):
    return np.maximum(0, _down(_down(np.sqrt(bound)) - REFERENCE_ROOT_SLACK))


def _root_upper(bound):
    return _up(_up(np.sqrt(bound)) + REFERENCE_ROOT_SLACK)


def _dot(low, high, weights, bias):
    # Round each binary64 product and each addition outward. Do not rely on
    # a BLAS reduction order, subnormal behavior of a vendor kernel, or FMA.
    shape = (len(low), len(weights))
    lower = np.broadcast_to(bias, shape).copy()
    upper = lower.copy()
    for i, coeff in enumerate(weights.T):
        if not coeff.any():
            continue
        positive = coeff >= 0
        left, right = low[:, i, None], high[:, i, None]
        lower = _down(lower + _down(np.where(positive, left, right) * coeff))
        upper = _up(upper + _up(np.where(positive, right, left) * coeff))
    return lower, upper


def normalized_bounds(block, gamma, epsilon):
    low = _root_lower(_down(_down(_squares_sum(block, _down) / HIDDEN) + epsilon))[:, None]
    high = _root_upper(_up(_up(_squares_sum(block, _up) / HIDDEN) + epsilon))[:, None]
    lo = _down(block / np.where(block >= 0, high, low))
    hi = _up(block / np.where(block >= 0, low, high))
    return (
        _down(np.where(gamma >= 0, lo, hi) * gamma),
        _up(np.where(gamma >= 0, hi, lo) * gamma),
    )


def _project(block, gamma, value_weight, value_bias, output_weight, epsilon):
    value_lo, value_hi = _dot(*normalized_bounds(block, gamma, epsilon), value_weight, value_bias)
    zero = np.zeros(WIDTH)
    return (
        _dot(value_lo, value_hi, output_weight[:, :HEAD_WIDTH], zero),
        _dot(value_lo, value_hi, output_weight[:, HEAD_WIDTH:], zero),
    )


def repeated_token_energy_extrema(batches, gamma, value_weight, value_bias, output_weight,
                                  profile, *, vocabulary_size, observe_batch=None):
    """Enclose both energy extrema on an ordered, already bound public source.

    In a repeated-token causal prefix every V is the same, and each exact
    softmax row sums to one. The two heads therefore contribute their two
    projections of the same V, regardless of Q/K and position.
    """
    min_lower = min_upper = math.inf
    max_lower = max_upper = 0.0
    seen = 0
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            for block in batches:
                if (block.ndim != 2 or block.shape[1] != HIDDEN
                        or not 1 <= len(block) <= min(MAX_BATCH_ROWS, vocabulary_size - seen)):
                    raise ValueError("invalid public embedding batch")
                seen += len(block)
                rows = np.asarray(block, dtype=np.float64)
                if not np.isfinite(rows).all():
                    raise ValueError("nonfinite public embeddings")
                (lo0, hi0), (lo1, hi1) = _project(
                    rows, gamma, value_weight, value_bias, output_weight, profile.epsilon,
                )
                skip = rows[:, :WIDTH]
                left = _down(skip + _down(lo0 + lo1))
                right = _up(skip + _up(hi0 + hi1))
                near = np.maximum(0, np.maximum(left, -right))
                far = np.maximum(np.abs(left), np.abs(right))
                factor = profile.gain**2
                lower = _down(_down(_down(_squares_sum(near, _down) / WIDTH) + profile.epsilon) * factor)
                upper = _up(_up(_up(_squares_sum(far, _up) / WIDTH) + profile.epsilon) * factor)
                if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
                    raise ValueError("nonfinite repeated-token energy enclosure")
                if observe_batch is not None:
                    observe_batch(seen - len(rows), rows, lower, upper)
                min_lower = min(min_lower, float(lower.min()))
                min_upper = min(min_upper, float(upper.min()))
                max_lower = max(max_lower, float(lower.max()))
                max_upper = max(max_upper, float(upper.max()))
    except FloatingPointError as exc:
        raise ValueError("nonfinite repeated-token energy arithmetic") from exc
    if not seen or seen != vocabulary_size:
        raise ValueError("incomplete public embedding stream")
    return (min_lower, min_upper), (max_lower, max_upper)


def _energy_bounds(batches, gamma, value_weight, value_bias, output_weight, epsilon, error, gain, *, check=None):
    skips = []
    box_lo = np.full((2, WIDTH), np.inf)
    box_hi = np.full((2, WIDTH), -np.inf)
    for block in batches:
        skips.append(block[:, :WIDTH].copy())
        binary64 = np.asarray(block, dtype=np.float64)
        if not np.isfinite(binary64).all():
            raise ValueError("missing or nonfinite public source facts")
        for head, (lo, hi) in enumerate(_project(binary64, gamma, value_weight, value_bias, output_weight, epsilon)):
            box_lo[head] = np.minimum(box_lo[head], lo.min(axis=0))
            box_hi[head] = np.maximum(box_hi[head], hi.max(axis=0))

    lo = _down(box_lo[0] + box_lo[1])
    hi = _up(box_hi[0] + box_hi[1])
    minimum, maximum = math.inf, 0
    for skip in skips:
        if check is not None:
            check()
        skip = np.asarray(skip, dtype=np.float64)
        left, right = _down(skip + lo), _up(skip + hi)
        near = np.maximum(0, np.maximum(left, -right))
        far = np.maximum(np.abs(left), np.abs(right))
        minimum = min(minimum, _squares_sum(near, _down).min())
        maximum = max(maximum, _squares_sum(far, _up).max())
    low = max(0, _down(_root_lower(minimum) - error))
    high = _up(_root_upper(maximum) + error)
    return (
        float(_down(_down(_down(low * low) / WIDTH) + epsilon) * gain**2),
        float(_up(_up(_up(high * high) / WIDTH) + epsilon) * gain**2),
    )


def certify_batched(source, *, embeddings, gamma, value_weight, value_bias, output_weight,
                    upstream_error, batch_rows=MAX_BATCH_ROWS):
    """Hash each owned batch before consuming it; publish only after the source matches."""
    if type(batch_rows) is not int or not 1 <= batch_rows <= MAX_BATCH_ROWS:
        raise ValueError("invalid public certificate batch size")
    if (upstream_error is None or not math.isfinite(upstream_error) or upstream_error < 0
            or float(upstream_error) != upstream_error):
        raise ValueError("missing or invalid uniform upstream error")
    shapes = ((HIDDEN,), (HEAD_WIDTH, HIDDEN), (HEAD_WIDTH,), (WIDTH, WIDTH))
    operands = (gamma, value_weight, value_bias, output_weight)
    if (type(embeddings) is not np.ndarray or source.vocabulary_size < 1
            or embeddings.shape != (source.vocabulary_size, HIDDEN)
            or any(np.shape(a) != shape for a, shape in zip(operands, shapes, strict=True))):
        raise ValueError("missing or nonfinite public source facts")

    def own(array):
        if np.asarray(array).dtype.kind not in "fiu":
            raise ValueError("missing or nonfinite public source facts")
        block = np.array(array, dtype="<f8", order="C", copy=True)
        if not np.isfinite(block).all():
            raise ValueError("missing or nonfinite public source facts")
        return block

    digest = source_hasher()
    hash_shape(digest, embeddings.shape)

    def batches():
        for start in range(0, source.vocabulary_size, batch_rows):
            block = own(embeddings[start:start + batch_rows])
            digest.update(memoryview(block).cast("B"))
            yield block

    profile = GENERATED_POST_RMS
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            arrays = tuple(map(own, operands))
            lower, upper = _energy_bounds(batches(), *arrays, profile.epsilon, float(upstream_error), profile.gain)
    except FloatingPointError as exc:
        raise ValueError("nonfinite public energy bound") from exc
    for array in arrays:
        hash_shape(digest, array.shape)
        digest.update(memoryview(array).cast("B"))
    if digest.hexdigest() != source.sha256:
        raise ValueError("public source digest mismatch")
    interval_low, interval_high = profile.binding()["scaled_energy"]
    return {
        "source": {"sha256": source.sha256, "vocabulary_size": source.vocabulary_size},
        "geometry": {"hidden": HIDDEN, "query_heads": 2, "kv_heads": 1, "head_width": HEAD_WIDTH},
        "profile": profile.binding(),
        "uniform_upstream_error_l2": float(upstream_error),
        "scaled_energy_bounds": [lower, upper],
        "status": "fits" if interval_low <= lower <= upper <= interval_high else "not-certified",
    }
