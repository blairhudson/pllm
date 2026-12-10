"""Exact-arithmetic reference for a public vocabulary residual certificate."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import struct

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import GENERATED_POST_RMS, HIDDEN, WIDTH


@dataclass(frozen=True)
class PublicSource:
    sha256: str
    vocabulary_size: int


def source_hasher():
    return hashlib.sha256(b"openfhe-post-rms-public-source/v1\0")


def hash_shape(digest, shape):
    digest.update(struct.pack("<Q", len(shape)))
    digest.update(struct.pack(f"<{len(shape)}Q", *shape))


def source_digest(*arrays):
    """Commit the complete ordered vocabulary and the selected public tensors."""
    digest = source_hasher()
    for array in arrays:
        array = np.asarray(array, dtype="<f8", order="C")
        hash_shape(digest, array.shape)
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _sqrt_bounds(value):
    # Floor sqrt(value) on an exact binary grid. Avoid relying on libm rounding.
    scale = 1 << 80
    root = math.isqrt((value.numerator * scale**2) // value.denominator)
    low = Fraction(root, scale)
    return low, low if low**2 == value else Fraction(root + 1, scale)


def _outward_float(value, direction):
    rounded = float(value)
    if direction * Fraction(rounded) < direction * value:
        rounded = math.nextafter(rounded, math.copysign(math.inf, direction))
    if not math.isfinite(rounded):
        raise ValueError("nonfinite public energy bound")
    return rounded


def certify_generated(source, *, embeddings, gamma, value_weight, value_bias, output_weight, upstream_error):
    """Enclose all causal subsets of the entire declared public vocabulary.

    The supplied uniform error is an L2 bound on exact versus encrypted
    residual, not inferred from this certificate or any selected rows.
    """
    profile = GENERATED_POST_RMS
    head_width = WIDTH // 2
    arrays = tuple(np.array(array, dtype="<f8", order="C", copy=True) for array in (
        embeddings, gamma, value_weight, value_bias, output_weight,
    ))
    shapes = ((source.vocabulary_size, HIDDEN), (HIDDEN,), (head_width, HIDDEN),
              (head_width,), (WIDTH, WIDTH))
    if source.vocabulary_size < 1 or any(a.shape != s or not np.isfinite(a).all()
                                         for a, s in zip(arrays, shapes, strict=True)):
        raise ValueError("missing or nonfinite public source facts")
    if source_digest(*arrays) != source.sha256:
        raise ValueError("public source digest mismatch")
    if upstream_error is None or not math.isfinite(upstream_error) or upstream_error < 0:
        raise ValueError("missing or invalid uniform upstream error")
    error = Fraction(upstream_error)
    epsilon = Fraction(profile.epsilon)
    embeddings, gamma, weights, bias, output = arrays

    # Fold gamma into V and apply the two O blocks independently. Entries
    # are the exact binary64 source numbers, rather than rounded dot products.
    gamma = tuple(map(Fraction, gamma))
    v_rows = [
        [(j, Fraction(w) * gamma[j]) for j, w in enumerate(row) if w]
        for row in weights
    ]
    bias = tuple(map(Fraction, bias))
    projections = [
        [[(j, Fraction(w)) for j, w in enumerate(row) if w] for row in block]
        for block in (output[:, :head_width], output[:, head_width:])
    ]
    lows = highs = None
    for embedding in embeddings:
        row = tuple(map(Fraction, embedding))
        root_low, root_high = _sqrt_bounds(sum(x*x for x in row) / HIDDEN + epsilon)
        value_numerator = [sum((row[j] * w for j, w in weights), Fraction()) for weights in v_rows]
        bounds = []
        for block in projections:
            row_bounds = []
            for linear in block:
                numerator = sum((value_numerator[j] * w for j, w in linear), Fraction())
                offset = sum((bias[j] * w for j, w in linear), Fraction())
                ends = (offset + numerator / root_low, offset + numerator / root_high)
                row_bounds.append((min(ends), max(ends)))
            bounds.append(row_bounds)
        token_lows = [[low for low, _ in head] for head in bounds]
        token_highs = [[high for _, high in head] for head in bounds]
        if lows is None:
            lows, highs = token_lows, token_highs
        else:
            lows = [[min(a, b) for a, b in zip(old, new, strict=True)]
                    for old, new in zip(lows, token_lows, strict=True)]
            highs = [[max(a, b) for a, b in zip(old, new, strict=True)]
                     for old, new in zip(highs, token_highs, strict=True)]

    lower_sq = None
    upper_sq = Fraction()
    for embedding in embeddings:
        low_sq = high_sq = Fraction()
        for i, skip in enumerate(embedding[:WIDTH]):
            low = Fraction(skip) + lows[0][i] + lows[1][i]
            high = Fraction(skip) + highs[0][i] + highs[1][i]
            low_sq += max(low, -high, Fraction()) ** 2
            high_sq += max(abs(low), abs(high)) ** 2
        lower_sq = low_sq if lower_sq is None else min(lower_sq, low_sq)
        upper_sq = max(upper_sq, high_sq)
    lower_norm, _ = _sqrt_bounds(lower_sq)
    _, upper_norm = _sqrt_bounds(upper_sq)
    scaled_lower = (max(Fraction(), lower_norm - error)**2 / WIDTH + epsilon) * profile.gain**2
    scaled_upper = ((upper_norm + error)**2 / WIDTH + epsilon) * profile.gain**2
    binding = profile.binding()
    low, high = binding["scaled_energy"]
    return {
        "source": {"sha256": source.sha256, "vocabulary_size": source.vocabulary_size},
        "geometry": {"hidden": HIDDEN, "query_heads": 2, "kv_heads": 1, "head_width": head_width},
        "profile": binding,
        "uniform_upstream_error_l2": _outward_float(error, 1),
        "scaled_energy_bounds": [_outward_float(scaled_lower, -1), _outward_float(scaled_upper, 1)],
        "status": "fits" if low <= scaled_lower <= scaled_upper <= high else "not-certified",
    }
