"""Checkpoint-free integer certificate for a generated SIGMA gate/up pair.

The interval proof uses the admitted inverse table formula and positive energy
guard. It never evaluates a model input or samples an activation. The two
rows here are separate from the retained terminal fixture.
"""

import hashlib
import json
from math import isqrt
import struct


WIDTH = 896
Q12 = 1 << 12
GUARD = 15_032
GAMMA = (13312, -32768, 4095, -2047, 0, 1, -1, 4096) * (WIDTH // 8)
LIMITS = (48 << 24, 128 << 24)


def normalized_interval() -> tuple[int, int]:
    """Bound the first signed floor before applying gamma.

    For E = sum(x_i**2) + GUARD, D = floor(128 E / 2**e) * 2**e,
    T = floor(sqrt(WIDTH * 2**55 / D)). Since x_i**2 < E and
    128 E < (129/128) D, (x_i*T/Q12)**2 < WIDTH * Q12**2 * 129/128.
    """
    numerator, denominator = WIDTH * Q12**2 * 129, 128
    positive = isqrt((numerator - 1) // denominator)
    return -positive - 1, positive


def gamma_interval(code: int) -> tuple[int, int]:
    lo, hi = normalized_interval()
    a, b = lo * code // Q12, hi * code // Q12
    return min(a, b), max(a, b)


def coefficient_row(tiles: tuple[int, ...], lane_one: int) -> tuple[int, ...]:
    row = [code for code, width in zip(tiles, (256, 256, 256, 128), strict=True)
           for _ in range(width)]
    row[1] = lane_one
    return tuple(row)


def dot_interval(
    intervals: tuple[tuple[int, int], ...], row: tuple[int, ...],
) -> tuple[int, int]:
    lower = upper = 0
    for (lo, hi), code in zip(intervals, row, strict=True):
        a, b = lo * code, hi * code
        lower += min(a, b)
        upper += max(a, b)
    return lower, upper


def fits(interval: tuple[int, int], limit: int) -> bool:
    lo, hi = interval
    return -limit <= lo <= hi <= limit


def certificate() -> dict:
    intervals = tuple(map(gamma_interval, GAMMA))
    rows = (coefficient_row((2, -3, 4, -6), 159),
            coefficient_row((-8, 10, -11, 13), -236))
    refusals = (coefficient_row((2, -3, 4, -6), 160),
                coefficient_row((-8, 10, -11, 13), -237))
    bounds = tuple(dot_interval(intervals, row) for row in rows)
    refused = tuple(dot_interval(intervals, row) for row in refusals)
    assert bounds == ((-804479904, 804481160), (-2147087600, 2147085856))
    assert refused == ((-805464576, 805465840), (-2148072280, 2148070528))
    for row, bound, rejected, limit in zip(rows, bounds, refused, LIMITS, strict=True):
        assert fits(bound, limit) and not fits(rejected, limit)
        assert fits((-limit, limit), limit)
        assert not fits((-limit - 1, limit), limit)
        assert not fits((-limit, limit + 1), limit)
        # These corners attain the signed extrema of the enclosing box;
        # they need not be jointly reachable RMSNorm rows.
        for end in (0, 1):
            witness = sum(code * interval[end if code >= 0 else 1 - end]
                          for code, interval in zip(row, intervals, strict=True))
            assert witness == bound[end]

    gamma_digest = hashlib.sha256(struct.pack("<896h", *GAMMA)).digest()
    row_digests = tuple(hashlib.sha256(struct.pack("<896h", *row)).digest() for row in rows)
    statement = hashlib.sha256(b"pllm.sigma.generated.gate-up-envelope.v1\0"
                               b"recsqrt-floor-floor|q12*q12->q24|gate,up\0")
    statement.update(struct.pack("<IQ", WIDTH, GUARD))
    statement.update(gamma_digest)
    for interval in intervals:
        statement.update(struct.pack("<qq", *interval))
    for digest, bound, limit in zip(row_digests, bounds, LIMITS, strict=True):
        statement.update(digest)
        statement.update(struct.pack("<qqQ", *bound, limit))
    numeric_binding = statement.hexdigest()
    assert numeric_binding == "3d2ca6bf2183a71e7e0ed93da576824153d2453dc0fbd11150722a5a6266186d"
    return {
        "normalized_q12": normalized_interval(),
        "gamma_q12_sha256": gamma_digest.hex(),
        "coefficient_q12_sha256": [digest.hex() for digest in row_digests],
        "accepted_q24": bounds,
        "refused_q24": refused,
        "limits_q24": LIMITS,
        "numeric_binding_sha256": numeric_binding,
    }


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2))
