"""Checkpoint-free integer certificate for a generated SIGMA gate/up pair.

The interval proof uses the admitted inverse table formula and positive energy
guard. It never evaluates a model input or samples an activation. The two
rows here are separate from the retained terminal fixture.
"""

import hashlib
import json
from math import isqrt
from pathlib import Path
import re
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


def certificate(*, bf16_source: bool = False) -> dict:
    gamma = GAMMA
    if bf16_source:
        # Read the BF16 encodings back before deriving Q12 bounds.
        raw_gamma = _bf16_bytes(gamma)
        gamma = tuple(_bf16_codes(raw_gamma))
        assert hashlib.sha256(raw_gamma).hexdigest() == (
            "f384c141d9fe9c470378459ba1a021c85bf5713e385cab23e9317216f9c0532b"
        )
    intervals = tuple(map(gamma_interval, gamma))
    rows = (coefficient_row((2, -3, 4, -6), 159),
            coefficient_row((-8, 10, -11, 13), -236))
    refusals = (coefficient_row((2, -3, 4, -6), 160),
                coefficient_row((-8, 10, -11, 13), -237))
    bounds = tuple(dot_interval(intervals, row) for row in rows)
    refused = tuple(dot_interval(intervals, row) for row in refusals)
    if bf16_source:
        assert bounds == ((-804503136, 804504392), (-2147156368, 2147154544))
        assert refused == ((-805487808, 805489072), (-2148141048, 2148139216))
    else:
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

    gamma_digest = hashlib.sha256(struct.pack("<896h", *gamma)).digest()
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
    assert numeric_binding == (
        "e306bf097fb86013fbc26077e3610e36776e344a253f98743b8eb36a6ab45c39" if bf16_source
        else "3d2ca6bf2183a71e7e0ed93da576824153d2453dc0fbd11150722a5a6266186d"
    )
    return {
        "normalized_q12": normalized_interval(),
        "gamma_q12_sha256": gamma_digest.hex(),
        "coefficient_q12_sha256": [digest.hex() for digest in row_digests],
        "accepted_q24": bounds,
        "refused_q24": refused,
        "limits_q24": LIMITS,
        "numeric_binding_sha256": numeric_binding,
    }


def _bf16_bytes(codes: tuple[int, ...]) -> bytes:
    words = []
    for code in codes:
        word, = struct.unpack("<I", struct.pack("<f", code / Q12))
        words.append((word + 0x7FFF + ((word >> 16) & 1)) >> 16)
    return struct.pack(f"<{len(words)}H", *words)


def _bf16_codes(raw: bytes):
    for (word,) in struct.iter_unpack("<H", raw):
        value, = struct.unpack("<f", struct.pack("<I", word << 16))
        yield int(value // (1 / Q12))


def _check_rust_gamma_fixture(raw: bytes) -> None:
    fixture = Path(__file__).resolve().parents[2] / (
        "crates/pllm-garble/src/masked_wire_reference/public_projection/residual_floor/"
        "row_energy/retained/control/coordinate/truncation/index/inverse/normalization/"
        "gamma/gate_up.rs"
    )
    source = fixture.read_text()
    pattern = re.search(r"const BF16_GAMMA_PATTERN: \[u16; 8\] = \[([^]]+)\];", source)
    pin = re.search(
        r'const BF16_GAMMA_SHA256: \[u8; 32\] =\s*\*b"((?:\\x[0-9a-f]{2}){32})";',
        source,
    )
    assert pattern and pin, "Rust BF16 gamma fixture must have eight words and a 32-byte digest"
    words = [int(word.strip(), 16) for word in pattern[1].strip().rstrip(",").split(",")]
    assert struct.pack("<8H", *words) * (WIDTH // 8) == raw, "Rust BF16 gamma words drifted"
    assert bytes.fromhex(pin[1].replace(r"\x", "")) == hashlib.sha256(raw).digest(), (
        "Rust BF16 gamma digest drifted"
    )


def generated_source_profile() -> dict:
    """Independent oracle for the Rust range and PairPermit source tests."""
    report = certificate(bf16_source=True)
    _check_rust_gamma_fixture(_bf16_bytes(GAMMA))
    o = (3, -17) + (0,) * (WIDTH - 3) + (5,)
    down = (31, -2) + (0,) * (WIDTH - 3) + (-7,)
    for name, codes, raw_hash, q12_hash in (
        ("o", o, "f88897ecd14198162bfbed7e607be1ff7d4ae3ff3010e3d4e219bafc7cc6175b",
         "089d0bce4664460a6d0e10027d16a7f4d50966c03fe83993d2775cad61a43824"),
        ("down", down, "793897c72f82959b69699a58e5ed019c31c1115c42b8532e546243af14fbe513",
         "218f45c4beb5c768b926f36ace90a35146461af1f406223dec74ddc103843454"),
    ):
        raw = _bf16_bytes(codes)
        assert hashlib.sha256(raw).hexdigest() == raw_hash
        ordered = struct.pack("<896h", *_bf16_codes(raw))
        assert hashlib.sha256(ordered).hexdigest() == q12_hash
        report[f"{name}_q12_sha256"] = q12_hash
    residual = (-7 * o[0] + 3 * Q12, -7 * o[1] - 2 * Q12, -7 * o[-1])
    down_bound = max(map(abs, down)) * 48 * 128 * Q12
    assert residual == (12_267, -8_073, -35)
    assert down_bound == 780_140_544
    assert max(map(abs, residual)) + down_bound < 1 << 31
    return {**report, "original_q24": residual, "down_q24_bound": down_bound}


if __name__ == "__main__":
    print(json.dumps(certificate(), indent=2))
