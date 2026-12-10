"""Generated PUMA scanner control; run with `python examples/benchmarks/puma_scanner_geometry.py`.

Counts describe operations reached in this control, not Rust throughput or
source-work units. No native imports, checkpoint data, or file-backed writes.
"""

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass

FRAME_WORDS = 4096
Q18_SHIFT = 18
MAX_WORD = 1 << 40


@dataclass
class Counts:
    geometry_proofs: int = 0
    accumulator_checks: int = 0
    q18_checks: int = 0
    sha_updates: int = 0


def oracle_q18(bits):
    """Compute truncation and the pre-truncation range test from F32 bits."""
    exponent = (bits >> 23) & 255
    if exponent == 255:
        raise ValueError("nonfinite F32")
    mantissa = bits & 0x7F_FFFF
    if exponent:
        mantissa |= 1 << 23
    shift = max(exponent, 1) - 127 - 23 + Q18_SHIFT
    if shift >= 0:
        magnitude = mantissa << shift
        if magnitude > MAX_WORD:
            raise ValueError("Q18 range")
    else:
        if mantissa > MAX_WORD << -shift:
            raise ValueError("Q18 range")
        magnitude = mantissa >> -shift
    return -magnitude if bits >> 31 else magnitude


def framed_q18(raw):
    # Power-of-two scaling is exact for in-range F32 values. Any F32
    # multiplication overflow would already exceed MAX_WORD in this control.
    scaled = struct.unpack("<f", raw)[0] * (1 << Q18_SHIFT)
    if not math.isfinite(scaled) or abs(scaled) > MAX_WORD:
        raise ValueError("Q18 range")
    return int(scaled)


def prove_geometry(rows, columns, counts):
    counts.geometry_proofs += 1
    row_l1 = columns * MAX_WORD
    return (
        rows > 0 and columns > 0
        and row_l1 < 1 << 64
        and columns * MAX_WORD**2 < 1 << 128
        and rows * row_l1**2 < 1 << 128
    )


def checked(value, bits, counts):
    counts.accumulator_checks += 1
    if not 0 <= value < 1 << bits:
        raise OverflowError("accumulator")
    return value


def hash_update(sha, payload, counts):
    counts.sha_updates += 1
    sha.update(payload)


def scalar(raw_words, columns):
    counts = Counts()
    accepted = []
    sha = hashlib.sha256()
    row_l1 = row_l2 = max_l1 = max_l2 = energy = 0
    invalid = None
    for index, raw in enumerate(raw_words):
        counts.q18_checks += 1
        try:
            word = oracle_q18(int.from_bytes(raw, "little"))
        except ValueError:
            invalid = index
            break
        accepted.append(word)
        hash_update(sha, struct.pack("<q", word), counts)
        row_l1 = checked(row_l1 + abs(word), 64, counts)
        row_l2 = checked(row_l2 + word**2, 128, counts)
        if (index + 1) % columns == 0:
            max_l1, max_l2 = max(max_l1, row_l1), max(max_l2, row_l2)
            energy = checked(energy + row_l1**2, 128, counts)
            row_l1 = row_l2 = 0
    committed = len(accepted) if invalid is None else invalid // FRAME_WORDS * FRAME_WORDS
    return (
        b"".join(struct.pack("<q", word) for word in accepted),
        (min(accepted), max(accepted), max_l1, max_l2, energy, row_l1, row_l2),
        sha.digest(), invalid, committed, counts,
    )


def framed(raw_words, rows, columns):
    counts = Counts()
    if rows * columns != len(raw_words) or not prove_geometry(rows, columns, counts):
        raise ValueError("geometry")
    sha = hashlib.sha256()
    accepted = bytearray()
    row_l1 = row_l2 = max_l1 = max_l2 = energy = 0
    lower, upper = MAX_WORD, -MAX_WORD
    invalid = None
    committed = 0
    for offset in range(0, len(raw_words), FRAME_WORDS):
        frame = bytearray()
        for index, raw in enumerate(raw_words[offset:offset + FRAME_WORDS], offset):
            counts.q18_checks += 1
            try:
                word = framed_q18(raw)
            except ValueError:
                invalid = index
                break
            frame.extend(struct.pack("<q", word))
            lower, upper = min(lower, word), max(upper, word)
            row_l1 += abs(word)
            row_l2 += word * word
            if (index + 1) % columns == 0:
                max_l1, max_l2 = max(max_l1, row_l1), max(max_l2, row_l2)
                energy += row_l1 * row_l1
                row_l1 = row_l2 = 0
        if frame:
            hash_update(sha, frame, counts)
            accepted.extend(frame)
        if invalid is not None:
            break
        committed += len(frame) // 8
    return (
        accepted, (lower, upper, max_l1, max_l2, energy, row_l1, row_l2),
        sha.digest(), invalid, committed, counts,
    )


def main():
    # At one column, the last admissible row count has energy below 2^128;
    # the next lands exactly on overflow. Check without allocating a tensor.
    energy_limit = 1 << (128 - 80)
    assert prove_geometry(energy_limit - 1, 1, Counts())
    assert not prove_geometry(energy_limit, 1, Counts())
    assert not prove_geometry(1, 1 << (64 - 40), Counts())

    rows, columns = 4097, 3
    # Signed zeros, smallest subnormal, nonintegral Q18, and exact endpoints.
    pattern = (0, 0x80000000, 1, 0x3EAAAAAB, 0xBEAAAAAB, 0x4A800000, 0xCA800000)
    source = [struct.pack("<I", pattern[i % len(pattern)]) for i in range(rows * columns)]
    assert FRAME_WORDS % columns != 0 and len(source) % FRAME_WORDS != 0
    for case, invalid, bad_bits in (
        ("complete", None, None),
        ("late_nonfinite", 2 * FRAME_WORDS - 1, 0x7FC00000),
        ("late_out_of_range", 2 * FRAME_WORDS - 1, 0x4A800001),
    ):
        words = source.copy()
        if invalid is not None:
            words[invalid] = struct.pack("<I", bad_bits)
        reference = scalar(words, columns)
        candidate = framed(words, rows, columns)
        assert reference[:-1] == candidate[:-1], case
        q18, _, digest, rejected, committed, counts = candidate
        accepted = len(q18) // 8
        assert rejected == invalid
        assert committed == (len(words) if invalid is None else FRAME_WORDS)
        assert hashlib.sha256(q18).digest() == digest
        assert counts.q18_checks == reference[-1].q18_checks == accepted + (invalid is not None)
        assert reference[-1].accumulator_checks == 2 * accepted + accepted // columns
        assert reference[-1].sha_updates == accepted
        assert counts.geometry_proofs == 1 and counts.accumulator_checks == 0
        assert counts.sha_updates == (accepted + FRAME_WORDS - 1) // FRAME_WORDS
        print(json.dumps({
            "case": case, "rows": rows, "columns": columns, "frame_words": FRAME_WORDS,
            "rejected_word": rejected, "committed_words": committed, "sha256": digest.hex(),
            "scalar": asdict(reference[-1]), "framed": asdict(counts),
        }))

    # Later Rust taps: count reached proof/dispatch and range checks in Scan;
    # count checked_add at its call sites, and scanner SHA updates at both the
    # successful-frame and valid-prefix sites. Count writer commits separately
    # from SHA updates; check importer EOF and retirement with the receipt test.


if __name__ == "__main__":
    main()
