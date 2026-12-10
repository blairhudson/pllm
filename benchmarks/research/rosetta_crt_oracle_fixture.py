"""Generated CRT oracle controls. Import no native module."""

import argparse
import hashlib
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from random import Random
from time import monotonic

from benchmarks.research import cggi_external_product_fixture as ring
from benchmarks.research import rosetta_opaque_branch as opaque

N, Q, H, G = ring.N, ring.Q, ring.HALF, ring.G
COORDINATES = 32
PRIMES = (998244353, 1004535809, 469762049)
ROOTS = (63912897, 295244910, 244412522)
WORDS = struct.Struct(f"<{N}Q")
HEADER = struct.Struct("<8sQQQ")
TAG = struct.Struct("<I")
RECORD_BYTES = 8 + 2 * WORDS.size + TAG.size
PREFIX_BYTES = HEADER.size + COORDINATES * 8 + 2 * WORDS.size
ROW_COUNT = COORDINATES * 8
REQUEST_BYTES = PREFIX_BYTES + ROW_COUNT * RECORD_BYTES


def dense_case(path):
    rng = Random(0x5253)
    shifts = (N + 3, 2 * N - 1, *(rng.randrange(1, 2 * N) for _ in range(COORDINATES - 2)))
    # Mid-digit extremes in one lane; signed top-digit and midpoint carry
    # transitions in the other. Dense all-max rows stress the first product.
    edges = (
        (-H * G, (H - 1) * G, -H * G - H, (H - 1) * G + H),
        (Q // 2 - 1, Q // 2, Q // 2 + 1, Q - H, Q - H - 1, H),
    )
    acc = tuple(tuple(pattern[k % len(pattern)] % Q for k in range(N)) for pattern in edges)
    assert -H in ring.euclidean_digits(acc[0])[0]
    assert H - 1 in ring.euclidean_digits(acc[0])[0]
    assert max(map(abs, ring.euclidean_digits(acc[1])[1])) == H
    with path.open("xb") as stream:
        stream.write(HEADER.pack(b"RCRT32\x01\0", N, Q, COORDINATES))
        stream.write(struct.pack(f"<{COORDINATES}Q", *shifts))
        for poly in acc:
            stream.write(WORDS.pack(*poly))
        for ordinal in range(ROW_COUNT):
            encoded = bytearray(struct.pack("<Q", ordinal))
            for _ in range(2):
                poly = (Q - 1,) * N if ordinal < 8 else tuple(rng.randrange(Q) for _ in range(N))
                encoded.extend(WORDS.pack(*poly))
            stream.write(encoded + TAG.pack(zlib.crc32(encoded)))
    assert path.stat().st_size == REQUEST_BYTES
    return acc, shifts


def python_transcript(path, acc, shifts):
    states = []
    schoolbook = 0.0
    with path.open("rb") as stream:
        stream.seek(PREFIX_BYTES)
        for coordinate, shift in enumerate(shifts):
            matrices = []
            for branch in range(2):
                polynomials = []
                for row in range(4):
                    record = stream.read(RECORD_BYTES)
                    assert len(record) == RECORD_BYTES
                    assert struct.unpack_from("<Q", record)[0] == 8 * coordinate + 4 * branch + row
                    assert TAG.unpack_from(record, RECORD_BYTES - TAG.size)[0] == zlib.crc32(record[:-TAG.size])
                    polynomials.extend(opaque.polys(record[8:-TAG.size]))
                matrices.append(tuple(polynomials))
            branches = (shift, -shift)
            actual = opaque.transformed_step(acc, matrices, branches)
            if coordinate in (0, COORDINATES - 1):
                start = monotonic()
                assert actual == opaque.reference_step(acc, matrices, branches, ring.schoolbook)
                schoolbook += monotonic() - start
            acc = actual
            state, extraction = opaque.encode_extraction(acc)
            states.append(state)
        assert not stream.read(1)
    return b"".join(states) + extraction, schoolbook


def inject(path, fault):
    with path.open("r+b") as stream:
        if fault == "late-crc":
            stream.seek(-TAG.size - 1, 2)
            byte = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([byte[0] ^ 1]))
        elif fault == "short":
            stream.truncate(REQUEST_BYTES - 1)
        elif fault == "trailing":
            stream.seek(0, 2)
            stream.write(b"\0")
        elif fault == "geometry":
            stream.seek(24)
            stream.write(struct.pack("<Q", COORDINATES + 1))
        elif fault == "noncanonical":
            stream.seek(-RECORD_BYTES, 2)
            start = stream.tell()
            record = bytearray(stream.read(RECORD_BYTES - TAG.size))
            struct.pack_into("<Q", record, 8, Q)
            stream.seek(start)
            stream.write(record + TAG.pack(zlib.crc32(record)))


DIAGNOSTICS = {
    "late-crc": b"CRC mismatch at row 255\n",
    "short": b"short request\n",
    "trailing": b"expected exact request EOF\n",
    "geometry": b"wrong geometry\n",
    "noncanonical": b"noncanonical coefficient\n",
}


def check_arithmetic():
    modulus = 1
    for prime, root in zip(PRIMES, ROOTS, strict=True):
        assert pow(root, N, prime) == prime - 1
        assert pow(root, 2 * N, prime) == 1
        modulus *= prime
    bound = 4 * N * H * (Q - 1)
    assert 2 * bound < modulus
    for value in (-bound, -bound + 1, -Q, -1, 0, 1, Q, bound - 1, bound):
        r0, r1, r2 = (value % prime for prime in PRIMES)
        p0, p1, p2 = PRIMES
        low = r0 + p0 * ((r1 - r0) * pow(p0, -1, p1) % p1)
        rebuilt = low + p0 * p1 * ((r2 - low) * pow(p0 * p1, -1, p2) % p2)
        assert rebuilt - (modulus if rebuilt > modulus // 2 else 0) == value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--fault", choices=DIAGNOSTICS)
    args = parser.parse_args()
    if args.fault and not args.oracle:
        parser.error("--fault requires --oracle")
    check_arithmetic()
    with tempfile.TemporaryDirectory(prefix="rosetta-crt.", dir="target") as directory:
        request = Path(directory) / "request.bin"
        acc, shifts = dense_case(request)
        if args.fault:
            inject(request, args.fault)
            reference = None
        else:
            start = monotonic()
            reference, checkpoint_time = python_transcript(request, acc, shifts)
            print(f"Python oracle {monotonic() - start:.3f}s, schoolbook {checkpoint_time:.3f}s")
            assert len(reference) == (COORDINATES * 2 * N + N + 1) * 8
        if not args.oracle:
            print(f"Python control passed: {hashlib.sha256(reference).hexdigest()}")
            return
        with request.open("rb") as stream:
            start = monotonic()
            result = subprocess.run([args.oracle.resolve()], stdin=stream, capture_output=True, timeout=180)
            elapsed = monotonic() - start
        if args.fault:
            assert (result.returncode, result.stdout, result.stderr) == (1, b"", DIAGNOSTICS[args.fault])
            print(f"{args.fault}: exit 1, zero comparator stdout, {elapsed:.3f}s")
        else:
            assert (result.returncode, result.stderr) == (0, b""), result.stderr
            assert result.stdout == reference, "CRT accumulator/extraction transcript mismatch"
            print(f"CRT matched all {COORDINATES * 2 * N} state and {N + 1} extraction words, "
                  f"{elapsed:.3f}s native wall; SHA256 {hashlib.sha256(reference).hexdigest()}")


if __name__ == "__main__":
    main()
