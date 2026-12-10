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
FULL_COORDINATES = 1305
PRIMES = (998244353, 1004535809, 469762049)
ROOTS = (63912897, 295244910, 244412522)
WORDS = struct.Struct(f"<{N}Q")
HEADER = struct.Struct("<8sQQQ")
TAG = struct.Struct("<I")
RECORD_BYTES = 8 + 2 * WORDS.size + TAG.size
STATE_BYTES = 2 * WORDS.size


def request_bytes(coordinates):
    return HEADER.size + 8 * coordinates + STATE_BYTES + 8 * coordinates * RECORD_BYTES


def write_case(path, coordinates, deadline):
    rng = Random(0x5253)
    shifts = (N + 3, 2 * N - 1, *(rng.randrange(1, 2 * N) for _ in range(coordinates - 2)))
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
    stage_time = 0.0
    with path.open("xb") as stream:
        magic = b"RCRTFW\x01\0" if coordinates == FULL_COORDINATES else b"RCRT32\x01\0"
        stream.write(HEADER.pack(magic, N, Q, coordinates))
        stream.write(struct.pack(f"<{coordinates}Q", *shifts))
        for poly in acc:
            stream.write(WORDS.pack(*poly))
        for ordinal in range(8 * coordinates):
            if monotonic() >= deadline:
                raise TimeoutError("fixture generation timed out")
            pair = ((Q - 1,) * N,) * 2 if ordinal < 8 else tuple(
                tuple(rng.randrange(Q) for _ in range(N)) for _ in range(2)
            )
            start = monotonic()
            encoded = bytearray(struct.pack("<Q", ordinal))
            for poly in pair:
                encoded.extend(WORDS.pack(*poly))
            stream.write(encoded + TAG.pack(zlib.crc32(encoded)))
            stage_time += monotonic() - start
        start = monotonic()
        stream.flush()
        stage_time += monotonic() - start
    assert path.stat().st_size == request_bytes(coordinates)
    return acc, shifts, stage_time


def dense_case(path):
    acc, shifts, _ = write_case(path, COORDINATES, float("inf"))
    return acc, shifts


def read_matrices(stream, coordinate):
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
    return matrices


def python_transcript(path, acc, shifts, deadline=float("inf"), full=False):
    assert len(shifts) == (FULL_COORDINATES if full else COORDINATES)
    states = []
    schoolbook = 0.0
    with path.open("rb") as stream:
        stream.seek(HEADER.size + len(shifts) * 8 + STATE_BYTES)
        for coordinate, shift in enumerate(shifts):
            if monotonic() >= deadline:
                raise TimeoutError("Python NTT calibration timed out")
            matrices = read_matrices(stream, coordinate)
            branches = (shift, -shift)
            if full and coordinate == len(shifts) - 1:
                states.append(opaque.encode_extraction(acc)[0])
            actual = opaque.transformed_step(acc, matrices, branches)
            if not full and coordinate in (0, COORDINATES - 1):
                start = monotonic()
                assert actual == opaque.reference_step(acc, matrices, branches, ring.schoolbook)
                schoolbook += monotonic() - start
            acc = actual
            if not full or coordinate in (0, len(shifts) - 1):
                state, extraction = opaque.encode_extraction(acc)
                states.append(state)
        assert not stream.read(1)
    return b"".join(states) + extraction, schoolbook


def check_full_checkpoints(path, initial, shifts, transcript, deadline):
    assert len(transcript) == 3 * STATE_BYTES + (N + 1) * 8
    last_input = tuple(opaque.polys(transcript[STATE_BYTES:2 * STATE_BYTES]))
    prefix = HEADER.size + len(shifts) * 8 + STATE_BYTES
    with path.open("rb") as stream:
        for coordinate, before, offset in ((0, initial, 0), (len(shifts) - 1, last_input, 2 * STATE_BYTES)):
            if monotonic() >= deadline:
                raise TimeoutError("schoolbook checkpoint timed out")
            stream.seek(prefix + coordinate * 8 * RECORD_BYTES)
            matrices = read_matrices(stream, coordinate)
            shift = shifts[coordinate]
            after = opaque.reference_step(before, matrices, (shift, -shift), ring.schoolbook)
            encoded, extraction = opaque.encode_extraction(after)
            assert encoded == transcript[offset:offset + STATE_BYTES], f"schoolbook state {coordinate} mismatch"
        assert extraction == transcript[3 * STATE_BYTES:]


def inject(path, fault, coordinates=COORDINATES):
    with path.open("r+b") as stream:
        if fault == "late-crc":
            stream.seek(-TAG.size - 1, 2)
            byte = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([byte[0] ^ 1]))
        elif fault == "short":
            stream.truncate(request_bytes(coordinates) - 1)
        elif fault == "trailing":
            stream.seek(0, 2)
            stream.write(b"\0")
        elif fault == "geometry":
            stream.seek(24)
            stream.write(struct.pack("<Q", coordinates + 1))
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


def full_control(oracle, fault):
    start = monotonic()
    deadline = start + 180
    coordinates = FULL_COORDINATES
    with tempfile.TemporaryDirectory(prefix="rosetta-crt.", dir="target") as directory:
        request = Path(directory) / "request.bin"
        initial, shifts, staging = write_case(request, coordinates, deadline)
        generation = monotonic() - start
        if fault:
            inject(request, fault, coordinates)
        size = request.stat()
        before_comparator = monotonic()
        with request.open("rb") as stream:
            result = subprocess.run([oracle.resolve()], stdin=stream, capture_output=True,
                                    timeout=max(0, deadline - monotonic()))
        comparator = monotonic() - before_comparator
        print(f"full request {size.st_size} B logical / {size.st_blocks * 512} B allocated; "
              f"fixture generation {generation:.3f}s including {staging:.3f}s handoff encode/CRC/write; "
              f"comparator incl I/O {comparator:.3f}s; comparator stdout {len(result.stdout)} B")
        if fault:
            expected = b"CRC mismatch at row 10439\n" if fault == "late-crc" else DIAGNOSTICS[fault]
            assert (result.returncode, result.stdout, result.stderr) == (1, b"", expected)
            print(f"{fault}: exit 1, zero comparator stdout")
        else:
            assert (result.returncode, result.stderr) == (0, b""), result.stderr
            before_checks = monotonic()
            check_full_checkpoints(request, initial, shifts, result.stdout, deadline)
            checkpoints = monotonic() - before_checks
            before_ntt = monotonic()
            reference, _ = python_transcript(request, initial, shifts, deadline, full=True)
            assert reference == result.stdout, "CRT checkpoint/accumulator/extraction transcript mismatch"
            validation = monotonic() - before_ntt
            print(f"10440 rows; first/last checkpoint states, final 4096 accumulator and 2049 extraction words exact; "
                  f"SHA256 {hashlib.sha256(reference).hexdigest()}")
            print(f"schoolbook incl endpoint reads {checkpoints:.3f}s; validation-only full Python NTT {validation:.3f}s; "
                  f"standalone oracle incl priced handoff {staging + comparator + checkpoints:.3f}s vs 39.165s")
        before_cleanup = monotonic()
    end = monotonic()
    print(f"fixture cleanup {end - before_cleanup:.3f}s; whole arm {end - start:.3f}s")
    if end >= deadline:
        raise TimeoutError("full calibration exceeded 180 seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--full", action="store_true", help="opt in to generated 1305-coordinate calibration")
    parser.add_argument("--fault", choices=DIAGNOSTICS)
    args = parser.parse_args()
    if args.fault and not args.oracle:
        parser.error("--fault requires --oracle")
    if args.full and (not args.oracle or args.fault not in (None, "late-crc", "trailing")):
        parser.error("--full requires --oracle and supports only late-crc or trailing faults")
    check_arithmetic()
    if args.full:
        full_control(args.oracle, args.fault)
        return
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
