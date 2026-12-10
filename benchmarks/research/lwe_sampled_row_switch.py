"""Toy coefficient-domain RLWE extraction and sampled-row switch."""

import argparse
import struct
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from random import Random, SystemRandom
from tempfile import TemporaryDirectory

from benchmarks.research import prime_ring_rotation as ring
from benchmarks.research.coefficient_extraction import extract_constant
from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_extracted
from benchmarks.research.lwe_packed_rows import Binding, Layout, Limits, Manifest, PackedRows, write_rows


GEOMETRY = Geometry(ring.DEGREE, 2, 2**35, 32)
SOURCE_MODULUS = ring.MODULUS
TARGET_MODULUS = 4096
MESSAGE_MODULUS = 16
LIMITS = Limits(file_bytes=16 * 1024, row_bytes=32, tag_bytes=32 * 1024)
# Private inherited descriptor + one request on the subprocess pipe.
ROUNDING_MODES = (Rounding.PINNED_BINARY64, Rounding.EXACT_HALF_UP)
REQUEST = struct.Struct(f"<Q32s32sB{2 * GEOMETRY.input_dimension}Q")
ROTATION = struct.Struct(f"<{ring.SELECTORS + 1}B{ring.SELECTORS * ring.KEY_WORDS}Q")
OFF_GRID_ROTATION = struct.Struct(f"<{ring.SELECTORS + 1 + ring.SELECTORS * ring.KEY_WORDS}Q")
RESPONSE = struct.Struct("<3Q")
LUT = (1, 3, 5, 7)


def dot(mask: tuple[int, ...], secret: tuple[int, ...]) -> int:
    return sum(a * s for a, s in zip(mask, secret, strict=True))


def encrypt_polynomial(
    mask: tuple[int, ...], key: tuple[int, ...], plaintext: tuple[int, ...],
) -> tuple[int, ...]:
    return ring.encrypt(mask, key, plaintext)[1]


def sampled_rows(
    source_key: tuple[int, ...], target_key: tuple[int, ...], random: Random,
) -> Iterator[tuple[int, ...]]:
    modulus = GEOMETRY.modulus
    extents = GEOMETRY.digit_extents()
    for source_coefficient in source_key:
        for digit in range(1, GEOMETRY.base):
            for position, extent in enumerate(extents):
                if digit >= extent:
                    continue
                mask = tuple(random.randrange(modulus) for _ in target_key)
                phase = source_coefficient * digit * GEOMETRY.base**position + random.randrange(-1, 2)
                yield (*mask, (dot(mask, target_key) + phase) % modulus)


def decode_rotation(
    data: bytes, accumulator: ring.Ciphertext, rounding: Rounding, off_grid: bool,
) -> ring.Ciphertext:
    frame = OFF_GRID_ROTATION if off_grid else ROTATION
    a0, a1, body, *key_words = frame.unpack(data)
    if off_grid:
        a0, a1, body = ring.round_rotation((a0, a1, body), rounding)
    if any(word >= SOURCE_MODULUS for word in key_words):
        raise ValueError("noncanonical rotation key")
    selectors = []
    for start in range(0, len(key_words), ring.KEY_WORDS):
        end = start + ring.KEY_WORDS
        selectors.append(tuple(
            (tuple(key_words[i : i + ring.DEGREE]), tuple(key_words[i + ring.DEGREE : i + 2 * ring.DEGREE]))
            for i in range(start, end, 2 * ring.DEGREE)
        ))
    return ring.blind_rotate(accumulator, (a0, a1), body, tuple(selectors))


def evaluate(fd: int, rotate_lut: bool = False, off_grid: bool = False) -> None:
    header = sys.stdin.buffer.read(REQUEST.size)
    if len(header) != REQUEST.size:
        raise ValueError("short switch request")
    epoch, source_id, target_id, mode, *polynomials = REQUEST.unpack(header)
    if mode >= len(ROUNDING_MODES):
        raise ValueError("unknown switch rounding")
    binding = Binding(epoch, source_id, target_id, GEOMETRY)
    tag_bytes = Layout.checked(binding, LIMITS).row_count * 32
    rounding = ROUNDING_MODES[mode]
    rotation_bytes = OFF_GRID_ROTATION.size if off_grid else (ROTATION.size if rotate_lut else 0)
    material = sys.stdin.buffer.read(rotation_bytes + tag_bytes + 1)
    if len(material) != rotation_bytes + tag_bytes:
        raise ValueError("wrong switch manifest length")
    rows = PackedRows(fd, Manifest(binding, material[rotation_bytes:]), binding, LIMITS)
    try:
        degree = GEOMETRY.input_dimension
        accumulator = (tuple(polynomials[:degree]), tuple(polynomials[degree:]))
        if rotation_bytes:
            if any(word >= SOURCE_MODULUS for word in polynomials):
                raise ValueError("noncanonical RLWE coefficient")
            accumulator = decode_rotation(material[:rotation_bytes], accumulator, rounding, off_grid)
        words = extract_constant(*accumulator, SOURCE_MODULUS)
        terminal = switch_extracted(
            rows, words, SOURCE_MODULUS, TARGET_MODULUS, rounding,
        )
    finally:
        rows.retire()
    sys.stdout.buffer.write(RESPONSE.pack(*terminal))


def invoke_evaluator(
    fd: int, payload: bytes, rotate_lut: bool = False, off_grid: bool = False,
) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "benchmarks.research.lwe_sampled_row_switch", "--evaluator-fd", str(fd)]
    if off_grid:
        command.append("--off-grid")
    elif rotate_lut:
        command.append("--blind-rotation")
    return subprocess.run(
        command, pass_fds=(fd,), input=payload, capture_output=True, timeout=10,
    )


def generate_rotation(source_key: ring.Polynomial, random: Random, off_grid: bool) -> tuple[bytes, int]:
    bits = tuple(random.randrange(2) for _ in range(ring.SELECTORS))
    mask = tuple(random.randrange(ring.GRID) for _ in bits)
    phase = random.randrange(ring.GRID)
    if off_grid:
        jitter = SOURCE_MODULUS // (32 * ring.GRID)
        mask = tuple(
            (index * SOURCE_MODULUS // ring.GRID + random.randint(-jitter, jitter)) % SOURCE_MODULUS
            for index in mask
        )
        center = (phase * SOURCE_MODULUS + ring.GRID // 2) // ring.GRID
        body = (center + random.randint(-ring.NOISE_BOUND, ring.NOISE_BOUND) + dot(mask, bits)) % SOURCE_MODULUS
    else:
        body = (phase + dot(mask, bits)) % ring.GRID
    words = (word for bit in bits for row in ring.sample_selector(bit, source_key, random, noisy=off_grid)
             for poly in row for word in poly)
    expected = (LUT + tuple(-value % MESSAGE_MODULUS for value in LUT))[phase]
    frame = OFF_GRID_ROTATION if off_grid else ROTATION
    return frame.pack(*mask, body, *words), expected


def run(
    directory: Path, rounding: Rounding = Rounding.PINNED_BINARY64, rotate_lut: bool = False, off_grid: bool = False,
) -> tuple[int, int]:
    mode = ROUNDING_MODES.index(rounding)
    random = SystemRandom()
    source_key = tuple(random.choice((-1, 1)) for _ in range(GEOMETRY.input_dimension))
    target_key = tuple(random.choice((-1, 1)) for _ in range(GEOMETRY.output_dimension))
    binding = Binding(1, random.randbytes(32), random.randbytes(32), GEOMETRY)
    source_mask = tuple(random.randrange(SOURCE_MODULUS) for _ in source_key)
    rotate_lut = rotate_lut or off_grid
    messages = LUT if rotate_lut else tuple(random.randrange(MESSAGE_MODULUS) for _ in source_key)
    plaintext = tuple(SOURCE_MODULUS * message // MESSAGE_MODULUS for message in messages)
    if off_grid:
        plaintext = ring.add_noise(plaintext, random)
    body = encrypt_polynomial(source_mask, source_key, plaintext)
    rotation, expected = generate_rotation(source_key, random, off_grid) if rotate_lut else (b"", messages[0])
    with TemporaryDirectory(dir=directory) as stage:
        path = Path(stage) / "rows"
        with path.open("xb", buffering=0) as writer:
            manifest = write_rows(writer, binding, LIMITS, sampled_rows(source_key, target_key, random))
        with path.open("rb", buffering=0) as reader:
            path.unlink()
            fd = reader.fileno()
            payload = REQUEST.pack(binding.epoch, binding.source_id, binding.target_id, mode, *source_mask, *body)
            process = invoke_evaluator(fd, payload + rotation + manifest.tags, rotate_lut, off_grid)
            process.check_returncode()
    mask_a, mask_b, terminal_body = RESPONSE.unpack(process.stdout)
    # The sole decryption is here, in the client, after receiving terminal words.
    phase = (terminal_body - dot((mask_a, mask_b), target_key)) % TARGET_MODULUS
    decoded = ((2 * phase * MESSAGE_MODULUS + TARGET_MODULUS) // (2 * TARGET_MODULUS)) % MESSAGE_MODULUS
    if decoded != expected:
        raise AssertionError("terminal plaintext mismatch")
    if off_grid:
        center = expected * TARGET_MODULUS // MESSAGE_MODULUS
        signed_error = (phase - center + TARGET_MODULUS // 2) % TARGET_MODULUS - TARGET_MODULUS // 2
        if abs(signed_error) >= 4:
            raise AssertionError("terminal switch error outside fixture bound")
    return Layout.checked(binding, LIMITS).row_count, 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("target"))
    parser.add_argument("--rounding", choices=[mode.value for mode in ROUNDING_MODES], default=ROUNDING_MODES[0].value)
    parser.add_argument("--blind-rotation", action="store_true")
    parser.add_argument("--off-grid", action="store_true", help="use off-grid LWE and bounded noisy ring rows")
    parser.add_argument("--evaluator-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.evaluator_fd is not None:
        evaluate(args.evaluator_fd, args.blind_rotation, args.off_grid)
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    rows, opens = run(args.directory, Rounding(args.rounding), args.blind_rotation, args.off_grid)
    stage = "off-grid/noisy rotation and extraction" if args.off_grid else (
        "rotated and extracted" if args.blind_rotation else "extracted"
    )
    print(f"degree-{GEOMETRY.input_dimension} RLWE {stage}; {rows} sampled rows; "
          f"{opens} terminal client open matched; {args.rounding}")


if __name__ == "__main__":
    main()
