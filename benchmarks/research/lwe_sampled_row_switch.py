"""Toy sampled LWE ingress/evaluation control. No native backend or model."""

import argparse
import struct
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from random import SystemRandom
from tempfile import TemporaryDirectory

from benchmarks.research.lwe_key_switch_rows import Geometry, Rounding, switch_extracted
from benchmarks.research.lwe_packed_rows import Binding, Layout, Limits, Manifest, PackedRows, write_rows


GEOMETRY = Geometry(3, 2, 2**35, 32)
SOURCE_MODULUS = 18014398509404161
TARGET_MODULUS = 4096
MESSAGE_MODULUS = 16
LIMITS = Limits(file_bytes=16 * 1024, row_bytes=32, tag_bytes=32 * 1024)
# Private inherited descriptor + one request on the subprocess pipe.
REQUEST = struct.Struct("<Q32s32s4Q")
RESPONSE = struct.Struct("<3Q")


def dot(mask: tuple[int, ...], secret: tuple[int, ...]) -> int:
    return sum(a * s for a, s in zip(mask, secret, strict=True))


def sampled_rows(
    source_key: tuple[int, ...], target_key: tuple[int, ...], random: SystemRandom,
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


def evaluate(fd: int) -> None:
    header = sys.stdin.buffer.read(REQUEST.size)
    if len(header) != REQUEST.size:
        raise ValueError("short switch request")
    epoch, source_id, target_id, *words = REQUEST.unpack(header)
    binding = Binding(epoch, source_id, target_id, GEOMETRY)
    tag_bytes = Layout.checked(binding, LIMITS).row_count * 32
    tags = sys.stdin.buffer.read(tag_bytes + 1)
    if len(tags) != tag_bytes:
        raise ValueError("wrong switch manifest length")
    rows = PackedRows(fd, Manifest(binding, tags), binding, LIMITS)
    try:
        terminal = switch_extracted(
            rows, tuple(words), SOURCE_MODULUS, TARGET_MODULUS, Rounding.PINNED_BINARY64,
        )
    finally:
        rows.retire()
    sys.stdout.buffer.write(RESPONSE.pack(*terminal))


def run(directory: Path) -> tuple[int, int]:
    random = SystemRandom()
    source_key = tuple(random.choice((-1, 1)) for _ in range(GEOMETRY.input_dimension))
    target_key = tuple(random.choice((-1, 1)) for _ in range(GEOMETRY.output_dimension))
    binding = Binding(1, random.randbytes(32), random.randbytes(32), GEOMETRY)
    source_mask = tuple(random.randrange(SOURCE_MODULUS) for _ in source_key)
    message = random.randrange(MESSAGE_MODULUS)
    body = (dot(source_mask, source_key) + SOURCE_MODULUS * message // MESSAGE_MODULUS) % SOURCE_MODULUS
    with TemporaryDirectory(dir=directory) as stage:
        path = Path(stage) / "rows"
        with path.open("xb", buffering=0) as writer:
            manifest = write_rows(writer, binding, LIMITS, sampled_rows(source_key, target_key, random))
        with path.open("rb", buffering=0) as reader:
            path.unlink()
            fd = reader.fileno()
            payload = REQUEST.pack(binding.epoch, binding.source_id, binding.target_id, *source_mask, body)
            process = subprocess.run(
                [sys.executable, "-m", "benchmarks.research.lwe_sampled_row_switch", "--evaluator-fd", str(fd)],
                pass_fds=(fd,), input=payload + manifest.tags, capture_output=True, timeout=10, check=True,
            )
    mask_a, mask_b, terminal_body = RESPONSE.unpack(process.stdout)
    # The sole decryption is here, in the client, after receiving terminal words.
    phase = (terminal_body - dot((mask_a, mask_b), target_key)) % TARGET_MODULUS
    decoded = ((2 * phase * MESSAGE_MODULUS + TARGET_MODULUS) // (2 * TARGET_MODULUS)) % MESSAGE_MODULUS
    if decoded != message:
        raise AssertionError("terminal plaintext mismatch")
    return Layout.checked(binding, LIMITS).row_count, 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("target"))
    parser.add_argument("--evaluator-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.evaluator_fd is not None:
        evaluate(args.evaluator_fd)
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    rows, opens = run(args.directory)
    print(f"{rows} sampled rows; separate evaluator; {opens} terminal open matched; pinned-binary64")


if __name__ == "__main__":
    main()
