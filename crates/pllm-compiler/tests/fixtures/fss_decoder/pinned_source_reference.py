"""Offline Qwen 1+2 source-only oracle; no runtime, compiler, or tape imports."""

import argparse
from hashlib import sha256
import json
from math import cos, prod, sin
import os
from pathlib import Path
import stat
from struct import pack, unpack

from semantic_plan_reference import (
    PLAN_SCHEMA, canonical_stream, pinned_config_bytes, pinned_semantic_plan,
)
from source_digest_reference import streaming_source_digests


# Publisher-header attestation pins. Header digest excludes its u64 length.
SHARD_BYTES = 988_097_824
SHARD_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
HEADER_BYTES = 32_280
HEADER_SHA256 = "bd808652be103f0e4e29786b9aa8829e0f38607880486926c7246ee2de577a76"
ROTARY_SHA256 = "0d057add69453c97e0cd97aa293ecdfbdc80db10dca05913190d4ec656254bf3"
PLAN_SHA256 = "9789aca4a6a9f8623ad463f4ecf63a1608feb8c71ce1b830563566784dccd19a"
CHUNK_BYTES = 128 << 10


def _read_exact(stream, size):
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError("short publisher shard read")
    return raw


def _chunks(stream, size):
    while size:
        length = min(size, CHUNK_BYTES)
        yield _read_exact(stream, length)
        size -= length


def _authenticate(stream, inventory, *, shard_size, shard_digest, header_size, header_digest):
    length = _read_exact(stream, 8)
    if unpack("<Q", length)[0] != header_size:
        raise ValueError("publisher header length differs")
    raw = _read_exact(stream, header_size)
    if sha256(raw).hexdigest() != header_digest:
        raise ValueError("publisher header digest differs")
    header = json.loads(raw)
    header.pop("__metadata__", None)
    if set(header) != set(inventory):
        raise ValueError("publisher tensor names differ")
    physical = []
    for name, shape in inventory.items():
        row = header[name]
        start, end = row["data_offsets"]
        if (row["dtype"] != "BF16" or row["shape"] != shape
                or type(start) is not int or type(end) is not int or start < 0
                or end - start != 2 * prod(shape) or end > shard_size - 8 - header_size):
            raise ValueError("publisher tensor metadata differs")
        physical.append((start, end, name))

    # Authenticate the physical file first, retaining only per-tensor hashes.
    # Revalidate the exact bytes fed to the oracle in the subsequent name order.
    whole = sha256(length + raw)
    payload_hashes = {}
    cursor = 0
    for start, end, name in sorted(physical):
        if start != cursor:
            raise ValueError("publisher tensor offsets overlap or have a gap")
        tensor = sha256()
        for raw in _chunks(stream, end - start):
            whole.update(raw)
            tensor.update(raw)
        payload_hashes[name] = (8 + header_size + start, end - start, tensor.digest())
        cursor = end
    if (cursor + 8 + header_size != shard_size or stream.read(1)
            or whole.hexdigest() != shard_digest):
        raise ValueError("publisher shard digest or size differs")
    return payload_hashes


def _checked_chunks(stream, offset, size, expected):
    stream.seek(offset)
    digest = sha256()
    for raw in _chunks(stream, size):
        digest.update(raw)
        yield raw
    if digest.digest() != expected:
        raise ValueError("publisher tensor changed after authentication")


def _shard_digests(stream, inventory, rotary, **pins):
    payloads = _authenticate(stream, inventory, **pins)
    return streaming_source_digests(
        ((name, "bf16", inventory[name], _checked_chunks(stream, *payloads[name]))
         for name in sorted(inventory)),
        rotary,
    )


def pinned_rotary(plan):
    """Derive F32 split-half tables from the independent semantic plan."""
    rotary = {}
    for phase in ("prefill", "decode"):
        descriptors = {}
        for op in plan[phase]["operations"]:
            if op["operator"] != "rotary_embedding":
                continue
            width = op["output_shape"][-1]
            attrs = op["attributes"]
            if (width != 64 or attrs["theta"] != 1_000_000
                    or attrs["pairing"] != "split_half"
                    or attrs["position_policy"] != "sequential_absolute"
                    or attrs["rotary_dimensions"] != width
                    or attrs["coefficient_profile"] != "pllm.numeric.rope.q30.libm.v1"
                    or attrs["tail_policy"] != "unchanged"
                    or attrs.get("frequency_scaling") is not None):
                raise ValueError("full-width rotary semantics differ")
            descriptors[op["id"]] = (attrs["theta"], width)
        if phase == "prefill":
            reference = descriptors
        elif descriptors != reference:
            raise ValueError("rotary descriptors differ across phases")
    if len(reference) != 48:
        raise ValueError("full-width rotary inventory differs")

    for operation, (theta, width) in reference.items():
        half_frequencies = tuple(theta ** (-index / (width // 2)) for index in range(width // 2))
        angles = tuple(position * frequency for position in range(2)
                       for frequency in half_frequencies * 2)
        cosine = tuple(pack("<f", cos(angle)) for angle in angles)
        sine = tuple(pack("<f", sin(angle)) for angle in angles)
        if sha256(b"".join(cosine + sine)).hexdigest() != ROTARY_SHA256:
            raise ValueError("full-width rotary F32 pin differs on this host")
        rotary[operation] = (theta, (2, width), tuple(word[::-1].hex() for word in cosine),
                             tuple(word[::-1].hex() for word in sine))
    return rotary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("publisher_blob", type=Path, help="local regular blob, not snapshot symlink")
    parser.add_argument("inventory", type=Path, help="retained canonical publisher inventory")
    args = parser.parse_args()

    fixture = Path(__file__).resolve().parents[5] / "tests/fixtures/qwen25_0_5b_config.json"
    with args.inventory.open("rb") as stream:
        storage = stream.read(64 << 10)
    plan = pinned_semantic_plan(pinned_config_bytes(fixture.read_bytes()), storage)
    semantic = sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest()
    if semantic != PLAN_SHA256:
        raise ValueError("full-width semantic plan pin differs")
    rotary = pinned_rotary(plan)
    inventory = {name: shape for name, shape, _ in json.loads(storage)}
    fd = os.open(args.publisher_blob, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != SHARD_BYTES:
            raise ValueError("publisher blob is not a regular file of the pinned size")
        ieee, q12 = _shard_digests(stream, inventory, rotary, shard_size=SHARD_BYTES,
                                  shard_digest=SHARD_SHA256, header_size=HEADER_BYTES,
                                  header_digest=HEADER_SHA256)
    print(json.dumps({"ordered_ieee": ieee, "q12_source": q12, "semantic_plan": semantic},
                     sort_keys=True))


if __name__ == "__main__":
    main()
