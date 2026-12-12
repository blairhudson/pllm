"""Offline Qwen 1+2 source and ordinary Program reference."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from math import cos, prod, sin
import os
from pathlib import Path
import stat
from struct import pack, unpack

from run_pinned_quote import SCALAR_COMMITMENTS
from semantic_plan_reference import (
    EMBEDDING, PLAN_SCHEMA, canonical_stream, pinned_config_bytes, pinned_semantic_plan,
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
PUBLISHER_PINS = dict(shard_size=SHARD_BYTES, shard_digest=SHARD_SHA256,
                      header_size=HEADER_BYTES, header_digest=HEADER_SHA256)
PROGRAM_GEOMETRY = (1, 2, 2, 151_936)  # Input, selections, physical prefix, vocabulary.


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
    return _source_digests(inventory, rotary, lambda name: _checked_chunks(stream, *payloads[name]))


def _source_digests(inventory, rotary, chunks):
    return streaming_source_digests(
        ((name, "bf16", inventory[name], chunks(name)) for name in sorted(inventory)),
        rotary,
    )


def _file_identity(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _path_identity(path):
    parent = path.parent.stat()
    return (parent.st_dev, parent.st_ino), _file_identity(path.lstat())


class RetainedShard:
    """One descriptor and exact, sequential passes over authenticated ranges."""

    def __init__(self, stream, path, path_identity, inventory, **pins):
        self._stream = stream
        self._path = path
        self._path_identity = path_identity
        self._check_descriptor()
        self.check_path()
        self._phase = "authenticate"
        self._budget = pins["shard_size"]
        self._remaining = {}
        self._active = False
        self.bytes_read = {self._phase: 0}
        self._payloads = _authenticate(self, inventory, **pins)

    def _check_descriptor(self):
        if _file_identity(os.fstat(self._stream.fileno())) != self._path_identity[1]:
            raise ValueError("publisher descriptor identity changed")

    def check_path(self):
        try:
            current = _path_identity(self._path)
        except OSError as exc:
            raise ValueError("publisher pathname identity changed") from exc
        if current != self._path_identity:
            raise ValueError("publisher pathname identity changed")

    def finish_pass(self):
        if self._active or self._remaining or self.bytes_read[self._phase] != self._budget:
            raise ValueError("publisher pass did not exhaust its exact ranges")
        self._check_descriptor()
        self.check_path()

    def begin_pass(self, phase, *, reread=None):
        self.finish_pass()
        if phase in self.bytes_read:
            raise ValueError("duplicate publisher pass")
        self._phase = phase
        self._remaining = dict.fromkeys(self._payloads, 1)
        if reread is not None:
            self._remaining[reread] += 1
        self._budget = sum(self._payloads[name][1] * count
                           for name, count in self._remaining.items())
        self.bytes_read[phase] = 0

    def read(self, size):
        data = self._stream.read(size)
        self.bytes_read[self._phase] += len(data)
        if self.bytes_read[self._phase] > self._budget:
            raise ValueError("publisher read budget exceeded")
        return data

    def seek(self, offset):
        self._stream.seek(offset)

    def chunks(self, name):
        if self._active or name not in self._remaining:
            raise ValueError("unexpected publisher range read")
        self._active = True
        yield from _checked_chunks(self, *self._payloads[name])
        self._active = False
        self._remaining[name] -= 1
        if self._remaining[name] == 0:
            del self._remaining[name]


@contextmanager
def retained_shard(path, inventory, **pins):
    def open_blob(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    path = Path(path).absolute()
    path_identity = _path_identity(path)
    _, file_identity = path_identity
    if not stat.S_ISREG(file_identity[2]) or file_identity[3] != pins["shard_size"]:
        raise ValueError("publisher blob is not a regular file of the pinned size")

    with open(path, "rb", buffering=0, opener=open_blob) as stream:
        shard = RetainedShard(stream, path, path_identity, inventory, **pins)
        yield shard
        shard.finish_pass()
    shard.check_path()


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


def _pinned_program(path, inventory, plan, rotary):
    from program_pin_reference import INPUT_TOKENS, PROFILE, SELECTIONS, SEQUENCE, retained_program_pin

    geometry = INPUT_TOKENS, SELECTIONS, SEQUENCE, inventory[EMBEDDING][0]
    if (geometry != PROGRAM_GEOMETRY or plan["prefill"]["query_sequence"] != INPUT_TOKENS
            or plan["decode"]["maximum_key_sequence"] != SEQUENCE
            or inventory[EMBEDDING][1:] != [896] or len(inventory) != 290):
        raise ValueError("full-width ordinary Program geometry differs")

    ieee, q12 = (SCALAR_COMMITMENTS[key].hex() for key in ("input_digest", "source"))
    candidate = retained_program_pin(
        path, inventory, plan, rotary, expected_semantic=PLAN_SHA256,
        expected_source=(ieee, q12), **PUBLISHER_PINS,
    )
    return dict(candidate, ordered_ieee=ieee, q12_source=q12, semantic_plan=PLAN_SHA256,
                geometry=geometry, profile=PROFILE.decode("ascii"),
                capacity="decoder.v1", schedule="tensor-v1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", action="store_true", help="derive an ordinary Program candidate")
    parser.add_argument("publisher_blob", type=Path, help="local regular blob, not snapshot symlink")
    parser.add_argument("inventory", type=Path, help="retained canonical publisher inventory")
    args = parser.parse_args(argv)

    fixture = Path(__file__).resolve().parents[5] / "tests/fixtures/qwen25_0_5b_config.json"
    with args.inventory.open("rb") as stream:
        storage = stream.read(64 << 10)
    plan = pinned_semantic_plan(pinned_config_bytes(fixture.read_bytes()), storage)
    semantic = sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest()
    if semantic != PLAN_SHA256:
        raise ValueError("full-width semantic plan pin differs")
    rotary = pinned_rotary(plan)
    inventory = {name: shape for name, shape, _ in json.loads(storage)}
    if args.program:
        result = _pinned_program(args.publisher_blob, inventory, plan, rotary)
    else:
        with retained_shard(args.publisher_blob, inventory, **PUBLISHER_PINS) as shard:
            shard.begin_pass("source")
            ieee, q12 = _source_digests(inventory, rotary, shard.chunks)
        result = {"ordered_ieee": ieee, "q12_source": q12, "semantic_plan": semantic}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
