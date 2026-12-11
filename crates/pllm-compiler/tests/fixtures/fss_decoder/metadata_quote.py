"""Private generated metadata-only quote protocol."""

import hashlib
import json
import os
import stat
from dataclasses import dataclass

from pllm.runtime import source_io

from qualification_frames import WeightSpool
from qualification_plan import CONTRACT_BYTES, NATIVE_TOTALS, WORK_LIMIT, MetadataPrice


ACK_BYTES = 4096


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True, slots=True)
class LockPrice:
    read_bytes: int
    hash_bytes: int
    directory_entries: int

    def require(self, grant):
        for name in ("read_bytes", "hash_bytes", "directory_entries"):
            available = getattr(grant, name)
            if type(available) is not int or available < getattr(self, name):
                raise ValueError(f"qualification exact-lock {name} unfunded")


# Logical file reads, including separate resolver read and per-file EOF probes;
# two canonical JSON digests and up to six bounded inventory walks. This is
# not a syscall, kernel I/O or RSS measurement.
LOCK_PRICE = LockPrice(
    source_io._DECODER_METADATA_BYTES + source_io._MAX_HEADER_BYTES + source_io._MAX_FILES,
    source_io._DECODER_METADATA_BYTES + 2 * CONTRACT_BYTES,
    6 * (source_io._MAX_FILES + 1),
)


@dataclass(frozen=True, slots=True)
class MetadataContract:
    manifest: bytes
    manifest_pin: str
    pins: tuple
    shard_bytes: int
    inventory: tuple
    rotary_count: int
    native_totals: tuple
    price: MetadataPrice
    acknowledgement: bytes

    @classmethod
    def bind(cls, manifest, *, manifest_pin, pins, expected_native_totals, native_metadata_peak):
        """The manifest pin, four lock pins, peak and totals are trusted inputs."""
        if (type(manifest) is not bytes or not 0 < len(manifest) <= CONTRACT_BYTES
                or hashlib.sha256(manifest).hexdigest() != manifest_pin):
            raise ValueError("qualification physical manifest pin differs")
        row = source_io._checkpoint_json(manifest, "qualification metadata manifest")
        if (set(row) != {"pins", "shard_bytes", "tensors", "rotary_sha256"}
                or row["pins"] != pins
                or set(pins) != {"config", "tokenizer", "checkpoint", "source_lock"}
                or any(not _digest(pin) for pin in pins.values())):
            raise ValueError("qualification metadata lock pins differ")
        tensors, rotary = row["tensors"], row["rotary_sha256"]
        if (type(tensors) is not dict or type(rotary) is not dict or not 1 <= len(rotary) <= 48
                or any(not _digest(pin) for pin in rotary.values())):
            raise ValueError("qualification metadata inventory or rotary pins differ")
        inventory = {}
        for name, entry in tensors.items():
            if (type(entry) is not list or len(entry) != 3 or type(entry[0]) is not list
                    or entry[1] not in ("features", "rows_features", "input_output", "output_input")
                    or (len(entry[0]) == 1) != (entry[1] == "features")):
                raise ValueError("qualification metadata physical layout differs")
            inventory[name] = (entry[0], entry[2])
        weights = WeightSpool.quote(inventory).inventory
        shard_bytes = row["shard_bytes"]
        payload = sum(weight[-1] for weight in weights)
        if (type(shard_bytes) is not int or not payload + 8 < shard_bytes
                <= min(source_io._DECODER_SOURCE_BYTES, payload + 8 + source_io._DECODER_HEADER_BYTES)):
            raise ValueError("qualification metadata shard extent differs")
        if (set(expected_native_totals) != set(NATIVE_TOTALS)
                or any(type(value) is not int or not 0 < value < (1 << 53)
                       for value in expected_native_totals.values())
                or expected_native_totals["work_limit"] != WORK_LIMIT):
            raise ValueError("qualification metadata native totals invalid")
        ack = canonical({
            "schema": "pllm.fss.metadata-ack.v1",
            "manifest_sha256": manifest_pin,
            "inventory_sha256": hashlib.sha256(canonical(tensors)).hexdigest(),
            "rotary_sha256": hashlib.sha256(canonical(rotary)).hexdigest(),
            "totals": expected_native_totals,
        })
        return cls(manifest, manifest_pin, tuple(sorted(pins.items())), shard_bytes, weights,
                   len(rotary), tuple(sorted(expected_native_totals.items())),
                   MetadataPrice.quote(shard_bytes, len(weights), native_metadata_peak), ack)


def _digest(value):
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def check_ack(path, expected):
    # The child publishes by atomic rename. Retain one descriptor and reject
    # symlinks, special files, overflow, trailing bytes and noncanonical JSON.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("qualification metadata acknowledgement is not a file")
        if stream.read(ACK_BYTES + 1) != expected:
            raise ValueError("qualification metadata acknowledgement differs")
