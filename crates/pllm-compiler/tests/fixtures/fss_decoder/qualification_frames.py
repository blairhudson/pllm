"""Private streaming weight spool for offline source qualification.

The supervisor owns the spool and its lease. A terminal marker is not a
publication credential: require descriptor close, reader exit, a lock recheck
and native backing retirement at their respective handoffs.
"""

import hashlib
import math
import struct
from dataclasses import dataclass

from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import _append_sealed_shard, _import_bound
from pllm.runtime._authenticated_source_file import _LEAF_BYTES, _check_cancel


# Original IEEE bytes, in physical checkpoint orientation. Offset is in
# elements, not bytes. Cumulative spool size can exceed a u32.
_HEADER = struct.Struct("<IBQI")  # ordinal, dtype, element offset, payload bytes
_TERMINAL = b"done"
_DTYPES = {"F32": (0, 4), "F16": (1, 2), "BF16": (2, 2)}


@dataclass(frozen=True, slots=True)
class WeightSpool:
    """Quote an independently admitted physical inventory before copying."""

    inventory: tuple
    frames: int
    disk_bytes: int

    @classmethod
    def quote(cls, inventory):
        if not 1 <= len(inventory) <= 1024:
            raise ValueError("qualification weight inventory count")
        frames = payload = 0
        ordered = []
        for name, (shape, dtype) in sorted(inventory.items()):
            if (type(name) is not str or not 1 <= len(name) <= 1024 or
                    not 1 <= len(shape) <= 2 or
                    any(type(n) is not int or n <= 0 for n in shape) or dtype not in _DTYPES):
                raise ValueError("qualification weight shape or dtype")
            tag, width = _DTYPES[dtype]
            extent = math.prod(shape) * width
            payload += extent
            if payload > source_io._DECODER_SOURCE_BYTES:
                raise ValueError("qualification weight payload exceeds envelope")
            frames += (extent + _LEAF_BYTES - 1) // _LEAF_BYTES
            ordered.append((name, tuple(shape), dtype, tag, width, extent))
        return cls(tuple(ordered), frames, payload + frames * _HEADER.size + len(_TERMINAL))

    def _frames(self):
        for ordinal, (name, _, dtype, tag, width, extent) in enumerate(self.inventory):
            for offset in range(0, extent, _LEAF_BYTES):
                yield name, dtype, ordinal, tag, offset // width, min(_LEAF_BYTES, extent - offset)

    def reader_quote(self, *, file_bytes, header_limit):
        return _import_bound(file_bytes, len(self.inventory), header_limit)

    def ingest(self, shard, row, stream, *, header_limit, funded_disk_bytes, cancelled=None):
        """Write one funded spool and return its private handoff digest."""
        if funded_disk_bytes < self.disk_bytes:
            raise ValueError("qualification weight spool unfunded")
        inventory = {name: (shape, dtype) for name, shape, dtype, *_ in self.inventory}
        expected = self._frames()
        write = stream.write
        digest = hashlib.sha256()

        def emit(data):
            _check_cancel(cancelled)
            if write(data) != len(data):
                raise ValueError("short qualification spool write")
            digest.update(data)

        class Sink:
            def append(self, name, dtype, offset, data):
                spec = next(expected, None)
                if spec is None:
                    raise ValueError("extra qualification weight frame")
                key, wire_dtype, ordinal, tag, begin, size = spec
                if (name, dtype, offset, len(data)) != (key, wire_dtype, begin, size):
                    raise ValueError("qualification weight frame differs")
                emit(_HEADER.pack(ordinal, tag, begin, size))
                emit(data)

            def cancel(self):
                pass  # Supervisor owns and retires partial spool.

        def finish(_sink, _quote):
            if next(expected, None) is not None:
                raise ValueError("incomplete qualification weight spool")
            emit(_TERMINAL)

        _append_sealed_shard(
            shard, row, inventory, header_limit=header_limit,
            file_limit=source_io._DECODER_SOURCE_BYTES,
            make_builder=Sink, finish=finish, cancelled=cancelled,
        )
        return digest.digest()

    def consume(self, stream, append, *, expected_digest, cancelled=None):
        """Reference for native decoding. Append must consume, not retain, frame bytes."""
        if type(expected_digest) is not bytes or len(expected_digest) != 32:
            raise ValueError("invalid qualification spool digest")
        digest = hashlib.sha256()
        for name, dtype, ordinal, tag, begin, size in self._frames():
            _check_cancel(cancelled)
            header = stream.read(_HEADER.size)
            if header != _HEADER.pack(ordinal, tag, begin, size):
                raise ValueError("qualification weight frame header differs")
            frame = stream.read(size)
            if len(frame) != size:
                raise ValueError("truncated qualification weight frame")
            digest.update(header)
            digest.update(frame)
            _check_cancel(cancelled)
            append(name, dtype, begin, frame)
            del frame
        _check_cancel(cancelled)
        if stream.read(len(_TERMINAL)) != _TERMINAL or stream.read(1):
            raise ValueError("qualification weight spool terminal differs")
        digest.update(_TERMINAL)
        if digest.digest() != expected_digest:
            raise ValueError("qualification weight spool digest differs")
        _check_cancel(cancelled)
