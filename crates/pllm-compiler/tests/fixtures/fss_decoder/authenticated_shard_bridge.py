"""Test-only pipe producer for the generated descriptor/SourceBuilder join."""

import json
import os
import struct
import sys
from pathlib import Path

from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import _append_sealed_shard
from pllm.runtime._authenticated_source_file import _SelectedFile, _SourceFileError

LIMIT = 16 << 10


def produce(path, digest, inventory, fault, output):
    info = path.lstat()
    row = _SelectedFile(str(path), path.name, info.st_size,
                        source_io._stat_identity(info), digest)
    shapes = {name: (tuple(shape), "F32") for name, shape in inventory.items()}
    ordinals = {name: index for index, name in enumerate(sorted(shapes))}

    class Sink:
        def append(self, name, _dtype, offset, frame):
            ordinal = ordinals[name]
            if fault == "frame" and ordinal == 1:
                offset += 1
            output.write(struct.pack("<III", ordinal, offset, len(frame)))
            output.write(frame)
            output.flush()
            if fault == "truncate" and ordinal == 0:
                os.truncate(path, row.size - 1)

        def cancel(self):
            pass  # The parent owns the sole draft; no terminal marker escapes.

    _append_sealed_shard(
        "generated.safetensors", row, shapes, file_limit=LIMIT, header_limit=LIMIT,
        make_builder=Sink, finish=lambda *_: output.write(b"done"),
    )


if __name__ == "__main__":
    path, digest, inventory, fault = sys.argv[1:]
    try:
        produce(Path(path), bytes.fromhex(digest), json.loads(inventory),
                fault, sys.stdout.buffer)
    except (_SourceFileError, ValueError):
        sys.exit(2)
