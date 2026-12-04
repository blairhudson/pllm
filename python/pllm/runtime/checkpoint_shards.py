"""Bounded Safetensors shard metadata for admitted checkpoint readers."""

import math

import ml_dtypes
import numpy as np


FLOAT_DTYPES = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype(ml_dtypes.bfloat16).newbyteorder("<"),
}


def parse_shards(
    inventory,
    *,
    file_size,
    read_range,
    read_index,
    parse_json,
    validate_shape,
    tensor_count,
    max_rank,
    header_limit,
    metadata_limit,
    fail,
):
    """Return tensor locations in shard order without reading tensor payloads.

    The caller supplies an admitted inventory, exact bounded reads and its geometry
    check. Files, headers and shard ownership are independent of how the caller
    resolves tensor names or converts their bytes.
    """
    specs = {}
    indexes = []
    header_bytes = 0
    for name, entry in inventory:
        if name.endswith(".safetensors.index.json"):
            indexes.append((name, entry))
        if not name.endswith(".safetensors"):
            continue
        size = file_size(entry)
        prefix = read_range(name, entry, 0, 8)
        header_size = int.from_bytes(prefix, "little")
        header_bytes += header_size
        if (len(prefix) != 8 or not 0 < header_size <= header_limit
                or header_size + 8 > size or header_bytes > metadata_limit):
            raise fail("Safetensors header exceeds its byte limit")
        header = parse_json(read_range(name, entry, 8, header_size), "Safetensors header", header_limit)
        _parse_shard(header, name, header_size, size, specs, tensor_count, max_rank, validate_shape, fail)
        del header  # Release parsed metadata before reading the next shard or index.
    if len(specs) != tensor_count:
        raise fail("source tensor cardinality differs")
    if len(indexes) > 1:
        raise fail("multiple Safetensors indexes are unsupported")
    if indexes:
        name, entry = indexes[0]
        size = file_size(entry)
        if size > header_limit:
            raise fail(f"{name} exceeds its byte limit")
        index = parse_json(read_index(name, size, header_limit), "tensor index", header_limit)
        owners = index.get("weight_map")
        if (type(owners) is not dict or len(owners) != len(specs)
                or any(owners.get(key) != row[0] for key, row in specs.items())):
            raise fail("Safetensors shard index differs from headers")
    return specs


def _parse_shard(header, name, size, file_size, specs, tensor_count, max_rank, validate_shape, fail):
    metadata = header.pop("__metadata__", {})
    if type(metadata) is not dict or any(type(value) is not str for value in metadata.values()):
        raise fail("invalid Safetensors metadata")
    if not header or len(specs) + len(header) > tensor_count:
        raise fail("source tensor cardinality differs")
    spans = []
    for key, item in header.items():
        if key in specs:
            raise fail("duplicate source tensor")
        if (type(item) is not dict or set(item) != {"dtype", "shape", "data_offsets"}
                or type(item["dtype"]) is not str or item["dtype"] not in FLOAT_DTYPES
                or type(item["shape"]) is not list or not 1 <= len(item["shape"]) <= max_rank
                or any(type(d) is not int or d < 1 for d in item["shape"])
                or not validate_shape(key, item["shape"])):
            raise fail("source tensor has unsupported shape or dtype")
        shape, dtype = tuple(item["shape"]), item["dtype"]
        offsets = item["data_offsets"]
        if (type(offsets) is not list or len(offsets) != 2
                or any(type(i) is not int or i < 0 for i in offsets)
                or offsets[1] - offsets[0] != math.prod(shape) * FLOAT_DTYPES[dtype].itemsize
                or offsets[1] > file_size - size - 8):
            raise fail("source tensor byte range mismatch")
        begin, end = offsets
        spans.append((begin, end))
        specs[key] = (name, shape, dtype, 8 + size + begin, end - begin)
    end = 0
    for begin, stop in sorted(spans):
        if begin != end:
            raise fail("source has overlapping or gapped tensor ranges")
        end = stop
    if end + size + 8 != file_size:
        raise fail("source payload differs from header byte ranges")
