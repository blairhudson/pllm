"""Bounded Safetensors shard metadata and frames for admitted checkpoint readers."""

import math
from pathlib import Path

import numpy as np

from . import source_io
from .safetensors_store import FLOAT_DTYPES as FLOAT_DTYPES
from .safetensors_store import SafeTensorStore, TensorLocation, TensorStoreError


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
        del prefix  # Do not overlap the prefix with full-header assembly.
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


def _initialize_tensor_metadata(store, root, specs):
    """Install already parsed metadata without invoking filesystem discovery."""
    store.root = root
    store._specs = dict(specs)
    store._locations = {
        name: TensorLocation(name, root / row[0] if root is not None else Path(row[0]))
        for name, row in specs.items()
    }
    store._metadata = {name: (row[1], row[2]) for name, row in specs.items()}
    store._cache, store._file_signatures, store.quantization = {}, {}, {}


def _contiguous_region(shape, selection):
    """Return the start, element count, and shape of one C-order region."""
    axes = selection if type(selection) is tuple else (selection,)
    if len(axes) > len(shape) + 1:
        raise TensorStoreError("slice has too many axes")
    ellipses = [i for i, axis in enumerate(axes) if axis is Ellipsis]
    missing = len(shape) - len(axes) + len(ellipses)
    if len(ellipses) > 1 or missing < 0:
        raise TensorStoreError("slice has invalid axes")
    if ellipses:
        i = ellipses[0]
        axes = axes[:i] + (slice(None),) * missing + axes[i + 1:]
    else:
        axes += (slice(None),) * missing

    first = last = 0
    region_shape = []
    for width, axis in zip(shape, axes, strict=True):
        if type(axis) is int:
            start = axis if axis >= 0 else width + axis
            stop = start + 1
        elif type(axis) is slice:
            if axis.step is not None and (type(axis.step) is not int or axis.step != 1):
                raise TensorStoreError("slice step must be one")
            start = 0 if axis.start is None else axis.start
            stop = width if axis.stop is None else axis.stop
        else:
            raise TensorStoreError("unsupported checkpoint slice index")
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < width or not start <= stop <= width):
            raise TensorStoreError("checkpoint slice bounds are invalid")
        if type(axis) is slice:
            region_shape.append(stop - start)
        first = first * width + start
        last = last * width + stop - 1

    count = math.prod(region_shape)
    # Unit-step indices are monotone. Holes make the span larger than the result.
    if count and last - first + 1 != count:
        raise TensorStoreError("checkpoint slice must be contiguous in C order")
    return first, count, tuple(region_shape)


class _AdmittedTensorStore(SafeTensorStore):
    """Shared resolution/conversion with frozen metadata and checked range reads."""

    def __init__(self, root, identities, specs):
        # The ordinary constructor re-opens config/headers. All metadata here
        # already came from bounded reads; inherited metadata access never reopens.
        _initialize_tensor_metadata(self, root, specs)
        self._identities = dict(identities)

    def get(self, key_or_suffix, *, dtype=np.float32):
        key = self.resolve(key_or_suffix)
        filename, shape, source_dtype, offset, size = self._specs[key]
        raw = source_io._read_range(self.root / filename, self._identities[filename], offset, size)
        value = np.frombuffer(raw, dtype=FLOAT_DTYPES[source_dtype]).reshape(shape)
        return self._convert(value, dtype)

    def get_slice(self, key_or_suffix, selection, *, dtype=np.float32):
        """Read one bounded C-order span using integers, unit slices, or ellipsis.

        Slice bounds must be in range; omitted axes are selected in full.
        Empty regions use frozen metadata alone.
        """
        return self._read_slice(self._specs[self.resolve(key_or_suffix)], selection, dtype)

    def iter_slices(self, key_or_suffix, selections, *, dtype=np.float32):
        """Read and recheck each region independently, without retaining prior results."""
        spec = self._specs[self.resolve(key_or_suffix)]
        for selection in selections:
            yield self._read_slice(spec, selection, dtype)

    def _read_slice(self, spec, selection, dtype):
        filename, shape, source_dtype, offset, _ = spec
        first, count, region_shape = _contiguous_region(shape, selection)
        encoding = FLOAT_DTYPES[source_dtype]
        output_dtype = None if dtype is None else np.dtype(dtype)
        if output_dtype is not None and (
            output_dtype.hasobject or output_dtype.subdtype is not None or not output_dtype.itemsize
        ):
            raise TensorStoreError("checkpoint slices require a fixed-size output dtype without objects")
        # The checked read's existing limit also caps each conversion buffer.
        # BF16 widens to F32 before any requested cast, including dtype=None.
        widest = np.dtype(np.float32).itemsize if source_dtype == "BF16" else encoding.itemsize
        if output_dtype is not None:
            widest = max(widest, output_dtype.itemsize)
        if count * widest > source_io._MAX_SOURCE_BYTES:
            raise TensorStoreError("checkpoint slice exceeds its byte limit")
        raw = b""
        if count:
            raw = source_io._read_range(
                self.root / filename, self._identities[filename],
                offset + first * encoding.itemsize, count * encoding.itemsize,
            )
        return self._convert(np.frombuffer(raw, dtype=encoding).reshape(region_shape), output_dtype)

    def read_float_tensor_bytes(self, key, *, shape, dtype):
        spec = self._specs.get(key)
        if spec is None or spec[1:3] != (shape, dtype) or dtype not in FLOAT_DTYPES:
            raise TensorStoreError("float tensor metadata differs from its pin")
        filename, _, _, offset, size = spec
        return source_io._read_range(self.root / filename, self._identities[filename], offset, size)


def _source_float_frame(path, identity, offset, count, dtype):
    raw = source_io._read_range(path, identity, offset, count * FLOAT_DTYPES[dtype].itemsize)
    return _source_float_frame_from_bytes(raw, dtype)


def _source_float_frame_from_bytes(raw, dtype):
    """Canonical conversion only; no path lookup or source authority."""
    value = np.frombuffer(raw, dtype=FLOAT_DTYPES[dtype])
    # F16/BF16 widening is exact, including signed zero.
    value = SafeTensorStore._convert(value, np.dtype("<f4"))
    if not np.all(np.isfinite(value)):
        raise source_io.DelegatedSourceError("GKM source tensor has invalid values")
    return value.tobytes(order="C")
