import json
import weakref

import numpy as np
import pytest
import safetensors
from safetensors.numpy import save_file

from pllm.runtime import checkpoint_shards, source_io
from pllm.runtime.safetensors_store import TensorStoreError


def _admitted_store(tmp_path, values):
    path = tmp_path / "model.safetensors"
    save_file({"model.weight": values, "model.other": np.ones(4, dtype=np.float32)}, path)
    identity = source_io._checkpoint_identity(path)
    specs = checkpoint_shards.parse_shards(
        [(path.name, identity)],
        file_size=lambda entry: entry[9],
        read_range=lambda name, entry, start, size: source_io._read_range(
            tmp_path / name, entry, start, size
        ),
        read_index=None,
        parse_json=lambda raw, *_: json.loads(raw),
        validate_shape=lambda key, shape: True,
        tensor_count=2,
        max_rank=3,
        header_limit=1024,
        metadata_limit=1024,
        fail=TensorStoreError,
    )
    store = checkpoint_shards._AdmittedTensorStore(tmp_path, {path.name: identity}, specs)
    return store, path, identity, specs["model.weight"][3]


def _forbidden(*args, **kwargs):
    pytest.fail("unexpected checkpoint open or read")


@pytest.mark.parametrize(
    ("encoding", "dtype", "expected_dtype"),
    [
        ("F32", None, np.float32),
        ("F16", None, np.float16),
        ("F16", np.float32, np.float32),
        ("BF16", None, np.float32),
        ("BF16", np.float64, np.float64),
    ],
)
def test_admitted_slices_read_exact_payload_regions(tmp_path, monkeypatch, encoding, dtype, expected_dtype):
    source_dtype = checkpoint_shards.FLOAT_DTYPES[encoding]
    values = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
    values[1, 0, 0] = -0.0
    values = values.astype(source_dtype)
    store, path, identity, offset = _admitted_store(tmp_path, values)
    reads = []
    read_range = source_io._read_range

    def record_read(file, pin, start, size):
        raw = read_range(file, pin, start, size)
        reads.append((file, pin, start, size, raw))
        return raw

    monkeypatch.setattr(safetensors, "safe_open", _forbidden)
    monkeypatch.setattr(store, "get", _forbidden)
    monkeypatch.setattr(source_io, "_read_range", record_read)
    itemsize = source_dtype.itemsize

    selections = (slice(1, 2), (slice(2, 3), 1, slice(1, 3)), (-1, 0, ...), (-1, 0, 0))
    regions = ((8, 8), (21, 2), (16, 4), (16, 1))
    for selection, (begin, count) in zip(selections, regions, strict=True):
        actual = store.get_slice("weight", selection, dtype=dtype)
        expected = np.ascontiguousarray(values[selection], dtype=expected_dtype)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.flags.c_contiguous
        assert actual.tobytes() == expected.tobytes()
        assert reads.pop() == (
            path, identity, offset + begin * itemsize, count * itemsize,
            values.reshape(-1)[begin:begin + count].tobytes(),
        )
        assert not reads
    assert not store._cache


@pytest.mark.parametrize("selection", [
    (slice(None), slice(1, 2)),
    slice(None, None, 2),
    slice(None, None, -1),
    slice(None, None, 0),
    slice(-1, 2),
    slice(2, 1),
    slice(0, 4),
    slice(0.0, 2),
    (slice(None), slice(None), slice(None)),
    (Ellipsis, Ellipsis),
    [0, 1],
    None,
    True,
    3,
    -4,
])
def test_admitted_slices_reject_invalid_selections_before_io(tmp_path, monkeypatch, selection):
    store, _, _, _ = _admitted_store(tmp_path, np.zeros((3, 4), dtype=np.float32))
    monkeypatch.setattr(source_io, "_read_range", _forbidden)
    with pytest.raises(TensorStoreError):
        store.get_slice("weight", selection)
    with pytest.raises(TensorStoreError):
        next(store.iter_slices("weight", [selection]))


def test_admitted_slice_checks_conversion_bound_and_empty_regions_before_io(tmp_path, monkeypatch):
    # Raw BF16 fits; its F32 intermediate exceeds the existing 8 MiB read cap.
    values = np.zeros((3, 1 << 20), dtype=checkpoint_shards.FLOAT_DTYPES["BF16"])
    store, _, _, _ = _admitted_store(tmp_path, values)
    monkeypatch.setattr(source_io, "_read_range", _forbidden)
    with pytest.raises(TensorStoreError, match="byte limit"):
        store.get_slice("weight", (...,), dtype=np.float16)
    with pytest.raises(TensorStoreError, match="output dtype"):
        store.get_slice("weight", (0, slice(0, 1)), dtype=object)
    empty = store.get_slice("weight", slice(1, 1), dtype=None)
    assert empty.shape == (0, values.shape[1])
    assert empty.dtype == np.float32


def test_admitted_iterator_is_lazy_releases_rows_and_rejects_replacement(tmp_path, monkeypatch):
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    store, path, _, offset = _admitted_store(tmp_path, values)
    calls = []
    previous = None
    read_range = source_io._read_range

    def record_read(file, pin, start, size):
        assert previous is None or previous() is None
        calls.append((start, size))
        return read_range(file, pin, start, size)

    monkeypatch.setattr(safetensors, "safe_open", _forbidden)
    monkeypatch.setattr(source_io, "_read_range", record_read)
    rows = store.iter_slices("weight", (slice(i, i + 1) for i in range(3)))
    assert not calls
    first = next(rows)
    np.testing.assert_array_equal(first, values[:1])
    previous = weakref.ref(first)
    del first
    np.testing.assert_array_equal(next(rows), values[1:2])
    assert calls == [(offset, 16), (offset + 16, 16)]

    replacement = tmp_path / "replacement.safetensors"
    replacement.write_bytes(path.read_bytes())
    replacement.replace(path)
    with pytest.raises(source_io.DelegatedSourceError, match="source changed before reading"):
        next(rows)
    assert calls == [(offset, 16), (offset + 16, 16), (offset + 32, 16)]
    with pytest.raises(StopIteration):
        next(rows)
