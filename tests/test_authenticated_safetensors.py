import copy
import hashlib
import io
import json
import os
import pickle
import shutil
import struct
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from pllm import model_loader
from pllm.configuration import Model
from pllm.deployment import resources as ledger
from pllm.runtime import benchmark_memory, checkpoint_shards, source_io
from pllm.runtime import _authenticated_safetensors as safetensors
from pllm.runtime import _authenticated_source_file as source
from pllm.runtime._authenticated_safetensors import (
    _Bf16RowBinding,
    _Bf16RowRequest,
    _Bf16RowSpan,
    _append_sealed_shard,
    _attest_shard_header,
    _header_attestation_bound,
    _import_bound,
    _verify_shard_metadata,
)
from pllm.runtime._fss_qualification_lock import _select_lock
from test_benchmark_resource_policy import _install_registry_domain, observation


LEAF = source._LEAF_BYTES


@pytest.fixture
def bf16_slice(tmp_path):
    root = tmp_path.resolve()
    logical = root / "generated.safetensors"
    blob = root / "blob"
    header = (
        b'{"left":{"dtype":"BF16","shape":[3,8],"data_offsets":[0,48]},'
        b'"right":{"dtype":"BF16","shape":[3,8],"data_offsets":[48,96]},'
        b'"bias":{"dtype":"BF16","shape":[3],"data_offsets":[96,102]}}'
    ).ljust(2 * LEAF - 48)
    raw = struct.pack("<Q", len(header)) + header + struct.pack(
        "<51H", *range(0x3F01, 0x3F19), *range(0x4001, 0x4019), 0x8000, 0x3F80, 0xBF81,
    )
    # Frozen independently of the file and its parser/reader.
    binding = _Bf16RowBinding(
        "a" * 40, hashlib.sha256(b'{"fixture":"generated"}').digest(),
        hashlib.sha256(b"generated projection plan v1").digest(), "generated.safetensors",
        131134, bytes.fromhex("b26305cde2ca7f87698d7c14cdc263ed8e24d2c2e0e412b1d6bffcbd88eab486"),
        (("left", (3, 8), "BF16"), ("right", (3, 8), "BF16"), ("bias", (3,), "BF16")),
        (
            _Bf16RowSpan("projection.left", "decode", "weight", "left", "BF16-LE-C", (3, 8), 2, 1),
            _Bf16RowSpan("projection.right", "decode", "weight", "right", "BF16-LE-C", (3, 8), 2, 1),
            _Bf16RowSpan("projection.left", "decode", "bias", "bias", "BF16-LE-C", (3,), 2, 1),
        ),
    )
    assert len(raw) == binding.shard_size and hashlib.sha256(raw).digest() == binding.shard_sha256
    blob.write_bytes(raw)
    logical.symlink_to(blob.name)
    identity = source_io._checkpoint_identity(logical)
    row = source._SelectedFile(str(blob), blob.name, len(raw), identity[6:], binding.shard_sha256)
    admission = dict(logical_path=str(logical), logical_identity=identity, header_limit=2 * LEAF)

    def issue(expected=binding, selected=row):
        return _Bf16RowRequest(expected, selected, **admission)

    return SimpleNamespace(issue=issue, binding=binding, row=row, blob=blob,
                           logical=logical, raw=raw, data_start=8 + len(header), admission=admission)


def _consume_bf16(request, binding, **overrides):
    options = dict(generation=request.generation, grant=request.quote)
    options.update(overrides)
    return request.consume(binding, **options)


def test_bf16_slice_bundle_after_close_owns_exact_words(bf16_slice, monkeypatch):
    fixture = bf16_slice
    request = fixture.issue()
    metadata = _import_bound(fixture.row.size, 3, 2 * LEAF, metadata_only=True)
    quote = request.quote
    assert quote.range_calls == metadata.range_calls + 3
    assert quote.range_pread_calls == metadata.range_pread_calls + 6
    assert quote.range_leaf_bytes == metadata.range_leaf_bytes + 6 * LEAF
    assert quote.hash_input_bytes == metadata.hash_input_bytes + 6 * LEAF
    assert quote.append_payload_peak_bytes == 32 * 3 + 2 * LEAF + 34

    read, close = source._AuthenticatedSourceFile.read_verified, source._AuthenticatedSourceFile.close
    open_fd, pread, open_path = os.open, os.pread, Path.open
    ranges, retired, opens, reads = [], [], [], []

    def track_open(path, *args, **kwargs):
        opens.append(path)
        return open_fd(path, *args, **kwargs)

    def track_pread(fd, count, offset):
        assert not retired
        reads.append((fd, count, offset))
        return pread(fd, count, offset)

    def refuse_path_read(path, mode="r", *args, **kwargs):
        assert path not in (fixture.logical, fixture.blob) or mode == "wb"
        return open_path(path, mode, *args, **kwargs)

    def track_read(owner, offset, count, **kwargs):
        ranges.append((offset, count))
        return read(owner, offset, count, **kwargs)

    def track_close(owner):
        retired.append(close(owner))
        return retired[-1]

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "pread", track_pread)
    monkeypatch.setattr(Path, "open", refuse_path_read)
    monkeypatch.setattr(source._AuthenticatedSourceFile, "read_verified", track_read)
    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", track_close)
    bundle = _consume_bf16(request, fixture.binding)
    assert retired == [True] and opens == [str(fixture.blob)]
    seal, later = reads[:quote.seal_pread_calls], reads[quote.seal_pread_calls:]
    assert len({fd for fd, _, _ in reads}) == 1
    assert sum(count for _, count, _ in seal) == quote.seal_requested_bytes
    assert len(later) <= quote.range_pread_calls
    assert sum(count for _, count, _ in later) <= quote.range_leaf_bytes
    assert [offset for _, _, offset in later] == [
        0, 0, LEAF, LEAF, LEAF, 2 * LEAF, 2 * LEAF, 2 * LEAF,
    ]
    assert ranges == [
        (0, 8), (8, LEAF), (8 + LEAF, LEAF - 48),
        (2 * LEAF - 8, 16), (2 * LEAF + 40, 16), (2 * LEAF + 60, 2),
    ]
    assert ranges[3][0] // LEAF != (sum(ranges[3]) - 1) // LEAF

    fixture.blob.write_bytes(bytes(len(fixture.raw)))
    replacement = fixture.blob.with_suffix(".other")
    replacement.write_bytes(b"replacement")
    replacement.replace(fixture.blob)
    assert type(bundle) is tuple and all(type(frame) is bytes for frame in bundle)
    assert tuple(tuple(word for word, in struct.iter_unpack("<H", frame)) for frame in bundle) == (
        tuple(range(0x3F11, 0x3F19)), tuple(range(0x4011, 0x4019)), (0xBF81,),
    )
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, fixture.binding)
    assert opens == [str(fixture.blob)] and retired == [True]


def test_bf16_slice_cancelled_during_terminal_identity_lookup(bf16_slice, monkeypatch):
    fixture = bf16_slice
    staged, checking_identity, resume, cancelled = Event(), Event(), Event(), Event()
    identity, pread = source_io._checkpoint_identity, os.pread
    reads = []

    def track_pread(fd, count, offset):
        reads.append((count, offset))
        return pread(fd, count, offset)

    def pause_terminal_identity(path):
        if path == fixture.logical and staged.is_set():
            checking_identity.set()
            assert resume.wait(timeout=5)
        return identity(path)

    monkeypatch.setattr(os, "pread", track_pread)
    monkeypatch.setattr(source_io, "_checkpoint_identity", pause_terminal_identity)
    expected_frames = _consume_bf16(fixture.issue(), fixture.binding)
    default_reads = reads.copy()
    reads.clear()
    request = fixture.issue()

    def finish(frames):
        assert frames == expected_frames
        staged.set()
        return "staged result"

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            _consume_bf16, request, fixture.binding, finish=finish, cancelled=cancelled.is_set,
        )
        try:
            assert checking_identity.wait(timeout=5)
            assert not result.done()
            cancelled.set()
        finally:
            resume.set()
        with pytest.raises(source._SourceFileError, match="source operation cancelled"):
            result.result(timeout=5)
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, fixture.binding)
    assert default_reads and reads == default_reads


@pytest.mark.parametrize(("field", "value"), [
    ("revision", "b" * 40), ("config_sha256", bytes(32)), ("plan_sha256", bytes(32)),
    ("shard_name", "other.safetensors"), ("shard_size", 131135), ("shard_sha256", bytes(32)),
    ("inventory", (("left", (3, 8), "BF16"),)),
    ("operation", "projection.other"), ("phase", "prefill"), ("role", "bias"), ("name", "right"),
    ("layout", "BF16-BE-C"), ("layout", "BF16-LE-F"), ("shape", (8, 3)),
    ("first_row", 1), ("first_row", -1), ("first_row", 1 << 128), ("first_row", 2.0),
    ("row_count", True), ("row_count", 0), ("row_count", 2), ("row_count", 1 << 128),
])
def test_bf16_slice_refuses_wrong_binding_and_burns(bf16_slice, monkeypatch, field, value):
    request = bf16_slice.issue()
    binding = bf16_slice.binding
    if field in _Bf16RowSpan.__dataclass_fields__:
        binding = replace(binding, spans=(replace(binding.spans[0], **{field: value}), *binding.spans[1:]))
    else:
        binding = replace(binding, **{field: value})

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened source for wrong binding")

    monkeypatch.setattr(os, "open", unexpected_open)
    with pytest.raises(ValueError, match="binding|inventory|span"):
        _consume_bf16(request, binding)
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, bf16_slice.binding)


def test_bf16_slice_checks_selected_row_full_inventory_and_frame_limit(bf16_slice):
    fixture = bf16_slice
    with pytest.raises(ValueError, match="selected file"):
        fixture.issue(selected=replace(fixture.row, sha256=bytes(32)))
    with pytest.raises(ValueError, match="selected file"):
        fixture.issue(replace(fixture.binding, shard_size=fixture.row.size + 1))

    # The unused on-disk tensor must be verified even if no span selects it.
    pin = replace(fixture.binding, spans=fixture.binding.spans[:1],
                  inventory=fixture.binding.inventory[:2] + (("bias", (3,), "F16"),))
    request = fixture.issue(pin)
    with pytest.raises(ValueError, match="dtype differs"):
        _consume_bf16(request, pin)
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, pin)

    dims = (1, LEAF // 2 + 1)
    span = replace(pin.spans[0], shape=dims, first_row=0)
    too_wide = replace(pin, spans=(span,), inventory=(("left", dims, "BF16"),))
    with pytest.raises(ValueError, match="exceeds one frame"):
        fixture.issue(too_wide)


def test_bf16_slice_refuses_unadmitted_intermediate_symlink(bf16_slice, monkeypatch):
    fixture = bf16_slice
    intermediate = fixture.blob.with_suffix(".alias")
    intermediate.symlink_to(fixture.blob)
    fixture.logical.unlink()
    fixture.logical.symlink_to(intermediate)
    request = _Bf16RowRequest(
        fixture.binding, fixture.row, logical_path=str(fixture.logical),
        logical_identity=source_io._checkpoint_identity(fixture.logical), header_limit=2 * LEAF,
    )

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened source through an unsupported logical link chain")

    monkeypatch.setattr(os, "open", unexpected_open)
    with pytest.raises(ValueError, match="link unsupported"):
        _consume_bf16(request, fixture.binding)


@pytest.mark.parametrize("fault", ["grant", "generation", "stale", "cancel"])
def test_bf16_slice_refuses_before_open(bf16_slice, monkeypatch, fault):
    request = bf16_slice.issue()
    options = {}
    if fault == "grant":
        options["grant"] = replace(request.quote,
                                   append_payload_peak_bytes=request.quote.append_payload_peak_bytes - 1)
    elif fault == "generation":
        options["generation"] = bf16_slice.issue().generation
    elif fault == "stale":
        request.invalidate()
    else:
        options["cancelled"] = lambda: True

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened source for unfunded, stale, or cancelled request")

    monkeypatch.setattr(os, "open", unexpected_open)
    with pytest.raises((ValueError, source._SourceFileError), match="unfunded|generation|cancel"):
        _consume_bf16(request, bf16_slice.binding, **options)
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, bf16_slice.binding)


def test_bf16_slice_rejects_copy_and_concurrent_consume(bf16_slice, monkeypatch):
    request = bf16_slice.issue()
    for clone in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot be copied or serialized"):
            clone(request)
    read = source._AuthenticatedSourceFile.read_verified
    binding = bf16_slice.binding

    with ThreadPoolExecutor(max_workers=1) as executor:
        def race(owner, offset, size, **kwargs):
            if offset == 0:
                future = executor.submit(_consume_bf16, request, binding)
                with pytest.raises(ValueError, match="already spent"):
                    future.result(timeout=5)
                future = executor.submit(
                    request.__init__, binding, bf16_slice.row, **bf16_slice.admission,
                )
                with pytest.raises(ValueError, match="initialization already attempted"):
                    future.result(timeout=5)
            return read(owner, offset, size, **kwargs)

        monkeypatch.setattr(source._AuthenticatedSourceFile, "read_verified", race)
        assert len(_consume_bf16(request, binding)) == 3


@pytest.mark.parametrize("consume_first", [False, True])
def test_bf16_slice_cannot_reinitialize_invalidated_request(bf16_slice, consume_first):
    fixture = bf16_slice
    request = fixture.issue()
    generation, grant = request.generation, request.quote
    if consume_first:
        assert len(_consume_bf16(request, fixture.binding)) == 3
    request.invalidate()
    with pytest.raises(ValueError, match="initialization already attempted"):
        request.__init__(fixture.binding, fixture.row, **fixture.admission)
    assert request.generation is generation
    with pytest.raises(ValueError, match="already spent|generation is stale"):
        request.consume(fixture.binding, generation=generation, grant=grant)


def test_bf16_slice_only_one_initialization_can_claim_request(bf16_slice, monkeypatch):
    fixture = bf16_slice
    request = _Bf16RowRequest.__new__(_Bf16RowRequest)
    snapshot = safetensors._snapshot_row_bundle
    started, proceed = Event(), Event()

    def pause_snapshot(binding):
        started.set()
        assert proceed.wait(timeout=5)
        return snapshot(binding)

    monkeypatch.setattr(safetensors, "_snapshot_row_bundle", pause_snapshot)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(request.__init__, fixture.binding, fixture.row, **fixture.admission)
        try:
            assert started.wait(timeout=5)
            with pytest.raises(ValueError, match="initialization already attempted"):
                request.__init__(fixture.binding, fixture.row, **fixture.admission)
            request.invalidate()
        finally:
            proceed.set()
        first.result(timeout=5)
    with pytest.raises(ValueError, match="generation is stale"):
        _consume_bf16(request, fixture.binding)


@pytest.mark.parametrize("record", ["binding", "span"])
def test_bf16_slice_cannot_rebind_issued_pins_by_reinitializing(bf16_slice, monkeypatch, record):
    fixture = bf16_slice
    request = fixture.issue()
    binding = fixture.binding
    if record == "span":
        span = binding.spans[0]
        span.__init__(span.operation, span.phase, span.role, span.name,
                      span.layout, span.shape, 0, 1)
    else:
        binding.__init__(binding.revision, bytes(32), binding.plan_sha256,
                         binding.shard_name, binding.shard_size, binding.shard_sha256,
                         binding.inventory, binding.spans)

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened source after the issued binding was changed")

    monkeypatch.setattr(os, "open", unexpected_open)
    with pytest.raises(ValueError, match="binding differs"):
        _consume_bf16(request, fixture.binding)


@pytest.mark.parametrize("cancel_after_close", [False, True])
def test_bf16_slice_snapshots_caller_records_and_keeps_cancellation(
        bf16_slice, monkeypatch, cancel_after_close):
    fixture = bf16_slice
    original = replace(fixture.binding, spans=tuple(map(replace, fixture.binding.spans)))
    request = fixture.issue()
    presented = replace(original, spans=tuple(map(replace, original.spans)))
    quote = request.quote
    issued, mutated, retired = [], False, []
    close = source._AuthenticatedSourceFile.close

    def track_close(owner):
        retired.append(close(owner))
        return retired[-1]

    def cancelled():
        nonlocal mutated
        if not mutated:
            mutated = True
            for binding in (fixture.binding, presented):
                span = binding.spans[0]
                span.__init__(span.operation, span.phase, span.role, span.name,
                              span.layout, span.shape, 0, 1)
                binding.__init__("b" * 40, bytes(32), bytes(32), "other.safetensors",
                                 9, bytes(32), binding.inventory, binding.spans)
            row = fixture.row
            row.__init__(str(fixture.blob.with_suffix(".other")), "blob.other",
                         row.size, row.identity, bytes(32))
            quote.__init__(*astuple(replace(quote, append_payload_peak_bytes=0)))
        return cancel_after_close and bool(retired)

    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", track_close)
    if cancel_after_close:
        with pytest.raises(source._SourceFileError, match="source operation cancelled"):
            issued.append(_consume_bf16(request, presented, grant=quote, cancelled=cancelled))
        assert issued == []
    else:
        bundle = _consume_bf16(request, presented, grant=quote, cancelled=cancelled)
        assert bundle == (struct.pack("<8H", *range(0x3F11, 0x3F19)),
                          struct.pack("<8H", *range(0x4011, 0x4019)), b"\x81\xbf")
    assert mutated and retired == [True]
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, original)


def test_bf16_slice_inspection_quote_cannot_lower_required_grant(bf16_slice, monkeypatch):
    request = bf16_slice.issue()
    quote = request.quote
    required = quote.append_payload_peak_bytes
    quote.__init__(*astuple(replace(quote, append_payload_peak_bytes=0)))
    assert request.quote.append_payload_peak_bytes == required == 131202

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened source with an underfunded retained-byte grant")

    monkeypatch.setattr(os, "open", unexpected_open)
    with pytest.raises(ValueError, match="unfunded"):
        _consume_bf16(request, bf16_slice.binding, grant=quote)


@pytest.mark.parametrize(("fault", "message", "frame_count"), [
    ("mutation", "leaf SHA-256 mismatch", 2),
    ("replacement", "identity changed", 3),
    ("retarget", "logical BF16 row shard identity changed", 3),
    ("relink", "logical BF16 row shard identity changed", 3),
    ("second_frame", "source leaf short", 2),
    ("close_false", "unconfirmed Safetensors descriptor retirement", 3),
    ("close_error", "injected close failure", 3),
    ("late_stale", "generation is stale", 3),
    ("late_cancel", "source operation cancelled", 3),
])
def test_bf16_slice_withholds_entire_bundle_on_fault(
        bf16_slice, monkeypatch, fault, message, frame_count):
    fixture = bf16_slice
    request = fixture.issue()
    read, close = source._AuthenticatedSourceFile.read_verified, source._AuthenticatedSourceFile.close
    pread, close_fd = os.pread, os.close
    identity = source_io._checkpoint_identity
    frames, closes, published = [], [], []
    cancelled = False

    def change_during_read(owner, offset, size, **kwargs):
        if offset >= fixture.data_start:
            frames.append(offset)
        if len(frames) == 2:
            if fault == "mutation":
                with fixture.blob.open("r+b") as handle:
                    handle.seek(offset)
                    handle.write(b"\x00")
            elif fault in {"replacement", "retarget", "relink"}:
                other = fixture.blob.with_suffix(".other")
                other.write_bytes(fixture.raw)
                if fault == "replacement":
                    other.replace(fixture.blob)
                else:
                    fixture.logical.unlink()
                    fixture.logical.symlink_to(other if fault == "retarget" else fixture.blob)
        return read(owner, offset, size, **kwargs)

    def read_leaf(fd, count, offset):
        return b"" if fault == "second_frame" and len(frames) == 2 else pread(fd, count, offset)

    def retire_fd(fd):
        close_fd(fd)
        if fault == "close_error":
            raise OSError("injected close failure")

    def retire(owner):
        closes.append(owner)
        assert close(owner) is True
        return fault != "close_false"

    def observe_logical(path):
        nonlocal cancelled
        observed = identity(path)
        if closes and fault == "late_stale":
            request.invalidate()
        if closes and fault == "late_cancel":
            cancelled = True
        return observed

    monkeypatch.setattr(source._AuthenticatedSourceFile, "read_verified", change_during_read)
    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", retire)
    monkeypatch.setattr(os, "pread", read_leaf)
    monkeypatch.setattr(os, "close", retire_fd)
    monkeypatch.setattr(source_io, "_checkpoint_identity", observe_logical)
    with pytest.raises((ValueError, RuntimeError, OSError), match=message):
        published.append(_consume_bf16(request, fixture.binding, cancelled=lambda: cancelled))
    assert not published and len(frames) == frame_count and len(closes) == 1
    with pytest.raises(ValueError, match="already spent"):
        _consume_bf16(request, fixture.binding)
    assert len(closes) == 1


def test_maximum_header_does_not_overlap_prefix():
    class Prefix(bytearray):
        pass

    limit = source_io._DECODER_HEADER_BYTES
    prefix_ref = None

    def read_range(_name, _entry, offset, count):
        nonlocal prefix_ref
        if offset == 0:
            assert count == 8
            prefix = Prefix(limit.to_bytes(count, "little"))
            prefix_ref = weakref.ref(prefix)
            return prefix
        assert (offset, count) == (8, limit)
        assert prefix_ref is not None and prefix_ref() is None
        header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        return header.ljust(limit)

    # Max-size header, generated in memory; no 4 GiB shard allocation or I/O.
    specs = checkpoint_shards.parse_shards(
        [("generated.safetensors", 8 + limit + 4)], file_size=int, read_range=read_range,
        read_index=None, parse_json=lambda raw, *_: json.loads(raw),
        validate_shape=lambda name, shape: name == "x" and shape == [1],
        tensor_count=1, max_rank=1, header_limit=limit, metadata_limit=limit, fail=ValueError,
    )
    assert specs["x"] == ("generated.safetensors", (1,), "F32", 8 + limit, 4)
    file_limit = source_io._DECODER_SOURCE_BYTES
    leaf_table = (file_limit // LEAF) * 32
    bound = _import_bound(file_limit, 1, limit)
    assert bound.bridge_payload_peak_bytes == leaf_table + 2 * limit
    assert bound.append_payload_peak_bytes == leaf_table + 2 * LEAF


class Builder:
    def __init__(self, fault):
        self.fault = fault
        self.frames = []
        self.cancelled = False
        self.sealed = False

    def append(self, name, dtype, offset, data):
        self.frames.append((name, dtype, offset, len(data), hashlib.sha256(data).digest()))
        if len(self.frames) == 1 and self.fault:
            self.fault()

    def cancel(self):
        self.cancelled = True

    def finish(self, quote):
        self.sealed = True
        return quote


def _fixture(tmp_path, *, gap=0):
    # A local HF lock name can differ from the resolved blob basename.
    path = tmp_path.resolve() / "blob"
    header = json.dumps({
        "__metadata__": {"padding": " " * LEAF},
        "z": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        "a": {"dtype": "BF16", "shape": [1, LEAF // 2 + 1],
              "data_offsets": [4 + gap, LEAF + 6 + gap]},
    }).encode()
    payload = b"\x00\x00\x80\x3f" + bytes(gap) + b"\x80\x3f" * (LEAF // 2 + 1)
    contents = len(header).to_bytes(8, "little") + header + payload
    path.write_bytes(contents)
    row = source._SelectedFile(str(path), path.name, len(contents),
                               source_io._stat_identity(path.stat()),
                               hashlib.sha256(contents).digest())
    inventory = {"z": ((1,), "F32"), "a": ((1, LEAF // 2 + 1), "BF16")}
    return path, row, inventory


def _import(row, inventory, builder, *, cancelled=None):
    return _append_sealed_shard("weights.safetensors", row, inventory, file_limit=4 * LEAF,
                                header_limit=2 * LEAF, make_builder=builder,
                                finish=lambda sink, price: sink.finish(price),
                                 cancelled=cancelled)


def test_metadata_authentication_reads_no_tensor_ranges_and_retires(tmp_path, monkeypatch):
    path, row, inventory = _fixture(tmp_path)
    header_end = 8 + int.from_bytes(path.read_bytes()[:8], "little")
    read = source._AuthenticatedSourceFile.read_verified
    close = source._AuthenticatedSourceFile.close
    ranges, retired = [], []

    def header_only(owner, offset, size, **kwargs):
        assert offset + size <= header_end
        ranges.append(offset)
        return read(owner, offset, size, **kwargs)

    def track_close(owner):
        retired.append(close(owner))
        return retired[-1]

    monkeypatch.setattr(source._AuthenticatedSourceFile, "read_verified", header_only)
    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", track_close)
    limits = dict(file_limit=4 * LEAF, header_limit=2 * LEAF)
    result = _verify_shard_metadata("weights.safetensors", row, inventory, **limits)
    assert ranges == [0, 8, 8 + LEAF] and retired == [True]
    assert result.append_payload_peak_bytes == 0
    assert result.hash_input_bytes < _import_bound(row.size, 2, 2 * LEAF).hash_input_bytes

    with pytest.raises(ValueError, match="dtype"):
        _verify_shard_metadata("weights.safetensors", row,
                               {**inventory, "a": (inventory["a"][0], "F16")}, **limits)
    with pytest.raises(RuntimeError, match="whole SHA-256 mismatch"):
        _verify_shard_metadata("weights.safetensors", replace(row, sha256=bytes(32)),
                               inventory, **limits)
    assert retired == [True, True, True]


def _attestation_pins(path):
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    return dict(header_size=size, header_sha256=hashlib.sha256(raw[8:8 + size]).digest(),
                tensor_count=2, file_limit=4 * LEAF)


def test_header_attestation_only_returns_authenticated_storage_metadata(tmp_path, monkeypatch):
    path, row, inventory = _fixture(tmp_path)
    pins = _attestation_pins(path)
    read = source._AuthenticatedSourceFile.read_verified
    close = source._AuthenticatedSourceFile.close
    accesses, retired = [], []

    def header_only(owner, offset, count, **kwargs):
        assert offset + count <= 8 + pins["header_size"]
        accesses.append((owner, offset, count))
        return read(owner, offset, count, **kwargs)

    def track_close(owner):
        retired.append((owner, close(owner)))
        return retired[-1][1]

    monkeypatch.setattr(source._AuthenticatedSourceFile, "read_verified", header_only)
    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", track_close)
    result = _attest_shard_header("model.safetensors", row, **pins)
    assert result == tuple((name, *inventory[name]) for name in sorted(inventory))
    assert [offset for _, offset, _ in accesses] == [0, 8, 8 + LEAF]
    assert retired == [(accesses[0][0], True)]
    assert all(owner is retired[0][0] for owner, _, _ in accesses)
    quote = _header_attestation_bound(row.size, 2, pins["header_size"])
    metadata = _import_bound(row.size, 2, pins["header_size"], metadata_only=True)
    assert quote == replace(metadata, hash_input_bytes=metadata.hash_input_bytes + pins["header_size"])
    assert quote.range_calls == len(accesses) and quote.append_payload_peak_bytes == 0


@pytest.mark.parametrize(("fault", "message"), [
    ("publisher", "whole SHA-256 mismatch"),
    ("header", "header extent or SHA-256"),
    ("extent", "header exceeds its byte limit"),
    ("cardinality", "source tensor cardinality differs"),
    ("ranges", "overlapping or gapped tensor ranges"),
    ("mutation", "leaf SHA-256 mismatch"),
    ("truncation", "pinned source identity or size changed"),
    ("replacement", "source identity changed before import completion"),
    ("retirement", "unconfirmed Safetensors descriptor retirement"),
    ("cancellation", "source operation cancelled"),
])
def test_header_attestation_withholds_result_on_fault(tmp_path, monkeypatch, fault, message):
    path, row, _ = _fixture(tmp_path, gap=int(fault == "ranges"))
    pins = _attestation_pins(path)
    close = source._AuthenticatedSourceFile.close
    retired = []

    def track_close(owner):
        retired.append(close(owner))
        return retired[-1] and fault != "retirement"

    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", track_close)
    if fault == "publisher":
        row = replace(row, sha256=bytes(32))
    elif fault == "header":
        pins["header_sha256"] = bytes(32)
    elif fault == "extent":
        pins["header_size"] -= 1
    elif fault == "cardinality":
        pins["tensor_count"] += 1
    elif fault in {"mutation", "truncation", "replacement"}:
        seal = source._AuthenticatedSourceFile.seal

        def mutate_after_seal(owner, **kwargs):
            seal(owner, **kwargs)
            if fault == "replacement":
                path.rename(path.with_suffix(".old"))
                path.write_bytes(b"replacement")
            else:
                with path.open("r+b") as writer:
                    if fault == "mutation":
                        writer.seek(8)
                        writer.write(b" ")
                    else:
                        writer.truncate(row.size - 1)

        monkeypatch.setattr(source._AuthenticatedSourceFile, "seal", mutate_after_seal)
    elif fault == "cancellation":
        pins["cancelled"] = lambda: bool(retired)
    with pytest.raises((ValueError, RuntimeError), match=message):
        _attest_shard_header("model.safetensors", row, **pins)
    assert retired == [True]


@pytest.fixture
def generated_hub_lock(tmp_path):
    path, row, inventory = _fixture(tmp_path)
    model = Model("fixture/generated", revision="a" * 40, local_files_only=True)
    cache = tmp_path.resolve() / "models--fixture--generated"
    root = cache / "snapshots" / model.revision
    root.mkdir(parents=True)
    blobs = cache / "blobs"
    blobs.mkdir()
    blob = blobs / row.sha256.hex()
    path.rename(blob)
    logical = root / "model.safetensors"
    logical.symlink_to(f"../../blobs/{blob.name}")
    config = root / "config.json"
    config.write_bytes(b'{"model_type":"qwen2"}')
    tokenizer = root / "tokenizer.json"
    tokenizer.write_bytes(b'{"generated":true}')
    checkpoint, lock_digest, _ = model_loader._source_lock(root, model)
    pins = dict(checkpoint=checkpoint, source_lock=lock_digest,
                config=hashlib.sha256(config.read_bytes()).hexdigest(),
                tokenizer=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    return root, logical, blob, model, pins, inventory


def test_generated_exact_lock_to_authenticated_frames(generated_hub_lock, monkeypatch):
    root, logical, blob, model, pins, inventory = generated_hub_lock
    open_path = type(root).open
    open_fd = os.open

    def metadata_only(path, *args, **kwargs):
        assert path not in (logical, blob), "weight opened outside the retained descriptor"
        return open_path(path, *args, **kwargs)

    def metadata_fd_only(path, *args, **kwargs):
        assert path not in (logical, blob), "weight opened during metadata lock selection"
        return open_fd(path, *args, **kwargs)

    monkeypatch.setattr(type(root), "open", metadata_only)
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "open", metadata_fd_only)
        selection = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    assert selection.shard_name == logical.name and selection.blob.path == str(blob)
    assert selection.config == b'{"model_type":"qwen2"}'
    assert selection.snapshot_pins == pins

    sink = Builder(None)

    def finish(owner, price):
        selection.recheck()
        return owner.finish(price)

    _append_sealed_shard(selection.shard_name, selection.blob, inventory,
                         file_limit=4 * LEAF, header_limit=2 * LEAF,
                         make_builder=lambda: sink, finish=finish, cancelled=lambda: False)
    assert sink.sealed and not sink.cancelled and len(sink.frames) == 3


def test_generated_exact_lock_to_authenticated_metadata(generated_hub_lock, monkeypatch):
    root, _, blob, model, pins, inventory = generated_hub_lock
    seal = source._AuthenticatedSourceFile.seal
    sealed = []

    def track_seal(owner, **kwargs):
        assert owner._row.path == str(blob)
        sealed.append(owner)
        return seal(owner, **kwargs)

    monkeypatch.setattr(source._AuthenticatedSourceFile, "seal", track_seal)
    wrong_revision = Model(model.source, revision="b" * 40, local_files_only=True)
    with pytest.raises(ValueError, match="invalid offline"):
        _select_lock(root, wrong_revision, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    assert not sealed
    lock = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    quote = _verify_shard_metadata(lock.shard_name, lock.blob, inventory, file_limit=4 * LEAF,
                                   header_limit=2 * LEAF)
    lock.recheck()
    assert len(sealed) == 1
    assert quote.append_payload_peak_bytes == 0


@pytest.mark.parametrize("fault", [
    None, "manifest", "inventory", "rotary", "totals", "trailing", "overflow",
    "terminal", "ack_then_fail", "lock_budget", "metadata_budget", "late_retirement", "blob",
    "valid_cache_metadata", "config_fifo", "resolver_fifo", "tokenizer_fifo", "wrong_earlier_gate",
])
def test_supervised_metadata_packet(generated_hub_lock, tmp_path, monkeypatch, fault):
    fixture = Path(__file__).resolve().parents[1] / "crates/pllm-compiler/tests/fixtures/fss_decoder"
    python_source = fixture.parents[4] / "python"
    monkeypatch.syspath_prepend(str(fixture))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(python_source), str(fixture))))
    import supervised_quote as join
    from metadata_quote import LOCK_PRICE, MetadataContract, canonical

    root, _, blob, model, _, _ = generated_hub_lock
    fifo_member = {
        "config_fifo": "config.json",
        "resolver_fifo": ".pllm-model.json",
        "tokenizer_fifo": "tokenizer.json",
    }.get(fault)
    if fifo_member and not (hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK")):
        pytest.skip("requires nonblocking FIFO support")
    if fault in {"valid_cache_metadata", "resolver_fifo"}:
        (root / ".pllm-model.json").write_text(json.dumps({
            "schema": 1, "repo_id": model.source, "revision": model.revision,
            "commit": model.revision, "files": [],
        }), encoding="utf-8")
    if fault in {"valid_cache_metadata", "tokenizer_fifo"}:
        for name in ("config.json", "tokenizer.json"):
            logical = root / name
            target = blob.parent / hashlib.sha256(logical.read_bytes()).hexdigest()
            logical.rename(target)
            logical.symlink_to(f"../../blobs/{target.name}")
    # Pins are frozen independently of the selected files and child output.
    pins = {
        "checkpoint": "fe8f2df1f404d3d6f109f02012312f575dc2b010953b2e0ecdaabb4866fefe9f",
        "source_lock": "2d043f14bd3e7936cab6dc4b12300433c950e261cf0df0de8712cef716c7c0d6",
        "config": "3ea011c96fbc6ca4f0bd3efa020370e6fd34dda1c1dfd67c39c9fb559aa07d20",
        "tokenizer": "540151cbc170b0654c5162f4742c2073679348782e909fbe3f97e1509f5b2a39",
    }
    tensors = {"a": [[1, LEAF // 2 + 1], "output_input", "BF16"], "z": [[1], "features", "F32"]}
    rotary = {"fixture.rope": "a" * 64}
    totals = dict(source_disk_bytes=1024, ingestion_peak_bound=2048,
                  compile_prepare_peak_bound=4096, scan_allocation_cap=8192, work_limit=1 << 38)
    manifest = canonical(dict(pins=pins, shard_bytes=2 * LEAF + 181, tensors=tensors,
                              rotary_sha256=rotary))
    manifest_pin = "73a1a7e6fa34d1c48d610f48ca81183c58011dc2c52be4729fa6716f946c81f2"
    contract = MetadataContract.bind(manifest, manifest_pin=manifest_pin, pins=pins,
                                     expected_native_totals=totals, native_metadata_peak=32 << 20)
    assert contract.shard_bytes == blob.stat().st_size
    observed = {
        "schema": "pllm.fss.metadata-ack.v1", "manifest_sha256": manifest_pin,
        "inventory_sha256": hashlib.sha256(canonical(tensors)).hexdigest(),
        "rotary_sha256": hashlib.sha256(canonical(rotary)).hexdigest(), "totals": dict(totals),
    }
    if fault in {"manifest", "inventory", "rotary"}:
        observed[f"{fault}_sha256"] = "0" * 64
    if fault == "totals":
        observed["totals"]["scan_allocation_cap"] -= 1
    ack = canonical(observed)
    if fault == "trailing":
        ack += b"\n"
    if fault == "overflow":
        ack += b" " * 4096
    terminal = b"wrong" if fault == "terminal" else ack
    if fault == "blob":
        raw = blob.read_bytes()
        blob.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    native_stub = """
import hashlib, os, sys, time
from pathlib import Path
from supervised_quote import _await_input, _write_input
ack, terminal, status, memory, disk, device, pin, packet, remaining = sys.argv[1:]
packet = Path(packet)
_await_input(packet, time.monotonic() + float(remaining))
raw = packet.read_bytes()
size = int.from_bytes(raw[:4], 'little')
assert hashlib.sha256(raw[4:4 + size]).hexdigest() == pin
assert os.environ["PLLM_FSS_QUOTE_METADATA_ONLY"] == "1"
assert not packet.with_name('reader.json').exists()
if hashlib.sha256(raw[4 + size:]).hexdigest() != os.environ["PLLM_FSS_QUOTE_PHYSICAL_MANIFEST"]:
    sys.exit(48)
_write_input(packet.with_name('quote.ack'), bytes.fromhex(ack))
sys.stdout.buffer.write(bytes.fromhex(terminal))
sys.exit(int(status))
"""
    domain = _install_registry_domain(monkeypatch)
    monkeypatch.setattr(benchmark_memory, "host_memory", lambda: SimpleNamespace(
        available=8 << 30, total=16 << 30, reserve=1 << 30, pressure="normal"))
    monkeypatch.setattr(ledger, "_linux_memory_headroom", lambda: None)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(
        total=16 << 30, free=8 << 30))
    owners = dict(ledger._capacity._owners), dict(ledger._disk_capacity._owners)
    scratch = tmp_path / "supervised"
    scratch.mkdir()
    children, published, lookup = [], [], []
    select, launch, write = join._select_lock, join.ExecutionResourceScope.launch, join._write_input

    def track_launch(scope, *args, **kwargs):
        child = launch(scope, *args, **kwargs)
        children.append(child)
        return child

    def track_lookup(*args, **kwargs):
        lookup.append(True)
        assert len(children) == 2 and domain["_CONTROLLED_ENTRY"].scope.thread.is_alive()
        assert contract.price.memory_bytes in ledger._capacity._owners.values()
        assert dict(ledger._disk_capacity._owners) != owners[1]
        return select(*args, **kwargs)

    def track_write(path, *parts):
        published.append(path.name)
        if fault == "wrong_earlier_gate" and path.name == "quote.packet":
            parts = (*parts, b" ")
        write(path, *parts)

    fifo_descriptors, cache_opens = [], []
    if fifo_member:
        logical = root / fifo_member
        target = logical.resolve(strict=True)
        open_fd, open_path = os.open, Path.open

        def swap_at_open(path, flags, *args, **kwargs):
            if path != logical:
                return open_fd(path, flags, *args, **kwargs)
            assert flags & os.O_NONBLOCK  # Fail before creating a FIFO on regression.
            assert len(children) == 2 and all(child.returncode is None for child in children)
            assert domain["_CONTROLLED_ENTRY"].scope.thread.is_alive()
            assert dict(ledger._capacity._owners) != owners[0]
            assert dict(ledger._disk_capacity._owners) != owners[1]
            target.rename(target.with_name("original-" + target.name))
            os.mkfifo(target)
            fd = open_fd(path, flags, *args, **kwargs)
            fifo_descriptors.append(fd)
            return fd

        def refuse_blocking_path_open(path, *args, **kwargs):
            assert path != logical, "exact lock attempted a blocking metadata open"
            return open_path(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", swap_at_open)
        monkeypatch.setattr(Path, "open", refuse_blocking_path_open)
    elif fault == "valid_cache_metadata":
        open_fd = os.open

        def track_cache_open(path, flags, *args, **kwargs):
            if isinstance(path, Path) and path.parent == root:
                assert flags & os.O_NONBLOCK
                cache_opens.append(path.name)
            return open_fd(path, flags, *args, **kwargs)

        monkeypatch.setattr(os, "open", track_cache_open)

    monkeypatch.setattr(join.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(join, "_select_lock", track_lookup)
    monkeypatch.setattr(join, "_write_input", track_write)
    if fault == "late_retirement":
        join_monitor = join.ExecutionResourceScope._join_monitor

        def veto_after_retirement(scope):
            assert all(child.returncode == 0 for child in children)
            assert not list(scratch.iterdir())
            assert dict(ledger._capacity._owners) == owners[0]
            assert dict(ledger._disk_capacity._owners) == owners[1]
            join_monitor(scope)
            raise RuntimeError("late metadata publication veto")

        monkeypatch.setattr(join.ExecutionResourceScope, "_join_monitor", veto_after_retirement)

    if fault in {None, "valid_cache_metadata"}:
        remove_scratch = shutil.rmtree

        def inspect_scratch(path, *args, **kwargs):
            assert {child.name for child in path.iterdir()} == {
                "quote.packet", "quote.ack", "reader.json",
            }
            return remove_scratch(path, *args, **kwargs)

        monkeypatch.setattr(join.shutil, "rmtree", inspect_scratch)

    options = dict(
        lock_grant=replace(LOCK_PRICE, read_bytes=LOCK_PRICE.read_bytes - 1)
        if fault == "lock_budget" else LOCK_PRICE,
        metadata_grant=replace(contract.price, hash_bytes=contract.price.hash_bytes - 1)
        if fault == "metadata_budget" else contract.price,
        reader=(sys.executable, "-sB", str(fixture / "supervised_quote.py")),
        quote=(sys.executable, "-sB", "-c", native_stub, ack.hex(), terminal.hex(),
               "51" if fault == "ack_then_fail" else "0"),
        directory=scratch, snapshot=observation, timeout=15,
    )
    result = []

    def run():
        result.append(join.supervise_generated_metadata(root, model, contract, **options))

    started = time.monotonic()
    if fault in {None, "valid_cache_metadata"}:
        run()
        assert result[0] == dict(execution_admitted=False, tensors=2, rotary_tables=1,
                                 lock_read_bytes=LOCK_PRICE.read_bytes,
                                 lock_hash_bytes=LOCK_PRICE.hash_bytes,
                                 lock_directory_entries=LOCK_PRICE.directory_entries,
                                 hash_bytes=contract.price.hash_bytes,
                                 pread_bytes=contract.price.pread_bytes,
                                 pread_calls=contract.price.pread_calls,
                                 memory_bytes=contract.price.memory_bytes,
                                 disk_bytes=contract.price.disk_bytes, **totals)
    else:
        reason = {
            "lock_budget": "exact-lock read_bytes unfunded",
            "metadata_budget": "metadata hash_bytes unfunded",
            "terminal": "metadata terminal differs",
            "ack_then_fail": "native metadata preflight refused",
            "wrong_earlier_gate": "native metadata acknowledgement missing",
            "blob": "metadata reader failed",
            "late_retirement": "late metadata publication veto",
            "config_fifo": "source changed before reading",
            "resolver_fifo": r"invalid \.pllm-model\.json",
            "tokenizer_fifo": "source changed while hashing",
        }.get(fault, "metadata acknowledgement differs")
        with pytest.raises((ValueError, RuntimeError), match=reason):
            run()
        assert result == []
    if fifo_member:
        assert time.monotonic() - started < options["timeout"]
        fd, = fifo_descriptors
        with pytest.raises(OSError):
            os.fstat(fd)
    if fault == "valid_cache_metadata":
        assert cache_opens == [".pllm-model.json", "config.json", "tokenizer.json"]
    if fault in {"lock_budget", "metadata_budget"}:
        assert not lookup and not children and not published
    else:
        assert lookup == [True] and all(child.returncode is not None for child in children)
        if fifo_member:
            expected = []
        elif fault in {None, "valid_cache_metadata", "terminal", "late_retirement", "blob"}:
            expected = ["quote.packet", "reader.json"]
        else:
            expected = ["quote.packet"]
        assert published == expected
    assert list(scratch.iterdir()) == []
    assert dict(ledger._capacity._owners) == owners[0]
    assert dict(ledger._disk_capacity._owners) == owners[1]
    assert domain["_CONTROLLED_ENTRY"] is None
    if fault == "wrong_earlier_gate":
        from run_metadata_quote import require_gate

        require_gate("manifest", children[0].returncode)
        with pytest.raises(AssertionError, match="orientation: expected native exit 55, got 48"):
            require_gate("orientation", children[0].returncode)


@pytest.fixture
def spool_type(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "crates/pllm-compiler/tests/fixtures/fss_decoder"))
    from qualification_frames import WeightSpool

    return WeightSpool


@pytest.mark.parametrize("fault", [
    None, "disk", "reader_digest", "dtype", "offset", "length", "truncated", "trailing",
    "payload", "cancel",
])
def test_exact_lock_weight_spool(generated_hub_lock, spool_type, fault):
    root, _, _, model, pins, inventory = generated_hub_lock
    selected = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    quote = spool_type.quote(inventory)
    reader = quote.reader_quote(file_bytes=selected.blob.size, header_limit=2 * LEAF)
    assert reader.append_payload_peak_bytes == 2 * LEAF + 3 * 32
    assert reader.hash_input_bytes >= selected.blob.size
    assert quote.frames == 3 and quote.disk_bytes == LEAF + 6 + 3 * 17 + 4
    sink = io.BytesIO()
    row = selected.blob
    if fault == "reader_digest":
        row = replace(row, sha256=bytes(32))

    def ingest():
        return quote.ingest(selected.shard_name, row, sink, header_limit=2 * LEAF,
                            funded_disk_bytes=quote.disk_bytes - (fault == "disk"))

    if fault in {"disk", "reader_digest"}:
        with pytest.raises((ValueError, source._SourceFileError), match="unfunded|SHA-256"):
            ingest()
        assert not sink.getvalue()
        return

    digest = ingest()
    selected.recheck()
    raw = bytearray(sink.getvalue())
    assert len(raw) == quote.disk_bytes
    header_field = {"dtype": 4, "offset": 5, "length": 13}
    if fault in header_field:
        # Corrupt a continuation frame, after an otherwise valid append.
        raw[17 + LEAF + header_field[fault]] ^= 1
    elif fault == "truncated":
        del raw[-5:]
    elif fault == "trailing":
        raw.extend(b"x")
    elif fault == "payload":
        raw[17] ^= 1

    builder = Builder(None)

    def consume():
        quote.consume(io.BytesIO(raw), builder.append, expected_digest=digest,
                      cancelled=lambda: fault == "cancel" and len(builder.frames) == 1)
        builder.finish(quote)

    if fault is None:
        consume()
        assert builder.sealed
        assert [(name, dtype, offset, size) for name, dtype, offset, size, _ in builder.frames] == [
            ("a", "BF16", 0, LEAF), ("a", "BF16", LEAF // 2, 2), ("z", "F32", 0, 4),
        ]
    else:
        with pytest.raises((ValueError, RuntimeError), match="frame|terminal|digest|cancel"):
            consume()
        assert builder.frames and not builder.sealed


def test_weight_spool_quotes_decoder_extents_without_payload(spool_type):
    # Synthetic inventory spans more than u32 cumulative wire bytes.
    limit = source_io._DECODER_SOURCE_BYTES
    quote = spool_type.quote({"weight": ((limit // 2,), "BF16")})
    assert quote.frames == limit // LEAF and quote.disk_bytes > 1 << 32
    with pytest.raises(ValueError, match="payload"):
        spool_type.quote({"weight": ((limit // 2 + 1,), "BF16")})


@pytest.mark.parametrize("fault", [
    "config", "tokenizer", "lock", "checkpoint", "etag", "sha1", "escape", "cancel",
])
def test_generated_exact_lock_refuses(generated_hub_lock, fault):
    root, logical, blob, model, pins, _ = generated_hub_lock
    if fault in ("config", "tokenizer"):
        (root / f"{fault}.json").write_bytes(b'{"changed":true}')
    elif fault in ("lock", "checkpoint"):
        pins["source_lock" if fault == "lock" else fault] = "b" * 64
    elif fault in ("etag", "sha1", "escape"):
        renamed = (root / blob.name if fault == "escape"
                   else blob.with_name("b" * (40 if fault == "sha1" else 64)))
        blob.rename(renamed)
        logical.unlink()
        logical.symlink_to(renamed)
    error = {
        "cancel": source._SourceFileError,
        "escape": model_loader.ModelLoadError,
    }.get(fault, ValueError)
    with pytest.raises(error):
        _select_lock(root, model, pins, source_limit=4 * LEAF,
                     cancelled=lambda: fault == "cancel")


def test_exact_lock_etag_does_not_attest_blob_contents(generated_hub_lock):
    root, _, blob, model, pins, inventory = generated_hub_lock
    contents = blob.read_bytes()
    blob.write_bytes(contents[:-1] + b"\x00")
    selection = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)

    def unexpected_builder():
        pytest.fail("modified blob reached native builder")

    with pytest.raises(source._SourceFileError, match="whole SHA-256 mismatch"):
        _import(selection.blob, inventory, unexpected_builder)


@pytest.mark.parametrize("name", [
    "extra.txt", "extra.model", "extra.tiktoken", "vocab.fixture",
    "merges.txt", "vocab.json", "generation_config.json", "extra.json",
    "extra.safetensors", "extra.safetensors.index.json",
])
def test_exact_lock_rejects_added_canonical_member(generated_hub_lock, name, monkeypatch):
    root, _, _, model, pins, _ = generated_hub_lock
    extra = root / name
    extra.write_bytes(b"{}")
    checkpoint, lock, _ = model_loader._source_lock(root, model)
    assert checkpoint != pins["checkpoint"] and lock != pins["source_lock"]

    if name in {"extra.txt", "extra.model", "extra.tiktoken", "vocab.fixture"}:
        identity = source_io._checkpoint_identity

        def admitted_identity(path):
            assert path != extra, "unsupported entry probed before refusing membership"
            return identity(path)

        monkeypatch.setattr(source_io, "_checkpoint_identity", admitted_identity)
    with pytest.raises(ValueError, match="unsupported source file|qualification lock|unindexed"):
        _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)


@pytest.mark.parametrize("name", ["extra.txt", "vocab.fixture", "merges.txt"])
def test_exact_lock_retires_reader_and_draft_on_late_member(
        generated_hub_lock, name, monkeypatch):
    root, _, _, model, pins, inventory = generated_hub_lock
    selection = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    extra = root / name
    sink = Builder(lambda: extra.write_bytes(b"{}"))
    close = source._AuthenticatedSourceFile.close
    retired = []

    def record_close(owner):
        retired.append(close(owner))
        return retired[-1]

    monkeypatch.setattr(source._AuthenticatedSourceFile, "close", record_close)

    def finish(owner, price):
        assert retired == [True]
        selection.recheck()
        return owner.finish(price)

    with pytest.raises(source_io.DelegatedSourceError, match="changed"):
        _append_sealed_shard(selection.shard_name, selection.blob, inventory,
                             file_limit=4 * LEAF, header_limit=2 * LEAF,
                             make_builder=lambda: sink, finish=finish, cancelled=lambda: False)
    assert retired == [True] and sink.frames and sink.cancelled and not sink.sealed


def test_exact_lock_ignores_nonmember_administrative_entries(generated_hub_lock):
    root, _, _, model, pins, _ = generated_hub_lock
    (root / "README.md").write_bytes(b"generated documentation")
    selection = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)
    (root / ".gitattributes").write_bytes(b"generated attributes")
    selection.recheck()
    assert selection.snapshot_pins == pins


def test_exact_lock_rechecks_logical_binding_before_finish(generated_hub_lock):
    root, logical, blob, model, pins, inventory = generated_hub_lock
    selection = _select_lock(root, model, pins, source_limit=4 * LEAF, cancelled=lambda: False)

    def change_link():
        logical.unlink()
        logical.symlink_to(blob)  # Same target and data, different logical entry.

    def finish(owner, price):
        selection.recheck()
        return owner.finish(price)

    sink = Builder(change_link)
    with pytest.raises(source_io.DelegatedSourceError, match="changed"):
        _append_sealed_shard(selection.shard_name, selection.blob, inventory,
                             file_limit=4 * LEAF, header_limit=2 * LEAF,
                             make_builder=lambda: sink, finish=finish, cancelled=lambda: False)
    assert sink.cancelled and not sink.sealed


def test_verified_order_frames_and_pass_bounds(tmp_path, monkeypatch):
    _, row, inventory = _fixture(tmp_path)
    pread = os.pread
    open_file = os.open
    opens = []
    reads = []

    def track_open(path, *args, **kwargs):
        opens.append(path)
        return open_file(path, *args, **kwargs)

    def track(fd, count, offset):
        reads.append((fd, count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", track)
    monkeypatch.setattr(os, "open", track_open)
    sink = Builder(None)
    price = _import(row, inventory, lambda: sink)
    assert sink.sealed and not sink.cancelled
    assert sink.frames == [
        ("a", "BF16", 0, LEAF, hashlib.sha256(b"\x80\x3f" * (LEAF // 2)).digest()),
        ("a", "BF16", LEAF // 2, 2, hashlib.sha256(b"\x80\x3f").digest()),
        ("z", "F32", 0, 4, hashlib.sha256(b"\x00\x00\x80\x3f").digest()),
    ]
    assert opens == [row.path] and len({fd for fd, _, _ in reads}) == 1
    seal, later = reads[:price.seal_pread_calls], reads[price.seal_pread_calls:]
    assert [(count, offset) for _, count, offset in seal] == [
        (min(LEAF, row.size - offset), offset) for offset in range(0, row.size, LEAF)
    ] + [(1, row.size)]
    assert sum(count for _, count, _ in seal) == price.seal_requested_bytes == row.size + 1
    assert len(later) <= price.range_pread_calls == 2 * price.range_calls
    assert all(count <= LEAF for _, count, _ in later)
    leaf_bytes = sum(count for _, count, _ in later)
    assert 0 < leaf_bytes <= price.range_leaf_bytes
    assert price.hash_input_bytes == 2 * row.size + price.range_leaf_bytes
    assert price.bridge_payload_peak_bytes == 32 * 3 + 4 * LEAF


@pytest.mark.parametrize("fault", ["digest", "shape", "dtype", "gap", "replacement"])
def test_rejects_before_builder(tmp_path, fault):
    path, row, inventory = _fixture(tmp_path, gap=int(fault == "gap"))
    if fault == "digest":
        row = replace(row, sha256=b"\0" * 32)
    elif fault == "shape":
        inventory["a"] = ((LEAF // 2 + 1, 1), "BF16")
    elif fault == "dtype":
        inventory["a"] = (inventory["a"][0], "F16")
    elif fault == "replacement":
        other = path.with_suffix(".replacement")
        other.write_bytes(path.read_bytes())
        other.replace(path)
    with pytest.raises((ValueError, source._SourceFileError)):
        _import(row, inventory, lambda: pytest.fail("created a builder after refusal"))


@pytest.mark.parametrize("fault", ["replacement", "mutation", "truncation", "append", "cancel"])
def test_late_failure_cancels_staged_builder_without_seal(tmp_path, fault):
    path, row, inventory = _fixture(tmp_path)
    cancelled = False

    def fail():
        nonlocal cancelled
        if fault == "replacement":
            other = path.with_suffix(".replacement")
            other.write_bytes(path.read_bytes())
            other.replace(path)
        elif fault == "mutation":
            with path.open("r+b") as stream:
                stream.seek(-2, os.SEEK_END)
                stream.write(b"\x00")
        elif fault == "truncation":
            os.truncate(path, row.size - 1)
        elif fault == "append":
            raise ValueError("append failure")
        else:
            cancelled = True

    sink = Builder(fail)
    with pytest.raises((ValueError, source._SourceFileError)):
        _import(row, inventory, lambda: sink, cancelled=lambda: cancelled)
    assert sink.frames and sink.cancelled and not sink.sealed


def test_leaf_bytes_are_authority_even_without_identity_change(tmp_path, monkeypatch):
    _, row, inventory = _fixture(tmp_path)
    pread = os.pread
    sink = Builder(None)

    def corrupt_late_read(fd, count, offset):
        block = pread(fd, count, offset)
        if sink.frames and block:
            return block[:-1] + bytes([block[-1] ^ 1])
        return block

    monkeypatch.setattr(os, "pread", corrupt_late_read)
    with pytest.raises(source._SourceFileError, match="leaf SHA-256 mismatch"):
        _import(row, inventory, lambda: sink)
    assert len(sink.frames) == 1 and sink.cancelled and not sink.sealed


def test_mutation_after_last_append_refuses_before_finish(tmp_path):
    path, row, inventory = _fixture(tmp_path)

    class LastAppendBuilder(Builder):
        def append(self, *args):
            super().append(*args)
            if len(self.frames) == 3:
                os.truncate(path, row.size - 1)

    sink = LastAppendBuilder(None)
    with pytest.raises(ValueError, match="identity changed before import completion"):
        _import(row, inventory, lambda: sink)
    assert len(sink.frames) == 3 and sink.cancelled and not sink.sealed
