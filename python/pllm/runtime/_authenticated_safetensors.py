"""Inactive single-shard import bridge for an independently admitted lock row."""

import hashlib
import os
import stat
import threading
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from math import prod
from pathlib import Path

from . import checkpoint_shards, source_io
from ._authenticated_source_file import (
    _LEAF_BYTES,
    _AuthenticatedSourceFile,
    _FileBounds,
    _ReadAllowance,
    _SelectedFile,
    _check_cancel,
    _requirements,
    _validate_row,
)


@dataclass(frozen=True, slots=True)
class _ImportBound:
    seal_pread_calls: int
    seal_requested_bytes: int
    range_calls: int
    range_pread_calls: int
    range_leaf_bytes: int
    hash_input_bytes: int
    bridge_payload_peak_bytes: int
    append_payload_peak_bytes: int


def _import_bound(size, tensor_count, header_limit, *, metadata_only=False):
    if (type(tensor_count) is not int or not 1 <= tensor_count <= 1024
            or type(header_limit) is not int
            or not 1 <= header_limit <= source_io._DECODER_HEADER_BYTES):
        raise ValueError("invalid authenticated tensor inventory bounds")
    needs = _requirements(size, _LEAF_BYTES)
    header = min(header_limit, max(0, size - 8))
    # Prefix and fixed-size header windows, then each tensor independently
    # split into <=64 KiB frames (including one possible short tail per tensor).
    calls = 1 + (header + _LEAF_BYTES - 1) // _LEAF_BYTES
    if not metadata_only:
        calls += size // _LEAF_BYTES + tensor_count
    # An unaligned window of at most one leaf can touch at most two leaves.
    leaf_bytes = calls * 2 * _LEAF_BYTES
    return _ImportBound(
        needs.leaves + 1, needs.seal_requested_bytes, calls, 2 * calls, leaf_bytes,
        2 * size + leaf_bytes,
        max(needs.seal_payload_bytes, needs.read_payload_bytes + header,
            needs.retained_bytes + 2 * header),
        # Header bytes have retired before make_builder. The digest table and
        # verified tensor range buffers remain live with the funded owner.
        0 if metadata_only else needs.read_payload_bytes,
    )


@contextmanager
def _open_authenticated_shard(shard_name, row, quote, *, file_limit, cancelled):
    if (type(shard_name) is not str or not shard_name.endswith(".safetensors")
            or not 1 <= len(shard_name) <= 1024 or any(c in shard_name for c in "/\\\0")):
        raise ValueError("expected one admitted Safetensors shard")
    if type(file_limit) is not int or not 0 < file_limit <= source_io._DECODER_SOURCE_BYTES:
        raise ValueError("invalid authenticated shard byte limit")
    needs = _requirements(row.size, _LEAF_BYTES)
    owner = _AuthenticatedSourceFile(
        row,
        _FileBounds(file_limit, needs.retained_bytes, _LEAF_BYTES,
                    max(needs.seal_payload_bytes, needs.read_payload_bytes)),
        _ReadAllowance(quote.range_calls, quote.range_leaf_bytes),
    )

    def read_metadata(_name, _size, offset, count):
        if count <= _LEAF_BYTES:
            return owner.read_verified(offset, count, cancelled=cancelled)
        result = bytearray(count)
        with memoryview(result) as view:
            for start in range(0, count, _LEAF_BYTES):
                length = min(_LEAF_BYTES, count - start)
                view[start:start + length] = owner.read_verified(
                    offset + start, length, cancelled=cancelled)
        return bytes(result)

    try:
        owner.seal(cancelled=cancelled)
        yield owner, read_metadata
    finally:
        if not owner.close():
            raise RuntimeError("unconfirmed Safetensors descriptor retirement")
    _check_cancel(cancelled)
    # Post-close observation is not a snapshot lock. The verified bytes
    # on the retained descriptor are the integrity authority.
    if source_io._stat_identity(os.lstat(row.path)) != row.identity:
        raise ValueError("source identity changed before import completion")


def _parse_header(shard_name, size, read_metadata, parse_json, validate_shape, count, limit):
    return checkpoint_shards.parse_shards(
        [(shard_name, size)], file_size=int, read_range=read_metadata, read_index=None,
        parse_json=parse_json, validate_shape=validate_shape, tensor_count=count,
        max_rank=2, header_limit=limit, metadata_limit=limit, fail=ValueError,
    )


@contextmanager
def _verified_shard(shard_name, row, inventory, quote, *, file_limit, header_limit, cancelled):
    if any(not 1 <= len(shape) <= 2 or dtype not in checkpoint_shards.FLOAT_DTYPES
           for shape, dtype in inventory.values()):
        raise ValueError("invalid native tensor shape or dtype")
    inventory = dict(inventory)
    with _open_authenticated_shard(shard_name, row, quote, file_limit=file_limit,
                                   cancelled=cancelled) as (owner, read_metadata):
        specs = _parse_header(
            shard_name, row.size, read_metadata,
            lambda raw, label, _: source_io._checkpoint_json(raw, label),
            lambda name, shape: name in inventory and tuple(shape) == inventory[name][0],
            len(inventory), header_limit,
        )
        if any(spec[2] != inventory[name][1] for name, spec in specs.items()):
            raise ValueError("source tensor dtype differs from admitted inventory")
        _check_cancel(cancelled)
        yield owner, specs


@dataclass(frozen=True, slots=True)
class _Bf16RowSpan:
    operation: str
    phase: str
    role: str
    name: str
    layout: str
    shape: tuple[int, ...]
    first_row: int
    row_count: int


@dataclass(frozen=True, slots=True)
class _Bf16RowBinding:
    revision: str
    config_sha256: bytes
    plan_sha256: bytes
    shard_name: str
    shard_size: int
    shard_sha256: bytes
    inventory: tuple[tuple[str, tuple[int, ...], str], ...]
    spans: tuple[_Bf16RowSpan, ...]


def _snapshot_row_bundle(binding):
    def label(value):
        return type(value) is str and 0 < len(value) <= 1024 and "\0" not in value

    def shape(value):
        return (type(value) is tuple and 1 <= len(value) <= 2
                and all(type(dim) is int and 0 < dim <= binding.shard_size for dim in value))

    if type(binding) is not _Bf16RowBinding:
        raise ValueError("invalid BF16 row bundle binding")
    binding = replace(binding)
    if (type(binding.revision) is not str or len(binding.revision) != 40
            or any(c not in "0123456789abcdef" for c in binding.revision)
            or any(type(pin) is not bytes or len(pin) != 32 for pin in
                   (binding.config_sha256, binding.plan_sha256, binding.shard_sha256))
            or not label(binding.shard_name) or not binding.shard_name.endswith(".safetensors")
            or any(c in binding.shard_name for c in "/\\")
            or type(binding.shard_size) is not int
            or not 8 < binding.shard_size <= source_io._DECODER_SOURCE_BYTES
            or type(binding.inventory) is not tuple or not 1 <= len(binding.inventory) <= 1024
            or type(binding.spans) is not tuple or not 1 <= len(binding.spans) <= 16):
        raise ValueError("invalid BF16 row bundle binding")
    inventory = {}
    for entry in binding.inventory:
        if type(entry) is not tuple or len(entry) != 3:
            raise ValueError("invalid row bundle tensor inventory")
        name, dims, dtype = entry
        if (not label(name) or name in inventory or not shape(dims)
                or type(dtype) is not str or dtype not in checkpoint_shards.FLOAT_DTYPES
                or prod(dims) * checkpoint_shards.FLOAT_DTYPES[dtype].itemsize > binding.shard_size):
            raise ValueError("invalid row bundle tensor inventory")
        inventory[name] = (dims, dtype)

    spans, ranges = [], []
    for span in binding.spans:
        if type(span) is not _Bf16RowSpan:
            raise ValueError("invalid BF16 row span layout or tensor")
        span = replace(span)
        if (not all(label(part) for part in (span.operation, span.phase, span.role, span.name))
                or type(span.layout) is not str or span.layout != "BF16-LE-C"
                or not shape(span.shape) or inventory.get(span.name) != (span.shape, "BF16")):
            raise ValueError("invalid BF16 row span layout or tensor")
        first, count = span.first_row, span.row_count
        if (type(first) is not int or type(count) is not int
                or not 0 <= first < span.shape[0] or not 0 < count <= span.shape[0] - first):
            raise ValueError("invalid BF16 row span range")
        # Rank-1 vectors have one BF16 word per row.
        row_bytes = 2 * prod(span.shape[1:])
        length = count * row_bytes
        if length > _LEAF_BYTES:
            raise ValueError("BF16 row span exceeds one frame")
        spans.append(span)
        ranges.append((span.name, first * row_bytes, length))
    # Every shared leaf of the validated snapshot is an exact immutable builtin.
    return replace(binding, spans=tuple(spans)), inventory, tuple(ranges)


class _Bf16RowRequest:
    """Dormant generated-fixture request; no resolver, compiler, or numeric authority.

    Trusted caller supplies independently frozen revision/config/plan and shard
    pins, an already admitted logical entry and resolved row under trusted
    ancestors, and holds a funded owner slot through confirmed retirement.
    Filesystem checks are observations; verified descriptor bytes are the
    integrity authority. The request generation is in-process and revocable.
    """

    __slots__ = ("_binding", "_row", "_logical", "_identity", "_header_limit", "_quote",
                 "_generation", "_lock", "_live", "_state")

    def __new__(cls, *args, **kwargs):
        request = super().__new__(cls)
        request._generation, request._lock = object(), threading.Lock()
        request._live, request._state = True, "new"
        return request

    def __init__(self, binding, row, *, logical_path, logical_identity, header_limit):
        with self._lock:
            if self._state != "new":
                raise ValueError("BF16 row request initialization already attempted")
            # Claim before snapshotting; even failed initialization cannot be retried.
            self._state = "initializing"
        binding, inventory, ranges = _snapshot_row_bundle(binding)
        if type(row) is not _SelectedFile:
            raise ValueError("expected one trusted selected file row")
        row = replace(row)
        _validate_row(row)
        if (row.size != binding.shard_size or row.sha256 != binding.shard_sha256
                or type(logical_path) is not str or not 0 < len(logical_path) <= 4096
                or "\0" in logical_path or type(logical_identity) is not tuple
                or len(logical_identity) != 12 or any(type(i) is not int for i in logical_identity)
                or logical_identity[6:] != row.identity):
            raise ValueError("selected file differs from admitted row bundle shard")
        logical = Path(logical_path)
        if (not logical.is_absolute() or str(logical) != logical_path or ".." in logical.parts
                or logical.name != binding.shard_name):
            raise ValueError("expected exact absolute logical row bundle shard path")
        base = _import_bound(row.size, len(inventory), header_limit, metadata_only=True)
        calls = len(ranges)
        leaf_bytes = 2 * calls * _LEAF_BYTES
        self._quote = replace(
            base, range_calls=base.range_calls + calls,
            range_pread_calls=base.range_pread_calls + 2 * calls,
            range_leaf_bytes=base.range_leaf_bytes + leaf_bytes,
            hash_input_bytes=base.hash_input_bytes + leaf_bytes,
            append_payload_peak_bytes=(_requirements(row.size, _LEAF_BYTES).read_payload_bytes
                                       + sum(length for _, _, length in ranges)),
        )
        self._binding, self._row = binding, row
        self._logical, self._identity, self._header_limit = logical, logical_identity, header_limit
        with self._lock:
            self._state = "ready"

    def __reduce_ex__(self, protocol):
        raise TypeError("BF16 row request cannot be copied or serialized")

    @property
    def quote(self):
        return replace(self._quote)

    @property
    def generation(self):
        return self._generation

    def invalidate(self):
        with self._lock:
            self._live = False

    def _check_live(self, generation):
        if generation is not self._generation or not self._live:
            raise ValueError("BF16 row request generation is stale or differs")

    def _check_logical(self):
        if stat.S_ISLNK(self._identity[2]):
            target = os.readlink(self._logical)
            # Allow a direct link to the admitted path or its sibling basename.
            # A chain would need additional admitted entry identities.
            if target != self._row.path and (
                    target != self._row.basename
                    or str(self._logical.with_name(self._row.basename)) != self._row.path):
                raise ValueError("logical BF16 row shard identity changed or link unsupported")
        if (self._logical.parent.resolve(strict=True) != self._logical.parent
                or str(self._logical.resolve(strict=True)) != self._row.path
                or source_io._checkpoint_identity(self._logical) != self._identity):
            raise ValueError("logical BF16 row shard identity changed")

    def consume(self, binding, *, generation, grant, cancelled=None, finish=None):
        """Burn before I/O; optionally stage a trusted result after confirmed close.

        Finish receives immutable frames in span order and must not publish
        them or its result. Only this request releases the staged result.
        """
        with self._lock:
            if self._state == "spent":
                raise ValueError("BF16 row request already spent")
            if self._state != "ready":
                raise ValueError("BF16 row request is not initialized")
            self._state = "spent"
            self._check_live(generation)
        binding, inventory, ranges = _snapshot_row_bundle(binding)
        if binding != self._binding:
            raise ValueError("BF16 row request binding differs")
        if type(grant) is not _ImportBound:
            raise ValueError("BF16 row request is unfunded")
        grant = replace(grant)
        if any(
                type(getattr(grant, field.name)) is not int
                or getattr(grant, field.name) < getattr(self._quote, field.name)
                for field in fields(_ImportBound)):
            raise ValueError("BF16 row request is unfunded")

        def checkpoint():
            _check_cancel(cancelled)
            with self._lock:
                self._check_live(generation)
            return False

        checkpoint()
        self._check_logical()
        frames = []
        try:
            with _verified_shard(binding.shard_name, self._row, inventory, self._quote,
                                 file_limit=binding.shard_size, header_limit=self._header_limit,
                                 cancelled=checkpoint) as (owner, specs):
                for name, start, length in ranges:
                    _, _, _, offset, extent = specs[name]
                    if start + length > extent or offset + start + length > binding.shard_size:
                        raise ValueError("BF16 row span exceeds verified storage")
                    frames.append(owner.read_verified(offset + start, length, cancelled=checkpoint))
            self._check_logical()
            result = tuple(frames)
            if finish is not None:
                checkpoint()
                result = finish(result)
            _check_cancel(cancelled)
            if finish is not None:
                # Refuse cancellation before terminal filesystem work, and
                # sample again because the identity lookup can block.
                self._check_logical()
                _check_cancel(cancelled)
            # Invalidation and acceptance are ordered by the same lock.
            # The claim stays spent through processing and on every failure.
            with self._lock:
                self._check_live(generation)
                return result
        finally:
            frames.clear()


def _header_attestation_bound(size, tensor_count, header_size):
    quote = _import_bound(size, tensor_count, header_size, metadata_only=True)
    if header_size + 8 >= size:
        raise ValueError("invalid attestation shard extent")
    return replace(quote, hash_input_bytes=quote.hash_input_bytes + header_size)


def _attest_shard_header(shard_name, row, *, header_size, header_sha256, tensor_count,
                         file_limit, cancelled=None):
    """Return authenticated storage metadata for independent review, after close.

    The enclosing supervised caller must bind the row to the reviewed publisher
    lock, supply independent header pins, fund this phase before lookup and
    withhold the result until process and resource retirement are confirmed.
    """
    if type(header_sha256) is not bytes or len(header_sha256) != 32:
        raise ValueError("invalid attestation header digest")
    quote = _header_attestation_bound(row.size, tensor_count, header_size)

    def parse(raw, label, _limit):
        if len(raw) != header_size or hashlib.sha256(raw).digest() != header_sha256:
            raise ValueError("source header extent or SHA-256 differs from attestation pin")
        return source_io._checkpoint_json(raw, label)

    with _open_authenticated_shard(shard_name, row, quote, file_limit=file_limit,
                                   cancelled=cancelled) as (_, read_metadata):
        specs = _parse_header(shard_name, row.size, read_metadata, parse, lambda *_: True,
                              tensor_count, header_size)
    return tuple((name, specs[name][1], specs[name][2]) for name in sorted(specs))


def _verify_shard_metadata(shard_name, row, inventory, *, file_limit, header_limit,
                           cancelled=None):
    """Authenticate the whole file, parse only the header, and retire before return.

    The caller reserves the metadata-only bound before entry and retains
    custody through retirement. No offsets, frames, or file owner escape.
    """
    quote = _import_bound(row.size, len(inventory), header_limit, metadata_only=True)
    with _verified_shard(shard_name, row, inventory, quote, file_limit=file_limit,
                         header_limit=header_limit, cancelled=cancelled):
        pass
    return quote


def _append_sealed_shard(shard_name, row, inventory, *, file_limit, header_limit, make_builder,
                         finish, cancelled=None):
    """Import exact locked bytes into a private, cancellable ordered builder.

    The caller binds the logical lock name to the selected row and supplies
    independently expected physical (shape tuple, checkpoint dtype) pairs.
    ``make_builder`` transfers sole ownership. ``finish`` runs after confirmed
    close; no callback may retain input frames or publish a partial result.
    """
    quote = _import_bound(row.size, len(inventory), header_limit)
    builder = None
    complete = False
    try:
        with _verified_shard(shard_name, row, inventory, quote, file_limit=file_limit,
                             header_limit=header_limit, cancelled=cancelled) as (owner, specs):
            builder = make_builder()
            for name in sorted(specs):
                _, _, dtype, offset, extent = specs[name]
                width = checkpoint_shards.FLOAT_DTYPES[dtype].itemsize
                for start in range(0, extent, _LEAF_BYTES):
                    frame = owner.read_verified(
                        offset + start, min(_LEAF_BYTES, extent - start), cancelled=cancelled)
                    _check_cancel(cancelled)
                    builder.append(name, dtype, start // width, frame)
                    del frame
        result = finish(builder, quote)
        complete = True
        return result
    finally:
        if builder is not None and not complete:
            builder.cancel()
