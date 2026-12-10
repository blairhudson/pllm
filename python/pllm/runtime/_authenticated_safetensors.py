"""Inactive single-shard import bridge for an independently admitted lock row."""

import os
from contextlib import contextmanager
from dataclasses import dataclass

from . import checkpoint_shards, source_io
from ._authenticated_source_file import (
    _LEAF_BYTES,
    _AuthenticatedSourceFile,
    _FileBounds,
    _ReadAllowance,
    _check_cancel,
    _requirements,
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
def _verified_shard(shard_name, row, inventory, quote, *, file_limit, header_limit, cancelled):
    if (type(shard_name) is not str or not shard_name.endswith(".safetensors")
            or not 1 <= len(shard_name) <= 1024 or any(c in shard_name for c in "/\\\0")):
        raise ValueError("expected one admitted Safetensors shard")
    if type(file_limit) is not int or not 0 < file_limit <= source_io._DECODER_SOURCE_BYTES:
        raise ValueError("invalid authenticated shard byte limit")
    if any(not 1 <= len(shape) <= 2 or dtype not in checkpoint_shards.FLOAT_DTYPES
           for shape, dtype in inventory.values()):
        raise ValueError("invalid native tensor shape or dtype")
    # Freeze the small trusted mapping before any callback can run.
    inventory = dict(inventory)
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
        specs = checkpoint_shards.parse_shards(
            [(shard_name, row.size)], file_size=int, read_range=read_metadata,
            read_index=None,
            parse_json=lambda raw, label, _: source_io._checkpoint_json(raw, label),
            validate_shape=lambda name, shape: (
                name in inventory and tuple(shape) == inventory[name][0]),
            tensor_count=len(inventory), max_rank=2, header_limit=header_limit,
            metadata_limit=header_limit, fail=ValueError,
        )
        if any(spec[2] != inventory[name][1] for name, spec in specs.items()):
            raise ValueError("source tensor dtype differs from admitted inventory")
        _check_cancel(cancelled)
        yield owner, specs
    finally:
        if not owner.close():
            raise RuntimeError("unconfirmed Safetensors descriptor retirement")
    _check_cancel(cancelled)
    # Post-close observation is not a snapshot lock. The verified bytes
    # on the retained descriptor are the integrity authority.
    if source_io._stat_identity(os.lstat(row.path)) != row.identity:
        raise ValueError("source identity changed before import completion")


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
