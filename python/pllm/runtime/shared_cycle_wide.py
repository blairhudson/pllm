"""Delivery codec for an already admitted trusted-dealer wide session."""

from __future__ import annotations

import hashlib
from math import prod

import numpy as np

from .shared_arithmetic_fss import _ArithmeticMaskShare
from .shared_compact_fss import (
    ArithmeticComparisons,
    _PackedPointShare,
    arithmetic_key_bytes,
    packed_point_key_bytes,
)
from .shared_compact_prep import (
    CompactPrepBytes,
    CompactPrepFormat,
    CompactPrepPacket,
    ReadyPrepBytes,
    _DIGEST_BYTES,
    _HEADER,
    _Layout,
    _POINT_SEED_BYTES,
    _decode_key,
    _encode_key,
    _mask_arrays,
    _mask_shapes,
    _read_boolean,
    _read_words,
    _record,
    _record_cursor,
    _word_bytes,
)
from .shared_mpc import BeaverTripleShare, ExactSessionAdmission, FssTruncationMaskShare, SharedMPCError
from .shared_wide import (
    WIDE_TRUNCATION_METHOD,
    WidePreprocessingInventory,
    WideSessionPreparation,
    _COMPACT,
    _DIRECT,
    _LIMB,
    _PACKED,
    _PREDICATES,
    _WideMask,
)

_DENSE_PACKED = CompactPrepFormat(packed_controls=True)


class _WideCyclePacket(CompactPrepPacket):
    def __init__(self, layout, party, payload, sizes, stock, budget):
        super().__init__(layout, party, _DENSE_PACKED, _record(layout, party, _DENSE_PACKED, payload), sizes)
        self._stock: ExactSessionAdmission = stock
        self._budget: int = budget

    def _expand_record(self, record: bytes) -> tuple[WidePreprocessingInventory, ReadyPrepBytes]:
        layout, party = self._layout, self._party
        admission = layout.admission
        cursor = _record_cursor(record, layout, party, self._encoding)
        inventory = WidePreprocessingInventory(
            admission, party, capacity=len(admission.slots) + len(layout.triples),
        )
        arrays = key_bytes = prefixes = discarded = 0

        def words(shape):
            nonlocal arrays
            array = _read_words(cursor, shape)
            arrays += array.nbytes
            return array

        def bits(shape):
            nonlocal arrays
            array = _read_boolean(cursor, shape)
            arrays += array.nbytes
            if (array > 1).any():
                raise SharedMPCError("wide preparation Boolean mask is invalid")
            return array

        def key(gate, width):
            return _decode_key(cursor, admission.session_id, gate, party, width, packed=True)

        try:
            for slot in admission.slots:
                name, shape = slot.operation_id, slot.shape
                identity = admission.session_id, name, party
                if slot.method in (_DIRECT, _COMPACT):
                    value, shifted, sign = (words(shape) for _ in range(3))
                    if slot.method == _COMPACT:
                        size = prod(shape) * arithmetic_key_bytes(slot.bits)
                        table = ArithmeticComparisons(cursor.take(size).tobytes(), slot.bits, party)
                        key_bytes += size
                    else:
                        table = words((prod(shape), 1 << slot.bits))
                        table.flags.writeable = False
                    inventory._require_space(name)
                    inventory._direct[name] = _ArithmeticMaskShare(
                        *identity, slot.bits, self._budget, value, shifted, sign, table,
                    )
                    continue
                elif slot.method == WIDE_TRUNCATION_METHOD:
                    value, shifted, sign = (words(shape) for _ in range(3))
                    shape_bits = (*shape, _PREDICATES)
                    boolean, ring = bits(shape_bits), words(shape_bits)
                    keys = tuple(
                        key(f"{name}.{lane}.{predicate}", _LIMB)
                        for lane in range(prod(shape)) for predicate in ("low", "high", "previous")
                    )
                    mask = _WideMask(*identity, self._budget, value, shifted, sign, boolean, ring, keys)
                    try:
                        inventory._stage_wide(mask)
                    except BaseException:
                        mask.cancel()
                        raise
                else:
                    value, shifted, sign, ring, high = (words(dims) for dims in _mask_shapes(slot))
                    boolean = bits(shape)
                    width = slot.low_bits or slot.bits
                    if slot.method == _PACKED:
                        size = packed_point_key_bytes(width)
                        keys = tuple(
                            _PackedPointShare(admission.session_id, f"{name}.{lane}", party, width,
                                              cursor.take(size).tobytes())
                            for lane in range(prod(shape))
                        )
                    else:
                        keys = tuple(key(f"{name}.{lane}", width) for lane in range(prod(shape)))
                    mask = FssTruncationMaskShare(
                        *identity, slot.bits, self._budget, value, shifted, sign, keys, boolean, ring, width, high,
                    )
                    if slot.method == _PACKED:
                        try:
                            inventory._stage_packed(mask)
                            # Expansion replaces these encoded bodies with prefixes.
                            discarded += mask.key_bytes
                        except BaseException:
                            for k in keys:
                                k.cancel()
                            raise
                    else:
                        inventory.add_fss_truncation(name, mask)
                key_bytes += sum(k.key_bytes for k in keys)
                prefixes += sum(k.expanded_bytes for k in keys)
            for name, shape in layout.triples:
                a, b, c = (words(shape) for _ in range(3))
                inventory.add_triple(name, BeaverTripleShare(admission.session_id, name, party, a, b, c))
            if cursor.remaining or arrays + key_bytes != admission.per_party_material_body_bytes:
                raise SharedMPCError("wide preparation record differs from admitted material ledger")
            inventory._bind_wide(self._stock)
            return inventory, ReadyPrepBytes(arrays, key_bytes - discarded, prefixes)
        except BaseException:
            inventory.cancel()
            raise


def _encode_holder(
    layout: _Layout, inventory: WidePreprocessingInventory, opened_element_budget: int,
) -> CompactPrepPacket:
    payload = bytearray()
    roots = corrections = 0
    for slot in layout.admission.slots:
        name = slot.operation_id
        if slot.method in (_DIRECT, _COMPACT):
            direct = inventory._direct[name]
            for array in (direct.value, direct.shifted, direct.sign_bit_share):
                payload.extend(_word_bytes(array))
            table = direct._comparison_table
            if slot.method == _COMPACT:
                if not isinstance(table, ArithmeticComparisons):
                    raise SharedMPCError("compact arithmetic material is unavailable for delivery")
                payload.extend(table._take_body())
            else:
                payload.extend(_word_bytes(table))
            continue
        if slot.method == WIDE_TRUNCATION_METHOD:
            wide = inventory._wide_masks[name]
            for array in (wide.value, wide.shifted, wide.sign_bit_share):
                payload.extend(_word_bytes(array))
            payload.extend(wide.xor_shares.tobytes())
            payload.extend(_word_bytes(wide.ring_shares))
            keys = wide.keys
        else:
            fss = inventory._fss_masks[name]
            for array in _mask_arrays(fss):
                payload.extend(_word_bytes(array))
            payload.extend(fss.xor_mask_share.tobytes())
            keys = fss.comparison_keys
        for key in keys:
            encoded = key._take_delivery_body() if slot.method == _PACKED else _encode_key(key, packed=True)
            payload.extend(encoded)
            roots += _POINT_SEED_BYTES
            corrections += len(encoded) - _POINT_SEED_BYTES
    for name, _ in layout.triples:
        triple = inventory._triples[name]
        for array in (triple.a, triple.b, triple.c):
            payload.extend(_word_bytes(array))
    sizes = CompactPrepBytes(
        _HEADER.size + _DIGEST_BYTES, 0, 0, len(payload) - roots - corrections, roots, corrections,
    )
    return _WideCyclePacket(layout, inventory.party, payload, sizes, inventory.exact_admission,
                            opened_element_budget)


def packetize_wide_preparation(issued: WideSessionPreparation) -> tuple[CompactPrepPacket, CompactPrepPacket]:
    """Move admitted dealer output into role-bound dense/packed wire records.

    Existing wide issuance builds ready dealer-local inventories. Pack their
    arrays and unexpanded key bodies, discard those inventories, and rebuild
    the holder's ready inventory only from the record after delivery.
    """
    left, right = issued.inventories
    entries = issued.inventory_entries_per_party
    packets = []
    try:
        if any(inventory.remaining != entries for inventory in (left, right)):
            raise SharedMPCError("wide preparation is unavailable for delivery")
        triples = tuple((name, triple.shape) for name, triple in left._triples.items())
        binding = hashlib.sha256(
            b"pllm/shared-cycle-wide/v1\x00" + bytes.fromhex(issued.admission.schedule_digest),
        ).digest()
        layout = _Layout(issued.admission, triples, binding)
        for inventory in (left, right):
            packets.append(_encode_holder(layout, inventory, issued.dealer.opened_element_budget))
        return packets[0], packets[1]
    except BaseException:
        for packet in packets:
            packet.cancel()
        raise
    finally:
        left.cancel()
        right.cancel()
