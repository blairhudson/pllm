"""Delivery codec for an already admitted trusted-dealer wide session."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import prod

import numpy as np

from .shared_arithmetic_fss import _ArithmeticMaskShare
from .shared_compact_fss import (
    ArithmeticComparisons,
    _PackedPointShare,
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
from .shared_indexed import IndexedLookup, IndexedLookupSchedule, IndexedPartyInventory, _IndexedShare, issue_indexed_slot
from .shared_mpc import BeaverTripleShare, ExactSessionAdmission, FssTruncationMaskShare, SharedMPCError
from .shared_score_fusion import (
    ScoreFloorFusion, ScoreFusionDealer, ScoreFusionInventory, ScoreFusionSchedule, _MAX_HMAC_PER_ROLE, _SlotMaterial,
)
from .shared_wide import (
    WIDE_TRUNCATION_METHOD,
    WidePreprocessingInventory,
    WideSessionPreparation,
    _ARITHMETIC_DCF_METHODS,
    _COMPACT_PACKED_CONTROLS,
    _DIRECT_METHODS,
    _LIMB,
    _PACKED,
    _PREDICATES,
    _WideMask,
)

_DENSE_PACKED = CompactPrepFormat(packed_controls=True)


@dataclass(frozen=True, slots=True)
class CycleLookups:
    """Bind the two optional lookup schedules before allocating wide material."""

    graph_digest: str
    stages: tuple[tuple[IndexedLookup | ScoreFloorFusion, ...], ...]
    indexed: IndexedLookupSchedule | None
    fusion: ScoreFusionSchedule | None
    residual: tuple[int, int, int]

    @classmethod
    def bind(cls, digest, stages, wide_stages):
        indexed = tuple(tuple(s for s in step if isinstance(s, IndexedLookup)) for step in stages)
        fused = tuple(tuple(s for s in step if isinstance(s, ScoreFloorFusion)) for step in stages)
        names = [s.operation_id for step in indexed for s in step]
        names.extend(name for step in fused for s in step for name in s.frame_operations)
        occupied = set()
        for slots, core, carries in wide_stages:
            occupied.update(core)
            occupied.update(carries)
            for slot in slots:
                name = slot.operation_id
                occupied.update((name, f"{name}.bit", f"{name}.wide.bits", f"{name}.wide.compose"))
        if (len(stages) != len(wide_stages) or sum(map(len, stages)) != sum(map(len, indexed + fused))
                or len(names) != len(set(names)) or occupied.intersection(names)):
            raise SharedMPCError("invalid or colliding cycle lookup slots")
        limits = (16_384, 2 << 20, 8 << 20)
        fusion = index = None
        if any(fused):
            fusion = ScoreFusionSchedule(digest, fused)
            digest, limits = fusion.graph_digest, fusion.residual_budget()
        if any(indexed):
            index = IndexedLookupSchedule(digest, indexed)
            digest = index.graph_digest
            limits = index.residual_budget(opened_elements=limits[0], key_bytes=limits[1], body_bytes=limits[2])
            fused_work = sum(slot.evaluate_hmacs for slot in fusion.slots) if fusion else 0
            if fused_work + index.evaluate_hmacs > _MAX_HMAC_PER_ROLE:
                raise SharedMPCError("cycle lookup schedule exceeds the aggregate evaluation work limit")
        return cls(digest, tuple(stages), index, fusion, limits)

    @property
    def body_bytes(self):
        return (8 << 20) - self.residual[2]

    @property
    def key_bytes(self):
        return (2 << 20) - self.residual[1]

    def encode(self, admission):
        if (admission.graph_digest != self.graph_digest
                or admission.total_opened_elements > self.residual[0]
                or admission.per_party_key_bytes > self.residual[1]
                or admission.per_party_material_body_bytes > self.residual[2]):
            raise SharedMPCError("cycle lookup commitment or residual budget mismatch")
        bodies = bytearray(), bytearray()
        indexed = fusion = ()
        try:
            if self.indexed:
                indexed = tuple(IndexedPartyInventory(admission, i, self.indexed) for i in (0, 1))
                for stage in self.indexed.stages:
                    for slot in stage:
                        issue_indexed_slot(slot, indexed)
                for holder, body in zip(indexed, bodies, strict=True):
                    holder.seal()
                    for stage in self.indexed.stages:
                        for slot in stage:
                            body.extend(holder.take(slot).pack())
            if self.fusion:
                fusion = ScoreFusionDealer(
                    self.fusion, admission.session_id, parent_admission=admission, indexed_schedule=self.indexed,
                ).issue()
                for holder, body in zip(fusion, bodies, strict=True):
                    for slot in self.fusion.slots:
                        share = holder._take(slot)
                        body.extend(share.shift.astype("<u2", copy=False).tobytes())
                        body.extend(share.keys)
            if any(len(body) != self.body_bytes for body in bodies):
                raise SharedMPCError("cycle lookup record differs from admission")
            return bodies
        finally:
            for holder in (*indexed, *fusion):
                holder.cancel()

    def expand(self, cursor, inventory):
        admission, party = inventory.wide_admission, inventory.party
        if self.indexed:
            indexed = IndexedPartyInventory(admission, party, self.indexed)
            for stage in self.indexed.stages:
                for slot in stage:
                    indexed._shares[slot.operation_id] = _IndexedShare.read(cursor.take, slot)
            indexed.seal()
            inventory._bind_indexed(indexed)
        if self.fusion:
            fusion = ScoreFusionInventory(
                admission.session_id, admission.graph_digest, admission.schedule_digest, party,
            )
            for slot in self.fusion.slots:
                shift = np.frombuffer(cursor.take(2 * slot.elements), dtype="<u2").copy().reshape(slot.active_shape)
                shift.flags.writeable = False
                fusion._material[slot.operation_id] = _SlotMaterial(
                    slot.fingerprint, shift, cursor.take(slot.key_bytes).tobytes(),
                )
            inventory._bind_fusion(fusion)


class _WideCyclePacket(CompactPrepPacket):
    def __init__(self, layout, party, payload, sizes, stock, budget, lookups):
        super().__init__(layout, party, _DENSE_PACKED, _record(layout, party, _DENSE_PACKED, payload), sizes)
        self._stock: ExactSessionAdmission = stock
        self._budget: int = budget
        self._lookups = lookups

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
                if slot.method in _DIRECT_METHODS:
                    value, shifted, sign = (words(shape) for _ in range(3))
                    if slot.method in _ARITHMETIC_DCF_METHODS:
                        table = ArithmeticComparisons.read_delivery(
                            cursor.take, slot.bits, prod(shape), party,
                            packed_controls=slot.method == _COMPACT_PACKED_CONTROLS,
                        )
                        key_bytes += table.nbytes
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
            if arrays + key_bytes != admission.per_party_material_body_bytes:
                raise SharedMPCError("wide preparation record differs from admitted material ledger")
            inventory._bind_wide(self._stock)
            if self._lookups:
                self._lookups.expand(cursor, inventory)
                arrays += self._lookups.body_bytes - self._lookups.key_bytes
                key_bytes += self._lookups.key_bytes
            if cursor.remaining:
                raise SharedMPCError("unexpected trailing wide preparation material")
            return inventory, ReadyPrepBytes(arrays, key_bytes - discarded, prefixes)
        except BaseException:
            inventory.cancel()
            raise


def _encode_holder(
    layout: _Layout, inventory: WidePreprocessingInventory, opened_element_budget: int,
    lookups: CycleLookups | None, extra: bytes | bytearray,
) -> CompactPrepPacket:
    payload = bytearray()
    roots = corrections = 0
    for slot in layout.admission.slots:
        name = slot.operation_id
        if slot.method in _DIRECT_METHODS:
            direct = inventory._direct[name]
            for array in (direct.value, direct.shifted, direct.sign_bit_share):
                payload.extend(_word_bytes(array))
            table = direct._comparison_table
            if slot.method in _ARITHMETIC_DCF_METHODS:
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
    payload.extend(extra)
    sizes = CompactPrepBytes(
        _HEADER.size + _DIGEST_BYTES, 0, 0, len(payload) - roots - corrections, roots, corrections,
    )
    return _WideCyclePacket(layout, inventory.party, payload, sizes, inventory.exact_admission,
                            opened_element_budget, lookups)


def packetize_wide_preparation(
    issued: WideSessionPreparation, *, lookups: CycleLookups | None = None,
) -> tuple[CompactPrepPacket, CompactPrepPacket]:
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
        extra = lookups.encode(issued.admission) if lookups else (b"", b"")
        for inventory in (left, right):
            packets.append(_encode_holder(layout, inventory, issued.dealer.opened_element_budget,
                                          lookups, extra[inventory.party]))
        return packets[0], packets[1]
    except BaseException:
        for packet in packets:
            packet.cancel()
        raise
    finally:
        left.cancel()
        right.cancel()
