"""Delivery codec for an already admitted trusted-dealer wide session."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from math import prod

import numpy as np

from .shared_arithmetic_fss import _ArithmeticMaskShare
from .shared_boolean_comparison import BooleanComparisonInventory, BooleanComparisonSchedule, BooleanSlot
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
    _SHARE_SEED_BYTES,
    _decode_key,
    _encode_key,
    _mask_arrays,
    _mask_shapes,
    _read_boolean,
    _read_words,
    _record,
    _record_cursor,
    _stream,
    _word_bytes,
)
from .shared_contraction import MatrixProduct, MatrixTripleShare
from .shared_dense_floor import _DenseBooleanShare, dense_boolean_key_bytes
from .shared_indexed import IndexedLookup, IndexedLookupSchedule, IndexedPartyInventory, _IndexedShare, issue_indexed_slot
from .shared_mpc import BeaverTripleShare, ExactSessionAdmission, FssTruncationMaskShare, SharedMPCError
from .shared_score_fusion import (
    ScoreFloorFusion, ScoreFusionDealer, ScoreFusionInventory, ScoreFusionSchedule, _MAX_HMAC_PER_ROLE, _SlotMaterial,
)
from .shared_wide import (
    DENSE_SPLIT_TWO_EXCHANGE_METHOD,
    WidePreprocessingInventory,
    WideSessionPreparation,
    _ARITHMETIC_DCF_METHODS,
    _COMPACT_PACKED_CONTROLS,
    _DENSE_BOOLEAN,
    _DIRECT_METHODS,
    _PACKED,
    _PACKED_SPLIT_METHODS,
    _SPLIT_METHODS,
    _TWO_EXCHANGE_SPLIT_METHODS,
    _WideMask,
    _split_array_shapes,
    _split_key_specs,
)

_DENSE_PACKED = CompactPrepFormat(packed_controls=True)
_SEEDED_PACKED = CompactPrepFormat(seeded=True, packed_controls=True)


@dataclass(frozen=True, slots=True)
class CycleLookups:
    """Bind optional typed lookup schedules before allocating wide material."""

    graph_digest: str
    stages: tuple[tuple[IndexedLookup | ScoreFloorFusion | BooleanSlot, ...], ...]
    indexed: IndexedLookupSchedule | None
    fusion: ScoreFusionSchedule | None
    boolean: BooleanComparisonSchedule | None
    residual: tuple[int, int, int]

    @classmethod
    def bind(cls, digest, stages, wide_stages):
        indexed = tuple(tuple(s for s in step if isinstance(s, IndexedLookup)) for step in stages)
        fused = tuple(tuple(s for s in step if isinstance(s, ScoreFloorFusion)) for step in stages)
        comparisons = tuple(tuple(s for s in step if isinstance(s, BooleanSlot)) for step in stages)
        names = [name for step in indexed + fused + comparisons for s in step for name in s.frame_operations]
        occupied = set()
        for slots, core, carries in wide_stages:
            occupied.update(core)
            occupied.update(carries)
            for slot in slots:
                name = slot.operation_id
                occupied.update((name, f"{name}.bit", f"{name}.wide.bits", f"{name}.wide.compose"))
        if (len(stages) != len(wide_stages) or sum(map(len, stages)) != sum(map(len, indexed + fused + comparisons))
                or len(names) != len(set(names)) or occupied.intersection(names)):
            raise SharedMPCError("invalid or colliding cycle lookup slots")
        limits = (16_384, 2 << 20, 8 << 20)
        fusion = index = boolean = None
        if any(comparisons):
            boolean = BooleanComparisonSchedule(digest, comparisons)
            digest = boolean.graph_digest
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
        if boolean:
            limits = limits[0], limits[1] - boolean.key_bytes, limits[2] - boolean.body_bytes
            if min(limits) < 0:
                raise SharedMPCError("cycle Boolean comparison exceeds the aggregate material budget")
        return cls(digest, tuple(stages), index, fusion, boolean, limits)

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
            if self.boolean:
                for slot in self.boolean.slots:
                    for body, material in zip(bodies, slot._issue(), strict=True):
                        slot._check_body(material)
                        body.extend(material)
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
                shift = np.frombuffer(cursor.take(slot.shift_bytes), dtype="<u2").copy().reshape(slot.shift_shape)
                shift.flags.writeable = False
                fusion._material[slot.operation_id] = _SlotMaterial(
                    slot.fingerprint, shift, cursor.take(slot.key_bytes).tobytes(),
                )
            inventory._bind_fusion(fusion)
        if self.boolean:
            source = BooleanComparisonInventory(admission, party, self.boolean, cursor.take)
            try:
                inventory._bind_boolean_comparisons(source)
            except BaseException:
                source.cancel()
                raise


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
        try:
            ready, discarded = _decode_wide_body(cursor, inventory, admission.slots, layout.triples, self._budget)
            if ready.array_bytes + ready.point_key_body_bytes + discarded != admission.per_party_material_body_bytes:
                raise SharedMPCError("wide preparation record differs from admitted material ledger")
            inventory._bind_wide(self._stock)
            if self._lookups:
                self._lookups.expand(cursor, inventory)
                ready = ReadyPrepBytes(
                    ready.array_bytes + self._lookups.body_bytes - self._lookups.key_bytes,
                    ready.point_key_body_bytes + self._lookups.key_bytes, ready.comparison_table_bytes,
                )
            if cursor.remaining:
                raise SharedMPCError("unexpected trailing wide preparation material")
            return inventory, ready
        except BaseException:
            inventory.cancel()
            raise


def _triple_shapes(spec):
    if isinstance(spec, MatrixProduct):
        return spec.left_shape, spec.right_shape, spec.output_shape
    return spec, spec, spec


def _seeded_wide_sizes(slots, triples):
    mask_bytes = 0
    for slot in slots:
        lanes = prod(slot.shape)
        if slot.method in _DIRECT_METHODS:
            mask_bytes += 24 * lanes
        elif slot.method in _SPLIT_METHODS:
            predicates, products = _split_array_shapes(
                slot.shape, two_exchange=slot.method in _TWO_EXCHANGE_SPLIT_METHODS,
                dense_tables=slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD,
            )
            mask_bytes += 24 * lanes + 9 * prod(predicates) + (8 * prod(products) if products is not None else 0)
        else:
            mask_bytes += 8 * sum(map(prod, _mask_shapes(slot))) + lanes
    input_bytes = output_bytes = 0
    for _, spec in triples:
        left, right, output = _triple_shapes(spec)
        input_bytes += 8 * (prod(left) + prod(right))
        output_bytes += 8 * prod(output)
    return mask_bytes, input_bytes + output_bytes, input_bytes


def _encode_seeded_wide_bodies(inventories, layout, slots):
    """Reshare admitted masks and issue wire triples for a single dealer frame."""
    mask_bytes, triple_bytes, input_bytes = _seeded_wide_sizes(slots, layout.triples)
    # Small frames stay dense so neither recipient pays extra or needs more
    # wire capacity than the admitted body.
    if input_bytes <= _SHARE_SEED_BYTES:
        return None
    first_seed, second_seed = (secrets.token_bytes(_SHARE_SEED_BYTES) for _ in inventories)
    first, _, _ = _encode_wide_body(inventories[0], slots, (), consume=False, omit_masks=True)
    random_masks = _stream(first_seed, layout, 0, 0, mask_bytes)
    second, _, _ = _encode_wide_body(
        inventories[1], slots, (), consume=False, mask_peer=inventories[0], random_masks=random_masks,
    )
    if random_masks.remaining:
        raise SharedMPCError("seeded wide mask shares differ from the admitted layout")
    first[:0], second[:0] = first_seed, second_seed

    # Reuse the compact dealer's share construction. Only party 1 receives
    # a correction to c; each party derives its a and b from its own seed.
    first_triples = _stream(first_seed, layout, 0, 1, triple_bytes)
    second_triples = _stream(second_seed, layout, 1, 1, triple_bytes)
    for _, spec in layout.triples:
        shapes = _triple_shapes(spec)
        a, b, c = (_read_words(first_triples, shape) for shape in shapes)
        x, y, z = (_read_words(second_triples, shape) for shape in shapes)
        product = (a + x) @ (b + y) if isinstance(spec, MatrixProduct) else (a + x) * (b + y)
        second.extend(_word_bytes(product - c - z))
    logical_bytes = len(first) - _SHARE_SEED_BYTES + mask_bytes + triple_bytes
    if logical_bytes != len(second) - _SHARE_SEED_BYTES + input_bytes:
        raise SharedMPCError("seeded wide parties encoded unequal logical bodies")
    return (first, second), logical_bytes


def _decode_wide_body(cursor, inventory, slots, triples, budget, *, seeded_layout=None):
    session, party = inventory.session_id, inventory.party
    arrays = key_bytes = prefixes = discarded = 0
    mask_source = triple_source = cursor
    if seeded_layout is not None:
        seed = cursor.take(_SHARE_SEED_BYTES).tobytes()
        mask_bytes, triple_bytes, _ = _seeded_wide_sizes(slots, triples)
        if party == 0:
            mask_source = _stream(seed, seeded_layout, party, 0, mask_bytes)
        triple_source = _stream(seed, seeded_layout, party, 1, triple_bytes)

    def words(shape, source):
        nonlocal arrays
        array = _read_words(source, shape)
        arrays += array.nbytes
        return array

    def bits(shape):
        nonlocal arrays
        array = _read_boolean(mask_source, shape)
        if mask_source is not cursor:
            array &= 1
        arrays += array.nbytes
        if (array > 1).any():
            raise SharedMPCError("wide preparation Boolean mask is invalid")
        return array

    def key(gate, width, method):
        if method in (_DENSE_BOOLEAN, DENSE_SPLIT_TWO_EXCHANGE_METHOD):
            return _DenseBooleanShare(session, gate, party, width, cursor.take(dense_boolean_key_bytes(width)).tobytes())
        if method in (_PACKED, *_PACKED_SPLIT_METHODS):
            return _PackedPointShare(session, gate, party, width, cursor.take(packed_point_key_bytes(width)).tobytes())
        return _decode_key(cursor, session, gate, party, width, packed=True)

    for slot in slots:
        name, shape = slot.operation_id, slot.shape
        identity = session, name, party
        if slot.method in _DIRECT_METHODS:
            value, shifted, sign = (words(shape, mask_source) for _ in range(3))
            if slot.method in _ARITHMETIC_DCF_METHODS:
                table = ArithmeticComparisons.read_delivery(
                    cursor.take, slot.bits, prod(shape), party,
                    packed_controls=slot.method == _COMPACT_PACKED_CONTROLS,
                )
                key_bytes += table.nbytes
            else:
                table = words((prod(shape), 1 << slot.bits), cursor)
                table.flags.writeable = False
            inventory._require_space(name)
            inventory._direct[name] = _ArithmeticMaskShare(*identity, slot.bits, budget, value, shifted, sign, table)
            continue
        if slot.method in _SPLIT_METHODS:
            value, shifted, sign = (words(shape, mask_source) for _ in range(3))
            dense = slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
            shape_bits, shape_products = _split_array_shapes(
                shape, two_exchange=slot.method in _TWO_EXCHANGE_SPLIT_METHODS, dense_tables=dense,
            )
            boolean, ring = bits(shape_bits), words(shape_bits, mask_source)
            product_share = words(shape_products, mask_source) if shape_products is not None else None
            specs = _split_key_specs(slot.bits, dense_tables=dense)
            keys = tuple(
                key(f"{name}.{lane}.{predicate}", width, slot.method)
                for lane in range(prod(shape)) for predicate, width in specs
            )
            mask = _WideMask(
                *identity, budget, value, shifted, sign, boolean, ring, keys, product_share=product_share, bits=slot.bits,
                dense_tables=dense,
            )
            try:
                inventory._stage_wide(mask)
            except BaseException:
                mask.cancel()
                raise
        else:
            value, shifted, sign, ring, high = (words(dims, mask_source) for dims in _mask_shapes(slot))
            boolean = bits(shape)
            width = slot.low_bits or slot.bits
            keys = tuple(key(f"{name}.{lane}", width, slot.method) for lane in range(prod(shape)))
            mask = FssTruncationMaskShare(
                *identity, slot.bits, budget, value, shifted, sign, keys, boolean, ring, width, high,
            )
            if slot.method in (_PACKED, _DENSE_BOOLEAN):
                try:
                    inventory._stage_packed(mask)
                except BaseException:
                    for item in keys:
                        item.cancel()
                    raise
            else:
                inventory.add_fss_truncation(name, mask)
        size = sum(k.key_bytes for k in keys)
        key_bytes += size
        if slot.method in (_PACKED, *_PACKED_SPLIT_METHODS):
            discarded += size
        if slot.method not in (_DENSE_BOOLEAN, DENSE_SPLIT_TWO_EXCHANGE_METHOD):
            prefixes += sum(k.expanded_bytes for k in keys)
    for name, spec in triples:
        a, b, c = (words(shape, triple_source) for shape in _triple_shapes(spec))
        if seeded_layout is not None and party == 1:
            c += _read_words(cursor, c.shape)
        triple = (MatrixTripleShare(session, name, party, spec, a, b, c) if isinstance(spec, MatrixProduct)
                  else BeaverTripleShare(session, name, party, a, b, c))
        inventory.add_triple(name, triple)
    if ((mask_source is not cursor and mask_source.remaining)
            or (triple_source is not cursor and triple_source.remaining)):
        raise SharedMPCError("seeded wide shares differ from the admitted layout")
    return ReadyPrepBytes(arrays, key_bytes - discarded, prefixes), discarded


def _wide_mask(inventory, slot):
    name = slot.operation_id
    if slot.method in _DIRECT_METHODS:
        mask = inventory._direct[name]
        return mask, (mask.value, mask.shifted, mask.sign_bit_share)
    if slot.method in _SPLIT_METHODS:
        mask = inventory._wide_masks[name]
        arrays = (mask.value, mask.shifted, mask.sign_bit_share, mask.xor_shares, mask.ring_shares)
        if mask.product_share is not None:
            arrays += (mask.product_share,)
        return mask, arrays
    mask = inventory._fss_masks[name]
    return mask, (*_mask_arrays(mask), mask.xor_mask_share)


def _encode_wide_body(inventory, slots, triples, *, consume=True, omit_masks=False, mask_peer=None, random_masks=None):
    # Streaming snapshots issuer-owned bodies before the final dealer seal.
    # The original bodies must survive that seal's completeness checks.
    payload = bytearray()
    roots = corrections = 0
    for slot in slots:
        mask, arrays = _wide_mask(inventory, slot)
        if mask_peer is not None:
            _, peer_arrays = _wide_mask(mask_peer, slot)
            for array, peer in zip(arrays, peer_arrays, strict=True):
                if array.dtype == np.uint8:
                    random_bits = _read_boolean(random_masks, array.shape) & 1
                    payload.extend((array ^ peer ^ random_bits).tobytes())
                else:
                    payload.extend(_word_bytes(array + peer - _read_words(random_masks, array.shape)))
        elif not omit_masks:
            for array in arrays:
                payload.extend(array.tobytes() if array.dtype == np.uint8 else _word_bytes(array))
        if slot.method in _DIRECT_METHODS:
            table = mask._comparison_table
            if slot.method in _ARITHMETIC_DCF_METHODS:
                if not isinstance(table, ArithmeticComparisons):
                    raise SharedMPCError("compact arithmetic material is unavailable for delivery")
                encoded = table._take_body() if consume else table._body
                if encoded is None:
                    raise SharedMPCError("compact arithmetic material is unavailable for delivery")
                payload.extend(encoded)
            else:
                payload.extend(_word_bytes(table))
            continue
        keys = mask.keys if slot.method in _SPLIT_METHODS else mask.comparison_keys
        for key in keys:
            if isinstance(key, _DenseBooleanShare):
                encoded = key._take_body() if consume else key._body
                if encoded is None:
                    raise SharedMPCError("dense Boolean key is unavailable for delivery")
                payload.extend(encoded)
                continue
            if isinstance(key, _PackedPointShare):
                encoded = key._take_delivery_body() if consume else key._body
                if encoded is None:
                    raise SharedMPCError("packed point key is unavailable for delivery")
            else:
                encoded = _encode_key(key, packed=True)
            payload.extend(encoded)
            roots += _POINT_SEED_BYTES
            corrections += len(encoded) - _POINT_SEED_BYTES
    for name, _ in triples:
        triple = inventory._triples[name]
        for array in (triple.a, triple.b, triple.c):
            payload.extend(_word_bytes(array))
    return payload, roots, corrections


def _encode_holder(
    layout: _Layout, inventory: WidePreprocessingInventory, opened_element_budget: int,
    lookups: CycleLookups | None, extra: bytes | bytearray,
) -> CompactPrepPacket:
    payload, roots, corrections = _encode_wide_body(inventory, layout.admission.slots, layout.triples)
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
