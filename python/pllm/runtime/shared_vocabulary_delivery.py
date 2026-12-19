"""Role-bound delivery records for admitted radix vocabulary feedback."""

from __future__ import annotations

import hashlib
from math import prod
from uuid import uuid4

from .shared_compact_fss import ArithmeticComparisons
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
from .shared_mpc import BeaverTripleShare, FssTruncationMaskShare, ReferenceDealer, SharedMPCError
from .shared_vocabulary_compare import (
    FastVocabularyInventory,
    _ComparisonMask,
    _OPENING_LIMIT,
    _admit_fast_vocabulary_steps,
    _issue_fast_vocabulary_steps,
)

_DENSE = CompactPrepFormat()


class _UnexpandedVocabularyInventory(FastVocabularyInventory):
    """Dealer scratch: stage raw keys; only the receiver expands and binds them."""

    def add_fss_truncation(self, operation_id: str, mask: FssTruncationMaskShare) -> None:
        self._require_space(operation_id)
        self._fss_masks[operation_id] = mask


class _VocabularyPacket(CompactPrepPacket):
    def __init__(self, layout, party, payload, sizes, comparisons, entries):
        super().__init__(layout, party, _DENSE, _record(layout, party, _DENSE, payload), sizes)
        self._comparisons = comparisons
        self._entries = entries

    def _expand_record(self, record: bytes) -> tuple[FastVocabularyInventory, ReadyPrepBytes]:
        layout, party = self._layout, self._party
        admission = layout.admission
        cursor = _record_cursor(record, layout, party, self._encoding)
        session = admission.session_id
        inventory = FastVocabularyInventory(session, party, capacity=self._entries)
        arrays = keys = prefixes = 0

        def words(shape):
            nonlocal arrays
            array = _read_words(cursor, shape)
            arrays += array.nbytes
            return array

        try:
            for slot in admission.slots:
                name, shape = slot.operation_id, slot.shape
                value, shifted, sign, ring, high = (words(dims) for dims in _mask_shapes(slot))
                boolean = _read_boolean(cursor, shape)
                arrays += boolean.nbytes
                if (boolean > 1).any():
                    raise SharedMPCError("vocabulary preparation Boolean mask is invalid")
                width = slot.low_bits or slot.bits
                point_keys = tuple(
                    _decode_key(cursor, session, f"{name}.{lane}", party, width, packed=False)
                    for lane in range(prod(shape))
                )
                mask = FssTruncationMaskShare(
                    session, name, party, slot.bits, _OPENING_LIMIT,
                    value, shifted, sign, point_keys, boolean, ring, width, high,
                )
                inventory.add_fss_truncation(name, mask)
                keys += mask.key_bytes
                prefixes += sum(key.expanded_bytes for key in point_keys)
            for name, shape in layout.triples:
                a, b, c = (words(shape) for _ in range(3))
                inventory.add_triple(name, BeaverTripleShare(session, name, party, a, b, c))
            for slot in self._comparisons:
                value, shifted, sign = (words(slot.shape) for _ in range(3))
                lanes = prod(slot.shape)
                limbs = slot.limbs
                less = tuple(ArithmeticComparisons.read_delivery(cursor.take, width, lanes, party) for width in limbs)
                prior = tuple(ArithmeticComparisons.read_delivery(cursor.take, width, lanes, party) for width in limbs[1:])
                inventory._comparisons[slot] = _ComparisonMask(
                    session, slot.operation, party, slot.bits, _OPENING_LIMIT, value, shifted, sign, less, prior,
                )
                keys += sum(key.nbytes for key in (*less, *prior))
            if (
                cursor.remaining or keys != admission.per_party_key_bytes
                or arrays + keys != admission.per_party_material_body_bytes or inventory.remaining != self._entries
            ):
                raise SharedMPCError("vocabulary preparation record differs from admission")
            inventory.bind_exact_admission(admission)
            return inventory, ReadyPrepBytes(arrays, keys, prefixes)
        except BaseException:
            inventory.cancel()
            raise


def _encode_holder(layout, inventory, comparisons, entries):
    payload = bytearray()
    roots = corrections = 0
    for slot in layout.admission.slots:
        mask = inventory._fss_masks[slot.operation_id]
        for array in _mask_arrays(mask):
            payload.extend(_word_bytes(array))
        payload.extend(mask.xor_mask_share.tobytes())
        for key in mask.comparison_keys:
            encoded = _encode_key(key, packed=False)
            payload.extend(encoded)
            roots += _POINT_SEED_BYTES
            corrections += len(encoded) - _POINT_SEED_BYTES
    for name, _ in layout.triples:
        triple = inventory._triples[name]
        for array in (triple.a, triple.b, triple.c):
            payload.extend(_word_bytes(array))
    for slot in comparisons:
        mask = inventory._comparisons[slot]
        for array in (mask.value, mask.shifted, mask.sign_bit_share):
            payload.extend(_word_bytes(array))
        for key in (*mask.less, *mask.predecessor):
            payload.extend(key._take_body())
    if len(payload) != layout.admission.per_party_material_body_bytes:
        raise SharedMPCError("vocabulary wire body differs from admission")
    sizes = CompactPrepBytes(
        _HEADER.size + _DIGEST_BYTES, 0, 0, len(payload) - roots - corrections, roots, corrections,
    )
    return _VocabularyPacket(layout, inventory.party, payload, sizes, comparisons, entries)


def issue_vocabulary_packets(graph_digest: str, schedules, comparisons):
    """Admit and serialize one fresh response's material, one packet per holder."""
    dealer = ReferenceDealer(uuid4().hex, opened_element_budget=_OPENING_LIMIT)
    admitted = _admit_fast_vocabulary_steps(dealer, graph_digest, schedules, comparisons)
    _, issued_stages, entries, _ = admitted
    admission, inventories, steps = _issue_fast_vocabulary_steps(
        dealer, admitted, _UnexpandedVocabularyInventory,
    )
    packets = []
    try:
        triples = tuple((name, triple.shape) for name, triple in inventories[0]._triples.items())
        binding = hashlib.sha256(
            b"pllm/shared-vocabulary-delivery/v1\0" + bytes.fromhex(admission.schedule_digest)
        ).digest()
        layout = _Layout(admission, triples, binding)
        slots = tuple(slot for _, _, _, _, stage, _ in issued_stages for slot in stage)
        for inventory in inventories:
            packets.append(_encode_holder(layout, inventory, slots, entries))
        return admission, (packets[0], packets[1]), steps
    except BaseException:
        for packet in packets:
            packet.cancel()
        raise
    finally:
        for inventory in inventories:
            inventory.cancel()
