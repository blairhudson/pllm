"""Offline, trusted-test-dealer packet experiment for shared exact arithmetic."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from struct import Struct
from threading import Lock
from uuid import uuid4

import numpy as np

from .shared_dpf import (
    PointKeyShare, _Correction, _SEED_BYTES as _POINT_SEED_BYTES, pack_bit_shares, unpack_bit_shares,
)
from .shared_mpc import (
    BeaverTripleShare, ExactSessionAdmission, ExactSessionSlot, ExactTruncationMaskShare,
    FssTruncationMaskShare, ReferenceDealer, SharedMPCError,
)
from .shared_party import LocalPreprocessingInventory

_HEADER = Struct("<4s32sBBI")  # format, schedule binding, role, flags, payload length
_MAGIC = b"SCP1"
_DIGEST_BYTES = 32
_SHARE_SEED_BYTES = 32
_MAX_MASKS = 16_384
_MAX_BODY_BYTES = 8 << 20
_MAX_ENTRIES = 16_384


@dataclass(frozen=True, slots=True)
class CompactPrepFormat:
    seeded: bool = False
    packed_controls: bool = False

    def __post_init__(self) -> None:
        if type(self.seeded) is not bool or type(self.packed_controls) is not bool:
            raise SharedMPCError("compact preparation flags must be Boolean")

    @property
    def flags(self) -> int:
        return int(self.seeded) | (int(self.packed_controls) << 1)


@dataclass(frozen=True, slots=True)
class CompactPrepBytes:
    envelope_bytes: int
    share_seed_bytes: int
    share_correction_bytes: int
    dense_share_bytes: int
    point_root_bytes: int
    point_correction_bytes: int

    @property
    def encoded_bytes(self) -> int:
        return (
            self.envelope_bytes + self.share_seed_bytes + self.share_correction_bytes
            + self.dense_share_bytes + self.point_root_bytes + self.point_correction_bytes
        )


@dataclass(frozen=True, slots=True)
class ReadyPrepBytes:
    array_bytes: int
    point_key_body_bytes: int
    comparison_table_bytes: int

    @property
    def body_bytes(self) -> int:
        return self.array_bytes + self.point_key_body_bytes + self.comparison_table_bytes


@dataclass(frozen=True, slots=True)
class _Layout:
    admission: ExactSessionAdmission
    triples: tuple[tuple[str, tuple[int, ...]], ...]
    binding: bytes


class _Cursor:
    def __init__(self, payload: memoryview) -> None:
        self.remaining = payload

    def take(self, size: int) -> memoryview:
        if size > len(self.remaining):
            raise SharedMPCError("compact preparation payload is truncated")
        result, self.remaining = self.remaining[:size], self.remaining[size:]
        return result


def _read_words(cursor: _Cursor, shape: tuple[int, ...]) -> np.ndarray:
    # Copy: inventory must not keep the packet (and its seed) alive via views.
    return np.frombuffer(cursor.take(8 * prod(shape)), dtype="<u8").astype(np.uint64).reshape(shape)


def _read_boolean(cursor: _Cursor, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(cursor.take(prod(shape)), dtype=np.uint8).copy().reshape(shape)


def _word_bytes(array: np.ndarray) -> bytes:
    return array.astype("<u8", copy=False).tobytes()


def _stream(
    seed: bytes, layout: _Layout, party: int, ordinal: int, size: int,
) -> _Cursor:
    # One independent seed per holder and session; separate entries by ordinal.
    domain = layout.binding + bytes((party,)) + ordinal.to_bytes(4, "little")
    key = hmac.digest(seed, domain, "sha256")
    return _Cursor(memoryview(hashlib.shake_256(key).digest(size)))


def _mask_shapes(slot: ExactSessionSlot) -> tuple[tuple[int, ...], ...]:
    shape, bits = slot.shape, slot.bits
    if slot.method == "beaver":
        return shape, shape, shape, (*shape, bits)
    return shape, shape, shape, shape, (*shape, bits - (slot.low_bits or bits))


def _mask_arrays(
    share: ExactTruncationMaskShare | FssTruncationMaskShare,
) -> tuple[np.ndarray, ...]:
    common = share.value, share.shifted, share.sign_bit_share
    if isinstance(share, FssTruncationMaskShare):
        return (*common, share.ring_mask_share, share.high_bit_shares)
    return (*common, share.low_bit_shares)


def _random_mask_shares(
    seed: bytes, layout: _Layout, ordinal: int, slot: ExactSessionSlot,
) -> tuple[tuple[np.ndarray, ...], np.ndarray | None]:
    shapes = _mask_shapes(slot)
    bit_count = 0 if slot.method == "beaver" else prod(slot.shape)
    stream = _stream(seed, layout, 0, ordinal, 8 * sum(map(prod, shapes)) + bit_count)
    words = tuple(_read_words(stream, shape) for shape in shapes)
    bits = None if slot.method == "beaver" else _read_boolean(stream, slot.shape) & 1
    return words, bits


def _random_triple_shares(
    seed: bytes, layout: _Layout, party: int, ordinal: int, shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stream = _stream(seed, layout, party, ordinal, 24 * prod(shape))
    return _read_words(stream, shape), _read_words(stream, shape), _read_words(stream, shape)


def _encode_key(key: PointKeyShare, packed: bool) -> bytes:
    # Keep the existing roots, correction seeds and evaluator. Only recode controls.
    if packed:
        controls = tuple(bit for word in key._corrections for bit in (word.left, word.right))
        return key._seed + b"".join(word.seed for word in key._corrections) + pack_bit_shares(
            (*controls, key._final),
        )
    return key._seed + b"".join(
        word.seed + bytes((word.left | word.right << 1,)) for word in key._corrections
    ) + bytes((key._final,))


def _decode_key(
    cursor: _Cursor, session: str, gate: str, party: int, bits: int, packed: bool,
) -> PointKeyShare:
    root = cursor.take(_POINT_SEED_BYTES).tobytes()
    if packed:
        seeds = [cursor.take(_POINT_SEED_BYTES).tobytes() for _ in range(bits)]
        count = 2 * bits + 1
        controls = unpack_bit_shares(cursor.take((count + 7) // 8).tobytes(), count)
        words = [_Correction(seed, controls[2 * i], controls[2 * i + 1]) for i, seed in enumerate(seeds)]
        final = controls[-1]
    else:
        words = []
        for _ in range(bits):
            seed = cursor.take(_POINT_SEED_BYTES).tobytes()
            control = cursor.take(1)[0]
            if control > 3:
                raise SharedMPCError("compact preparation point control is invalid")
            words.append(_Correction(seed, control & 1, control >> 1))
        final = cursor.take(1)[0]
    return PointKeyShare(session, gate, party, bits, root, tuple(words), final)


def _record(layout: _Layout, party: int, encoding: CompactPrepFormat, payload: bytearray) -> bytes:
    body = _HEADER.pack(_MAGIC, layout.binding, party, encoding.flags, len(payload)) + payload
    return body + hashlib.sha256(body).digest()


def _record_cursor(record: bytes, layout: _Layout, party: int, encoding: CompactPrepFormat) -> _Cursor:
    view = memoryview(record)
    if len(view) < _HEADER.size + _DIGEST_BYTES or _HEADER.unpack_from(view) != (
        _MAGIC, layout.binding, party, encoding.flags, len(view) - _HEADER.size - _DIGEST_BYTES,
    ):
        raise SharedMPCError("compact preparation record header does not match expected role or schedule")
    if not hmac.compare_digest(hashlib.sha256(view[:-_DIGEST_BYTES]).digest(), view[-_DIGEST_BYTES:]):
        raise SharedMPCError("compact preparation record checksum is invalid")
    return _Cursor(view[_HEADER.size:-_DIGEST_BYTES])


def _expand(
    record: bytes, layout: _Layout, party: int, encoding: CompactPrepFormat,
) -> tuple[LocalPreprocessingInventory, ReadyPrepBytes]:
    admission = layout.admission
    session = admission.session_id
    cursor = _record_cursor(record, layout, party, encoding)
    seed = cursor.take(_SHARE_SEED_BYTES).tobytes() if encoding.seeded else b""
    inventory = LocalPreprocessingInventory(
        session, party, capacity=len(admission.slots) + len(layout.triples),
        max_fss_key_bytes=_MAX_BODY_BYTES,
    )
    arrays = keys = tables = 0
    try:
        for index, slot in enumerate(admission.slots):
            fss = slot.method != "beaver"
            if seed and party == 0:
                words, boolean = _random_mask_shares(seed, layout, index, slot)
            else:
                words = tuple(_read_words(cursor, shape) for shape in _mask_shapes(slot))
                boolean = _read_boolean(cursor, slot.shape) if fss else None
            arrays += sum(word.nbytes for word in words)
            value, shifted, sign, *other = words
            identity = session, slot.operation_id, party, slot.bits, admission.total_opened_elements
            if fss:
                bits = slot.low_bits or slot.bits
                point_keys = tuple(
                    _decode_key(cursor, session, f"{slot.operation_id}.{lane}", party, bits,
                                encoding.packed_controls)
                    for lane in range(prod(slot.shape))
                )
                ring, high = other
                assert boolean is not None
                mask = FssTruncationMaskShare(
                    *identity, value, shifted, sign, point_keys, boolean, ring, bits, high,
                )
                inventory.add_fss_truncation(slot.operation_id, mask)
                arrays += boolean.nbytes
                keys += mask.key_bytes
                tables += sum(key.expanded_bytes for key in point_keys)
            else:
                inventory.add_exact_truncation(
                    slot.operation_id, ExactTruncationMaskShare(*identity, value, shifted, other[0], sign),
                )
        for index, (name, shape) in enumerate(layout.triples, start=len(admission.slots)):
            if seed:
                a, b, c = _random_triple_shares(seed, layout, party, index, shape)
                if party == 1:
                    c += _read_words(cursor, shape)
            else:
                a, b, c = (_read_words(cursor, shape) for _ in range(3))
            arrays += a.nbytes + b.nbytes + c.nbytes
            inventory.add_triple(name, BeaverTripleShare(session, name, party, a, b, c))
        if cursor.remaining:
            raise SharedMPCError("compact preparation record has trailing payload")
        inventory.bind_exact_admission(admission)
        return inventory, ReadyPrepBytes(arrays, keys, tables)
    except BaseException:
        inventory.cancel()
        raise


class CompactPrepPacket:
    """A single holder's opaque record. Stage and expand only while offline."""

    def __init__(
        self, layout: _Layout, party: int, encoding: CompactPrepFormat, record: bytes,
        encoded: CompactPrepBytes,
    ) -> None:
        self.encoded = encoded
        self._layout = layout
        self._party = party
        self._encoding = encoding
        self._record: bytes | None = record
        self._inventory: LocalPreprocessingInventory | None = None
        self._ready_bytes: ReadyPrepBytes | None = None
        self._staged = False
        self._delivering = False
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("compact preparation packets cannot be copied or serialized")

    @property
    def retained_body_bytes(self) -> int:
        with self._lock:
            if self._record is not None:
                return len(self._record)
            return 0 if self._ready_bytes is None else self._ready_bytes.body_bytes

    def stage(self, session_id: str, party: int) -> None:
        """Accept delivery for the intended holder without expanding any material."""
        with self._lock:
            if self._record is None or self._staged:
                raise SharedMPCError("compact preparation record is unavailable or already staged")
            if session_id != self._layout.admission.session_id or type(party) is not int or party != self._party:
                self._record = None
                raise SharedMPCError("compact preparation delivery belongs to another party or session")
            self._staged = True

    async def deliver(
        self, session_id: str, party: int, exchange: Callable[[bytes], Awaitable[bytes]],
    ) -> None:
        """Move one encoded record over an offline test transport.

        The callback must return the bytes received at the holder. Only that
        copy is staged. Failed, cancelled and misrouted transfers burn the packet.
        """
        with self._lock:
            if self._record is None or self._staged:
                raise SharedMPCError("compact preparation record is unavailable or already staged")
            record, self._record = self._record, None
            if session_id != self._layout.admission.session_id or type(party) is not int or party != self._party:
                raise SharedMPCError("compact preparation delivery belongs to another party or session")
            self._delivering = True
        try:
            received = await exchange(record)
            if type(received) is not bytes or len(received) != len(record) or not hmac.compare_digest(received, record):
                raise SharedMPCError("compact preparation delivery changed the encoded record")
            with self._lock:
                if not self._delivering:
                    raise SharedMPCError("compact preparation delivery was cancelled")
                self._record = received
                self._staged = True
                self._delivering = False
        except BaseException:
            self.cancel()
            raise

    def _expand_record(self, record: bytes) -> tuple[LocalPreprocessingInventory, ReadyPrepBytes]:
        return _expand(record, self._layout, self._party, self._encoding)

    def prepare_offline(self) -> ReadyPrepBytes:
        """Consume the encoded record; publish READY only after complete expansion."""
        with self._lock:
            record, self._record = self._record, None
            if record is None or not self._staged:
                raise SharedMPCError("compact preparation record is unavailable or not staged")
            try:
                self._inventory, self._ready_bytes = self._expand_record(record)
            except ValueError as exc:
                raise SharedMPCError("compact preparation payload is malformed") from exc
            return self._ready_bytes

    def take_inventory(self) -> LocalPreprocessingInventory:
        """Transfer READY material once. This entry point never expands a record."""
        with self._lock:
            self._record = None
            inventory, self._inventory = self._inventory, None
            self._ready_bytes = None
            if inventory is None:
                raise SharedMPCError("compact preparation inventory is not READY or was consumed")
            return inventory

    def cancel(self) -> None:
        with self._lock:
            self._delivering = False
            self._record = None
            self._ready_bytes = None
            if self._inventory is not None:
                self._inventory.cancel()
                self._inventory = None


class CompactPreparationDealer:
    """Fresh in-process session. Deliver only one packet to each independent holder."""

    def __init__(
        self, graph_digest: str, slots: Sequence[ExactSessionSlot],
        triples: Mapping[str, tuple[int, ...]],
    ) -> None:
        if len(slots) + len(triples) > _MAX_ENTRIES:
            raise SharedMPCError("compact preparation schedule has too many entries")
        pinned = tuple(slots)
        if not pinned or any(
            type(slot) is not ExactSessionSlot or not self._valid_shape(slot.shape)
            or not self._valid_name(slot.operation_id)
            for slot in pinned
        ):
            raise SharedMPCError("compact preparation requires bounded immutable exact slots")
        masks = sum(prod(slot.shape) for slot in pinned)
        if masks > _MAX_MASKS:
            raise SharedMPCError("compact preparation masks exceed the bounded schedule")
        names = {slot.operation_id for slot in pinned}
        rows = tuple(triples.items())
        if any(not self._valid_name(name) or name in names or not self._valid_shape(shape) for name, shape in rows):
            raise SharedMPCError("compact preparation triples do not match a bounded schedule")
        if type(graph_digest) is not str:
            raise SharedMPCError("compact preparation graph digest is invalid")
        triple_bytes = 24 * sum(prod(shape) for _, shape in rows)
        dealer = ReferenceDealer(uuid4().hex, opened_element_budget=masks)
        admission = dealer.admit_exact_session(
            graph_digest, pinned, max_material_body_bytes_per_party=_MAX_BODY_BYTES,
            max_key_bytes_per_party=_MAX_BODY_BYTES,
        )
        array_and_key_bytes = sum(
            8 * sum(map(prod, _mask_shapes(slot)))
            + (0 if slot.method == "beaver" else prod(slot.shape) * (18 + 17 * (slot.low_bits or slot.bits)))
            for slot in pinned
        ) + triple_bytes
        if array_and_key_bytes > _MAX_BODY_BYTES:
            raise SharedMPCError("compact preparation exceeds the bounded material budget")
        binding = hashlib.sha256(
            b"pllm/shared-compact-preparation/v1\0" + bytes.fromhex(admission.schedule_digest)
            + json.dumps(rows, separators=(",", ":")).encode()
        ).digest()
        self._layout = _Layout(admission, rows, binding)
        self._dealer: ReferenceDealer | None = dealer
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("compact preparation dealers cannot be copied or serialized")

    @staticmethod
    def _valid_name(name: str) -> bool:
        return type(name) is str and 1 <= len(name) <= 256

    @staticmethod
    def _valid_shape(shape: tuple[int, ...]) -> bool:
        return type(shape) is tuple and 1 <= len(shape) <= 8 and all(
            type(size) is int and 1 <= size <= _MAX_BODY_BYTES // 24 for size in shape
        )

    @property
    def admission(self) -> ExactSessionAdmission:
        return self._layout.admission

    def issue(self, encoding: CompactPrepFormat) -> tuple[CompactPrepPacket, CompactPrepPacket]:
        """Issue once. The dealer is trusted with both seeds and the clear correlations."""
        if type(encoding) is not CompactPrepFormat:
            raise SharedMPCError("compact preparation format is invalid")
        with self._lock:
            dealer, self._dealer = self._dealer, None
        if dealer is None:
            raise SharedMPCError("compact preparation deal was already consumed")
        layout = self._layout
        seeds = tuple(secrets.token_bytes(_SHARE_SEED_BYTES) if encoding.seeded else b"" for _ in range(2))
        payloads = tuple(bytearray(seed) for seed in seeds)
        roots = point_corrections = 0
        mask_bytes = 0
        for index, slot in enumerate(layout.admission.slots):
            if slot.method == "beaver":
                left, right = dealer.exact_truncation_masks(slot.shape, slot.operation_id, bits=slot.bits)
            else:
                left, right = dealer.fss_truncation_masks(
                    slot.shape, slot.operation_id, bits=slot.bits, low_bits=slot.low_bits or slot.bits,
                    carry_tree=slot.method == "hybrid_tree",
                )
            left_words, right_words = _mask_arrays(left), _mask_arrays(right)
            if encoding.seeded:
                words, boolean = _random_mask_shares(seeds[0], layout, index, slot)
                correction = b"".join(
                    _word_bytes(a + b - c) for a, b, c in zip(left_words, right_words, words, strict=True)
                )
                payloads[1].extend(correction)
                mask_bytes += len(correction)
                if isinstance(left, FssTruncationMaskShare):
                    assert isinstance(right, FssTruncationMaskShare) and boolean is not None
                    payloads[1].extend((left.xor_mask_share ^ right.xor_mask_share ^ boolean).tobytes())
                    mask_bytes += boolean.nbytes
            else:
                for payload, words, share in zip(
                    payloads, (left_words, right_words), (left, right), strict=True,
                ):
                    for word in words:
                        payload.extend(_word_bytes(word))
                    if isinstance(share, FssTruncationMaskShare):
                        payload.extend(share.xor_mask_share.tobytes())
            if isinstance(left, FssTruncationMaskShare):
                assert isinstance(right, FssTruncationMaskShare)
                for party, share in enumerate((left, right)):
                    for key in share.comparison_keys:
                        encoded = _encode_key(key, encoding.packed_controls)
                        payloads[party].extend(encoded)
                        if party == 0:
                            roots += _POINT_SEED_BYTES
                            point_corrections += len(encoded) - _POINT_SEED_BYTES

        triple_corrections = 0
        for index, (name, shape) in enumerate(layout.triples, start=len(layout.admission.slots)):
            if encoding.seeded:
                a, b, c = _random_triple_shares(seeds[0], layout, 0, index, shape)
                x, y, z = _random_triple_shares(seeds[1], layout, 1, index, shape)
                correction = _word_bytes((a + x) * (b + y) - c - z)
                payloads[1].extend(correction)
                triple_corrections += len(correction)
            else:
                for payload, triple in zip(payloads, dealer.multiplication_triples(shape, name), strict=True):
                    for word in (triple.a, triple.b, triple.c):
                        payload.extend(_word_bytes(word))

        def packet(party: int) -> CompactPrepPacket:
            payload = payloads[party]
            seed_bytes = len(seeds[party])
            corrections = (mask_bytes + triple_corrections) if party == 1 else 0
            sizes = CompactPrepBytes(
                _HEADER.size + _DIGEST_BYTES, seed_bytes, corrections,
                len(payload) - seed_bytes - corrections - roots - point_corrections,
                roots, point_corrections,
            )
            return CompactPrepPacket(layout, party, encoding, _record(layout, party, encoding, payload), sizes)

        return packet(0), packet(1)
