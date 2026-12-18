"""Opt-in split-byte exact truncation for the trusted-dealer reference runtime."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import cast

import numpy as np

from .shared_dpf import (
    DpfReferenceError,
    PointKeyDealer,
    PointKeyShare,
    pack_bit_shares,
    unpack_bit_shares,
)
from .shared_dpf_native import prepare_point_keys
from .shared_mpc import (
    ExactSessionAdmission,
    ExactSessionSlot,
    FssTruncationMaskShare,
    PartyRuntime,
    ReferenceDealer,
    SharedMPCError,
    SharedTensor,
    ValueOpeningFrame,
    _bounded_elements,
    _random_ring,
    _shape,
    ring_opening_payload_bytes,
)
from .shared_norm_probe import _probe_carry_schedule, prepare_exact_probe
from .shared_party import LocalPreprocessingInventory, SharedComputeParty
from .shared_session import SharedPeerConnection


WIDE_TRUNCATION_METHOD = "fss_split_8x8"
_SHIFT = 16
_LIMB = 8
_BYTE_MASK = (1 << _LIMB) - 1
_PREDICATES = 3
_KEY_BYTES = 17 + 17 * _LIMB
_WIDE_BYTES = 24 + _PREDICATES * (1 + 8 + _KEY_BYTES) + 24
_STAGE_KEY_LIMIT = 32 << 20


def _bit_operation(name: str) -> str:
    return f"{name}.wide.bits"


def _compose_operation(name: str) -> str:
    return f"{name}.wide.compose"


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _WideMask:
    session_id: str
    mask_id: str
    party: int
    opened_element_budget: int
    value: np.ndarray
    shifted: np.ndarray
    sign_bit_share: np.ndarray
    xor_shares: np.ndarray
    ring_shares: np.ndarray
    keys: tuple[PointKeyShare, ...]
    bits: int = _SHIFT

    @property
    def body_bytes(self) -> int:
        return (
            self.value.nbytes + self.shifted.nbytes + self.sign_bit_share.nbytes
            + self.xor_shares.nbytes + self.ring_shares.nbytes
            + sum(key.key_bytes for key in self.keys)
        )

    def cancel(self) -> None:
        for key in self.keys:
            key.cancel()

    def masked_comparisons(self, opened: np.ndarray) -> tuple[int, ...]:
        results = []
        keys = iter(self.keys)
        for word, masks in zip(opened.flat, self.xor_shares.reshape(-1, _PREDICATES), strict=True):
            opened_low = int(word) & _BYTE_MASK
            opened_high = (int(word) >> _LIMB) & _BYTE_MASK
            low_lt = next(keys).less_than_share(opened_low)
            high_lt = next(keys).less_than_share(opened_high)
            previous_lt = next(keys).less_than_share((opened_high - 1) & _BYTE_MASK)
            # At high == 0 the predecessor is -1, whose comparison is
            # public true. The dummy comparison at 255 is identically zero.
            high_eq = high_lt ^ previous_lt ^ int(opened_high == 0 and self.party == 0)
            results.extend(int(bit) ^ int(mask) for bit, mask in zip(
                (low_lt, high_lt, high_eq), masks, strict=True,
            ))
        return tuple(results)


class WidePreprocessingInventory(LocalPreprocessingInventory):
    """One role's stock inventory plus split-byte masks, bound as one schedule."""

    def __init__(self, admission: ExactSessionAdmission, party: int, *, capacity: int) -> None:
        super().__init__(admission.session_id, party, capacity=capacity)
        self.wide_admission = admission
        self._wide_slots = {
            slot.operation_id: slot for slot in admission.slots if slot.method == WIDE_TRUNCATION_METHOD
        }
        self._wide_masks: dict[str, _WideMask] = {}
        self._in_flight: dict[str, _WideMask] = {}

    def _require_space(self, operation_id: str) -> None:
        if self.exact_admission is not None or operation_id in self._wide_masks:
            raise SharedMPCError("split-byte inventory is already bound or has a duplicate operation")
        super()._require_space(operation_id)

    def _stage_wide(self, mask: _WideMask) -> None:
        self._require_space(mask.mask_id)
        slot = self._wide_slots.get(mask.mask_id)
        if (
            slot is None
            or (mask.session_id, mask.party) != (self.session_id, self.party)
            or mask.value.shape != slot.shape
        ):
            raise SharedMPCError("split-byte mask does not match its admitted slot")
        prepare_point_keys(mask.keys)
        self._wide_masks[mask.mask_id] = mask

    def _bind(self, stock: ExactSessionAdmission) -> None:
        if self._wide_slots.keys() != self._wide_masks.keys():
            raise SharedMPCError("split-byte preprocessing is incomplete")
        # The SDK stock binder checks only its own slots. Its commitment still
        # binds the combined schedule, including every split-byte slot.
        self.bind_exact_admission(stock)

    @property
    def remaining(self) -> int:
        return super().remaining + len(self._wide_masks)

    def _take_wide(self, operation_id: str, shape: tuple[int, ...], bits: int) -> _WideMask:
        mask = self._wide_masks.get(operation_id)
        triple = self._triples.get(_compose_operation(operation_id))
        if (
            mask is None or (mask.value.shape, mask.bits) != (shape, bits)
            or any(key.expanded_bytes == 0 for key in mask.keys)
            or triple is None or triple.shape != shape or triple.triple_id != _compose_operation(operation_id)
        ):
            raise SharedMPCError("matching split-byte preprocessing is unavailable or consumed")
        self._in_flight[operation_id] = self._wide_masks.pop(operation_id)
        return mask

    def _finish_wide(self, operation_id: str) -> None:
        if self._in_flight.pop(operation_id, None) is None:
            raise SharedMPCError("split-byte floor was cancelled during execution")

    def cancel(self) -> None:
        for masks in (self._wide_masks, self._in_flight):
            for mask in masks.values():
                mask.cancel()
            masks.clear()
        super().cancel()


@dataclass(frozen=True, slots=True)
class WideSessionPreparation:
    """Local dealer result. Give each online party only its respective inventory."""

    dealer: ReferenceDealer
    admission: ExactSessionAdmission
    inventories: tuple[WidePreprocessingInventory, WidePreprocessingInventory]
    inventory_entries_per_party: int
    dependent_duplex_rounds: int
    core_triples_per_party: int
    carry_triples_per_party: int
    fss_keys_per_party: int
    expanded_prefix_bytes_per_party: int


def _issue_wide(
    dealer: ReferenceDealer, slot: ExactSessionSlot, budget: int, keys: PointKeyDealer,
) -> tuple[_WideMask, _WideMask]:
    mask = _random_ring(slot.shape)
    choices_shape = (*slot.shape, _PREDICATES)
    choice_bits = (_random_ring(choices_shape) & np.uint64(1)).astype(np.uint8)
    xor0 = (_random_ring(choices_shape) & np.uint64(1)).astype(np.uint8)
    operation = slot.operation_id
    shares = tuple(dealer.split(value, f"{operation}.{name}") for name, value in (
        ("mask", mask), ("shifted", mask >> np.uint64(_SHIFT)), ("sign", mask >> np.uint64(63)),
        ("choices", choice_bits.astype(np.uint64)),
    ))
    role_keys: tuple[list[PointKeyShare], list[PointKeyShare]] = ([], [])
    try:
        for index, word in enumerate(mask.flat):
            low, high = int(word) & _BYTE_MASK, (int(word) >> _LIMB) & _BYTE_MASK
            for predicate, point in zip(("low", "high", "previous"), (low, high, high), strict=True):
                pair = keys.issue(f"{operation}.{index}.{predicate}", point, bits=_LIMB)
                for own_keys, key in zip(role_keys, pair, strict=True):
                    own_keys.append(key)
    except BaseException:
        for own_keys in role_keys:
            for key in own_keys:
                key.cancel()
        raise
    value, shifted, sign, ring = shares
    return (
        _WideMask(dealer.session_id, operation, 0, budget, value[0].values, shifted[0].values,
                  sign[0].values, xor0, ring[0].values, tuple(role_keys[0])),
        _WideMask(dealer.session_id, operation, 1, budget, value[1].values, shifted[1].values,
                  sign[1].values, xor0 ^ choice_bits, ring[1].values, tuple(role_keys[1])),
    )


def prepare_wide_session(
    session_id: str,
    graph_digest: str,
    slots: Sequence[ExactSessionSlot],
    core: Mapping[str, tuple[int, ...]],
    *,
    opened_element_budget: int = 16_384,
    max_key_bytes_per_party: int = 2 << 20,
    max_material_body_bytes_per_party: int = 8 << 20,
) -> WideSessionPreparation:
    """Replace scheduled 16-bit tree floors, keep short FSS and other trees.

    Pass the stock ``hybrid_tree`` probe slots and core products. Preflight
    combined correlation and opening budgets before issuing any material.
    """
    if (
        type(session_id) is not str or not 0 < len(session_id.encode()) <= 128
        or type(graph_digest) is not str
        or not 1 <= len(slots) <= 4096
        or type(opened_element_budget) is not int or opened_element_budget <= 0
        or type(max_key_bytes_per_party) is not int or max_key_bytes_per_party <= 0
        or type(max_material_body_bytes_per_party) is not int or max_material_body_bytes_per_party <= 0
        or len(core) > 4096
    ):
        raise SharedMPCError("split-byte session identity or limits are invalid")
    stock_slots = tuple(slots)
    projected_dealer = ReferenceDealer(session_id, opened_element_budget=opened_element_budget)
    projected = projected_dealer.admit_exact_session(
        graph_digest, stock_slots, max_key_bytes_per_party=max_key_bytes_per_party,
        max_material_body_bytes_per_party=max_material_body_bytes_per_party,
    )
    if any(slot.method not in ("fss", "hybrid_tree") or type(slot.shape) is not tuple for slot in stock_slots):
        raise SharedMPCError("split-byte session requires stock FSS or carry-tree slots")
    wide_slots = tuple(slot for slot in stock_slots if slot.bits == _SHIFT)
    if not wide_slots or any(slot.low_bits != _LIMB for slot in wide_slots):
        raise SharedMPCError("split-byte session requires a 16-bit slot with 8-bit limbs")
    narrow_slots = tuple(slot for slot in stock_slots if slot.bits != _SHIFT)
    narrow_carries = dict(item for slot in narrow_slots for item in _probe_carry_schedule(slot))
    wide_carries = {_compose_operation(slot.operation_id): slot.shape for slot in wide_slots}
    core = dict(core)
    openings = [
        *core, *wide_carries, *(name for slot in narrow_slots for name, _ in _probe_carry_schedule(slot)),
        *(slot.operation_id for slot in stock_slots),
        *(f"{slot.operation_id}.bit" for slot in narrow_slots),
        *(_bit_operation(slot.operation_id) for slot in wide_slots),
    ]
    if (
        any(type(name) is not str or not 0 < len(name.encode()) <= 128 for name in openings)
        or len(set(openings)) != len(openings)
    ):
        raise SharedMPCError("split-byte session has invalid or colliding opening identifiers")
    core_elements = sum(_bounded_elements(_shape(shape), 1_048_576) for shape in core.values())
    narrow_dealer = ReferenceDealer(session_id, opened_element_budget=opened_element_budget)
    if narrow_slots:
        narrow = narrow_dealer.admit_exact_session(
            graph_digest, narrow_slots, max_key_bytes_per_party=max_key_bytes_per_party,
            max_material_body_bytes_per_party=max_material_body_bytes_per_party,
        )
    else:
        narrow = ExactSessionAdmission(session_id, graph_digest, "", 0, 0, ())
    wide_elements = sum(prod(slot.shape) for slot in wide_slots)
    wide_keys = _PREDICATES * wide_elements
    key_bytes = narrow.per_party_key_bytes + wide_keys * _KEY_BYTES
    body_bytes = narrow.per_party_material_body_bytes + wide_elements * _WIDE_BYTES + 24 * core_elements
    if (
        key_bytes > max_key_bytes_per_party or body_bytes > max_material_body_bytes_per_party
        or any(prod(slot.shape) * _PREDICATES * _KEY_BYTES > _STAGE_KEY_LIMIT for slot in wide_slots)
    ):
        raise SharedMPCError("split-byte session exceeds aggregate or stage material budget")
    # Derive the combined digest from the already validated stock shape/operation
    # commitment, the actual replacement kernel, the core schedule and budget.
    canonical = json.dumps(
        ["pllm.wide-reference-schedule.v1", WIDE_TRUNCATION_METHOD, projected.schedule_digest,
         sorted(core.items()), opened_element_budget], separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    admitted = replace(
        projected, schedule_digest=digest, per_party_key_bytes=key_bytes,
        per_party_material_body_bytes=body_bytes,
        slots=tuple(replace(slot, method=WIDE_TRUNCATION_METHOD) if slot.bits == _SHIFT else slot
                    for slot in stock_slots),
    )
    entries = len(openings) - len(stock_slots)
    inventories = (
        WidePreprocessingInventory(admitted, 0, capacity=entries),
        WidePreprocessingInventory(admitted, 1, capacity=entries),
    )
    keys = PointKeyDealer(session_id)
    try:
        issued = prepare_exact_probe(narrow_dealer, inventories, narrow_slots, core, narrow_carries)
        wide_bodies = [0, 0]
        for slot in wide_slots:
            mask_pair = _issue_wide(narrow_dealer, slot, opened_element_budget, keys)
            try:
                triple_pair = narrow_dealer.multiplication_triples(slot.shape, _compose_operation(slot.operation_id))
                for index, (inventory, mask, triple) in enumerate(zip(
                    inventories, mask_pair, triple_pair, strict=True,
                )):
                    inventory._stage_wide(mask)
                    inventory.add_triple(triple.triple_id, triple)
                    wide_bodies[index] += mask.body_bytes + triple.a.nbytes + triple.b.nbytes + triple.c.nbytes
            except BaseException:
                for mask in mask_pair:
                    mask.cancel()
                raise
        for index, (inventory, material) in enumerate(zip(inventories, issued, strict=True)):
            inventory._bind(replace(narrow, schedule_digest=digest))
            if material.body_bytes + wide_bodies[index] != body_bytes or inventory.remaining != entries:
                raise SharedMPCError("split-byte inventory differs from material admission")
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    prefix_bytes = sum(
        prod(slot.shape) * (((1 << (slot.low_bits or slot.bits)) + 7) // 8) for slot in narrow_slots
    ) + wide_keys * (1 << _LIMB) // 8
    return WideSessionPreparation(
        narrow_dealer, admitted, inventories, entries, len(openings), core_elements,
        issued[0].carry_triples + wide_elements, issued[0].fss_keys + wide_keys, prefix_bytes,
    )


class WideComputeParty(SharedComputeParty):
    """Existing compute party with an opt-in three-exchange 16-bit floor."""

    def __init__(
        self,
        runtime: PartyRuntime,
        peer: SharedPeerConnection,
        preprocessing: WidePreprocessingInventory,
        *,
        max_opening_elements: int,
    ) -> None:
        super().__init__(
            runtime, peer, preprocessing, max_opening_elements=max_opening_elements,
            truncation="fss_lowbits_tree_highbits",
        )
        self.preprocessing = preprocessing

    async def multiply(self, left: SharedTensor, right: SharedTensor, operation_id: str) -> SharedTensor:
        try:
            return await super().multiply(left, right, operation_id)
        except BaseException as exc:
            self.preprocessing.cancel()
            self.peer.state.abort(f"split-byte session multiplication failed: {type(exc).__name__}")
            raise

    async def truncate(
        self, value: SharedTensor, operation_id: str, *, bits: int, signed_bound: int,
    ) -> SharedTensor:
        source = self.preprocessing
        peer = self.peer
        try:
            if operation_id not in source._wide_slots:
                return await super().truncate(value, operation_id, bits=bits, signed_bound=signed_bound)
            runtime = self.runtime
            slot = source._wide_slots[operation_id]
            runtime._check(value)
            if type(bits) is not int or bits != _SHIFT or value.shape != slot.shape:
                raise SharedMPCError("split-byte floor differs from admitted shape or shift")
            if type(signed_bound) is not int or not 0 < signed_bound < 1 << 62:
                raise SharedMPCError("exact truncation requires a strict signed gap")
            if value.scale % (1 << bits):
                raise SharedMPCError("tensor scale cannot be truncated by requested bits")
            compose = _compose_operation(operation_id)
            elements = value.values.size
            if (
                elements > self.max_opening_elements
                or peer.stats.sent_frames + 3 > peer.state.commitment.maximum_operations
                or max(
                    (_PREDICATES * elements + 7) // 8,
                    ring_opening_payload_bytes(runtime.session_id, operation_id, runtime.party, slot.shape,
                                               multiply=False),
                    ring_opening_payload_bytes(runtime.session_id, compose, runtime.party, slot.shape,
                                               multiply=True),
                ) > peer.max_payload_bytes
            ):
                raise SharedMPCError("split-byte floor exceeds peer opening or operation limit")

            await peer.handshake()
            mask = source._take_wide(operation_id, value.shape, bits)
            # These SDK methods use only the shared exact-mask fields (value,
            # shifted, sign, bits and admission metadata), never carry fields.
            state, local = runtime.begin_exact_truncate(
                value, cast(FssTruncationMaskShare, mask), operation_id, signed_bound=signed_bound,
            )
            remote = ValueOpeningFrame.unpack(
                await peer.exchange("truncate.wide.open", operation_id, local.pack()),
                max_elements=self.max_opening_elements,
            )
            opened = runtime._open_exact(state, local, remote)
            comparison = mask.masked_comparisons(opened)
            packed = pack_bit_shares(comparison)
            remote_bits = unpack_bit_shares(
                await peer.exchange("truncate.wide.bits", _bit_operation(operation_id), packed),
                len(comparison),
            )
            runtime.stats.uploaded_bytes += len(packed)
            runtime.stats.downloaded_bytes += len(packed)
            public_bits = np.fromiter(
                (a ^ b for a, b in zip(comparison, remote_bits, strict=True)), dtype=np.uint64,
            ).reshape(mask.ring_shares.shape)
            # If u = predicate XOR daBit, predicate = u + daBit - 2*u*daBit.
            comparisons = mask.ring_shares * (np.uint64(1) - np.uint64(2) * public_bits)
            if runtime.party == 0:
                comparisons += public_bits
            low_lt, high_lt, high_eq = (
                SharedTensor(runtime.session_id, f"{operation_id}.{label}", runtime.party,
                             np.ascontiguousarray(comparisons[..., index]), 1)
                for index, label in enumerate(("low_lt", "high_lt", "high_eq"))
            )
            product = await self.multiply(high_eq, low_lt, compose)
            carry = runtime.add(high_lt, product, f"{operation_id}.carry")
            result = runtime.finish_exact_truncate(state, opened, carry, f"{operation_id}.result")
            source._finish_wide(operation_id)
            return result
        except BaseException as exc:
            source.cancel()
            peer.state.abort(f"split-byte truncation failed: {type(exc).__name__}")
            if isinstance(exc, DpfReferenceError):
                raise SharedMPCError("split-byte comparison opening or key is invalid") from exc
            raise
