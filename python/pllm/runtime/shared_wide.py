"""Admit split-byte or arithmetic 16-bit floors for the trusted-dealer runtime."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from time import perf_counter
from typing import cast

import numpy as np

from .shared_adaptive import (
    ADAPTIVE_BODY_LIMIT,
    ADAPTIVE_FLOOR_LIMIT,
    ADAPTIVE_KEY_LIMIT,
    allocate_short_floors,
)
from .shared_arithmetic_fss import (
    ArithmeticFssComputeParty,
    ArithmeticFssDealer,
    ArithmeticFssInventory,
    _MAX_TABLE_BYTES,
)
from .shared_boolean_comparison import BooleanComparisonInventory
from .shared_compact_fss import (
    ArithmeticComparisons,
    WIDE_ARITHMETIC_BITS,
    _PackedPointShare,
    _packed_point_keys,
    arithmetic_body_bytes,
    arithmetic_key_bytes,
    issue_packed_masks,
    packed_point_key_bytes,
)
from .shared_contraction import MatrixProduct
from .shared_dpf import (
    DpfReferenceError,
    PointKeyDealer,
    PointKeyShare,
    pack_bit_shares,
    unpack_bit_shares,
)
from .shared_dpf_native import prepare_point_keys
from .shared_dense_floor import (
    DENSE_BOOLEAN_MAX_BITS,
    _DenseBooleanShare,
    _dense_boolean_keys,
    dense_boolean_key_bytes,
)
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
from .shared_norm_probe import _IssuedMaterial, _probe_carry_schedule, prepare_exact_probe
from .shared_session import SharedPeerConnection


WIDE_TRUNCATION_METHOD = "fss_split_8x8"
PACKED_SPLIT_METHOD = "fss_split_8x8_packed_points"
PACKED_SPLIT_TWO_EXCHANGE_METHOD = "fss_split_8x8_packed_points_correlated"
DENSE_SPLIT_TWO_EXCHANGE_METHOD = "fss_split_3limb_dense_boolean_correlated"
_PACKED_SPLIT_METHODS = (PACKED_SPLIT_METHOD, PACKED_SPLIT_TWO_EXCHANGE_METHOD)
_TWO_EXCHANGE_SPLIT_METHODS = (PACKED_SPLIT_TWO_EXCHANGE_METHOD, DENSE_SPLIT_TWO_EXCHANGE_METHOD)
_SPLIT_METHODS = (WIDE_TRUNCATION_METHOD, *_PACKED_SPLIT_METHODS, DENSE_SPLIT_TWO_EXCHANGE_METHOD)
_DIRECT = "direct_arithmetic_fss"
_COMPACT = "compact_arithmetic_fss"
_COMPACT_PACKED_CONTROLS = "compact_arithmetic_fss_packed_controls"
_ARITHMETIC_DCF_METHODS = (_COMPACT, _COMPACT_PACKED_CONTROLS)
_DIRECT_METHODS = (_DIRECT, *_ARITHMETIC_DCF_METHODS)
_PACKED = "packed-point-dpf-v1"
_DENSE_BOOLEAN = "dense-boolean-floor-v1"
_SHIFT = WIDE_ARITHMETIC_BITS
PACKED_SPLIT_COMPACT_BITS = 14
PACKED_SPLIT_WIDTHS = (PACKED_SPLIT_COMPACT_BITS, _SHIFT)
_LIMB = 8
_PREDICATE_NAMES = ("low", "high", "previous")
_PREDICATES = len(_PREDICATE_NAMES)
_DENSE_PREDICATE_NAMES = ("low", "middle", "middle_equal", "high", "high_equal")
# Products of independent masks needed by middle_lt*high_eq and
# low_lt*middle_eq*high_eq, in this fixed dealer/holder order.
_DENSE_PRODUCTS = ((1, 4), (0, 2), (0, 4), (2, 4), (0, 2, 4))
_KEY_BYTES = 17 + 17 * _LIMB
_WIDE_MASK_ARRAY_BYTES = 24 + _PREDICATES * (1 + 8)
_WIDE_BYTES = _WIDE_MASK_ARRAY_BYTES + _PREDICATES * _KEY_BYTES + 24
_STAGE_KEY_LIMIT = 32 << 20


def _bit_operation(name: str) -> str:
    return f"{name}.wide.bits"


def _compose_operation(name: str) -> str:
    return f"{name}.wide.compose"


def dense_split_widths(bits: int) -> tuple[int, int, int]:
    """Balance table sizes; upper limbs each need two predicates."""
    if type(bits) is not int or bits not in PACKED_SPLIT_WIDTHS:
        raise SharedMPCError("dense split requires a 14- or 16-bit floor")
    upper = (bits - 6) // 2
    return 6, upper, upper


def _split_key_specs(bits: int, *, dense_tables: bool) -> tuple[tuple[str, int], ...]:
    if dense_tables:
        low, middle, high = dense_split_widths(bits)
        return tuple(zip(_DENSE_PREDICATE_NAMES, (low, middle, middle, high, high), strict=True))
    return tuple((name, bits // 2) for name in _PREDICATE_NAMES)


def _dense_split_digits(word: int, widths: tuple[int, int, int]) -> tuple[int, ...]:
    low, middle, high = widths
    low_digit = word & ((1 << low) - 1)
    middle_digit = (word >> low) & ((1 << middle) - 1)
    high_digit = (word >> (low + middle)) & ((1 << high) - 1)
    return low_digit, middle_digit, middle_digit, high_digit, high_digit


def _split_array_shapes(
    shape: tuple[int, ...], *, two_exchange: bool, dense_tables: bool,
) -> tuple[tuple[int, ...], tuple[int, ...] | None]:
    predicates = len(_DENSE_PREDICATE_NAMES) if dense_tables else _PREDICATES
    if dense_tables:
        return (*shape, predicates), (*shape, len(_DENSE_PRODUCTS))
    return (*shape, predicates), shape if two_exchange else None


def packed_split_key_bytes(elements: int, *, bits: int = _SHIFT, dense_tables: bool = False) -> int:
    if type(bits) is not int or bits not in PACKED_SPLIT_WIDTHS:
        raise SharedMPCError("packed split requires a 14- or 16-bit floor")
    key_size = dense_boolean_key_bytes if dense_tables else packed_point_key_bytes
    return elements * sum(key_size(width) for _, width in _split_key_specs(bits, dense_tables=dense_tables))


def packed_split_body_bytes(
    elements: int, *, bits: int = _SHIFT, two_exchange: bool = False, dense_tables: bool = False,
) -> int:
    """Logical material bytes per party, including packed keys and any triples."""
    if dense_tables and not two_exchange:
        raise SharedMPCError("dense split requires two exchanges")
    bit_shape, product_shape = _split_array_shapes((elements,), two_exchange=two_exchange, dense_tables=dense_tables)
    composition_bytes = 24 * elements if product_shape is None else 8 * prod(product_shape)
    return (
        packed_split_key_bytes(elements, bits=bits, dense_tables=dense_tables)
        + 24 * elements + 9 * prod(bit_shape) + composition_bytes
    )


def _split_payload_bytes(session_id, name, party, shape, *, two_exchange=False, dense_tables=False):
    bit_shape, _ = _split_array_shapes(shape, two_exchange=two_exchange, dense_tables=dense_tables)
    comparison_payload = max(
        (prod(bit_shape) + 7) // 8,
        ring_opening_payload_bytes(session_id, name, party, shape, multiply=False),
    )
    if two_exchange:
        return comparison_payload
    return max(
        comparison_payload,
        ring_opening_payload_bytes(session_id, _compose_operation(name), party, shape, multiply=True),
    )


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
    keys: tuple[PointKeyShare | _PackedPointShare | _DenseBooleanShare, ...]
    product_share: np.ndarray | None = None
    bits: int = _SHIFT
    dense_tables: bool = False

    @property
    def body_bytes(self) -> int:
        return (
            self.value.nbytes + self.shifted.nbytes + self.sign_bit_share.nbytes
            + self.xor_shares.nbytes + self.ring_shares.nbytes
            + sum(key.key_bytes for key in self.keys)
            + (self.product_share.nbytes if self.product_share is not None else 0)
        )

    def cancel(self) -> None:
        for key in self.keys:
            key.cancel()

    def masked_comparisons(self, opened: np.ndarray) -> tuple[int, ...]:
        results = []
        keys = iter(self.keys)
        if self.dense_tables:
            widths = dense_split_widths(self.bits)
            for word, masks in zip(opened.flat, self.xor_shares.reshape(-1, len(_DENSE_PREDICATE_NAMES)), strict=True):
                results.extend(
                    next(keys).less_than_share(digit) ^ int(mask)
                    for digit, mask in zip(_dense_split_digits(int(word), widths), masks, strict=True)
                )
            return tuple(results)
        limb = self.bits // 2
        limb_mask = (1 << limb) - 1
        for word, masks in zip(opened.flat, self.xor_shares.reshape(-1, _PREDICATES), strict=True):
            opened_low = int(word) & limb_mask
            opened_high = (int(word) >> limb) & limb_mask
            low_lt = next(keys).less_than_share(opened_low)
            high_lt = next(keys).less_than_share(opened_high)
            previous_lt = next(keys).less_than_share((opened_high - 1) & limb_mask)
            # At high == 0 the predecessor is -1, whose comparison is
            # public true. The dummy query at the maximal digit is false.
            high_eq = high_lt ^ previous_lt ^ int(opened_high == 0 and self.party == 0)
            results.extend(int(bit) ^ int(mask) for bit, mask in zip(
                (low_lt, high_lt, high_eq), masks, strict=True,
            ))
        return tuple(results)


class WidePreprocessingInventory(ArithmeticFssInventory):
    """One role's stock inventory plus split-byte masks, bound as one schedule."""

    def __init__(self, admission: ExactSessionAdmission, party: int, *, capacity: int) -> None:
        super().__init__(admission.session_id, party, capacity=capacity)
        self.wide_admission = admission
        self._floor_slots = {slot.operation_id: slot for slot in admission.slots}
        self._wide_slots = {
            name: slot for name, slot in self._floor_slots.items() if slot.method in _SPLIT_METHODS
        }
        self._wide_masks: dict[str, _WideMask] = {}
        self._in_flight: dict[str, _WideMask] = {}
        self.boolean_comparisons: BooleanComparisonInventory | None = None

    def _bind_boolean_comparisons(self, source: BooleanComparisonInventory) -> None:
        with self._lock:
            admission = self.exact_admission
            if (
                self._cancelled or self.boolean_comparisons is not None or admission is None
                or (source.session_id, source.party) != (self.session_id, self.party)
                or (source.graph_digest, source.schedule_digest) != (admission.graph_digest, admission.schedule_digest)
            ):
                raise SharedMPCError("Boolean carry comparison material differs from party admission")
            self.capacity += source.remaining
            self.boolean_comparisons = source

    def _require_space(self, operation_id: str) -> None:
        if self.exact_admission is not None or operation_id in self._wide_masks:
            raise SharedMPCError("split-byte inventory is already bound or has a duplicate operation")
        super()._require_space(operation_id)

    def _stage_wide(self, mask: _WideMask, *, for_delivery: bool = False, deferred_keys=None) -> None:
        self._require_space(mask.mask_id)
        slot = self._wide_slots.get(mask.mask_id)
        if slot is None:
            raise SharedMPCError("split-byte mask does not match its admitted slot")
        packed = slot.method in _PACKED_SPLIT_METHODS
        dense = slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
        two_exchange = slot.method in _TWO_EXCHANGE_SPLIT_METHODS
        specs = _split_key_specs(slot.bits, dense_tables=dense)
        bit_shape, product_shape = _split_array_shapes(slot.shape, two_exchange=two_exchange, dense_tables=dense)
        key_type = _DenseBooleanShare if dense else _PackedPointShare if packed else PointKeyShare
        if (
            (mask.session_id, mask.party) != (self.session_id, self.party)
            or (mask.value.shape, mask.bits) != (slot.shape, slot.bits)
            or slot.bits not in (PACKED_SPLIT_WIDTHS if packed or dense else (_SHIFT,))
            or slot.low_bits != specs[0][1]
            or mask.dense_tables != dense
            or any(array.shape != slot.shape or array.dtype != np.uint64
                   for array in (mask.value, mask.shifted, mask.sign_bit_share))
            or mask.xor_shares.shape != bit_shape or mask.xor_shares.dtype != np.uint8
            or np.any(mask.xor_shares > 1)
            or mask.ring_shares.shape != bit_shape or mask.ring_shares.dtype != np.uint64
            or len(mask.keys) != len(specs) * prod(slot.shape)
            or (mask.product_share is not None) != two_exchange
            or (mask.product_share is not None
                and (mask.product_share.shape != product_shape or mask.product_share.dtype != np.uint64))
            or any(
                type(key) is not key_type
                or (dense and key.expanded_bytes != key.key_bytes)
                or (key.session_id, key.party, key.bits, key.gate_id) != (
                     self.session_id, self.party, width, f"{slot.operation_id}.{lane}.{predicate}",
                 )
                for key, (lane, (predicate, width)) in zip(
                    mask.keys, ((lane, spec) for lane in range(prod(slot.shape)) for spec in specs), strict=True,
                )
            )
        ):
            raise SharedMPCError("split-byte mask does not match its admitted slot")
        if packed and deferred_keys is not None:
            deferred_keys.extend(mask.keys)
        elif packed:
            for key in mask.keys:
                key.prepare(for_delivery=for_delivery)
        elif not dense:
            prepare_point_keys(mask.keys)
        self._wide_masks[mask.mask_id] = mask

    def _stage_packed(self, mask: FssTruncationMaskShare, *, for_delivery: bool = False, deferred_keys=None) -> None:
        self._require_space(mask.mask_id)
        slot = self._floor_slots.get(mask.mask_id)
        if (slot is None or slot.method not in (_PACKED, _DENSE_BOOLEAN)
                or (slot.shape, slot.bits, slot.low_bits) != (mask.value.shape, mask.bits, 0)
                or mask.comparison_bits != slot.bits
                or (mask.session_id, mask.party) != (self.session_id, self.party)):
            raise SharedMPCError("packed Boolean mask does not match its admitted slot")
        dense = slot.method == _DENSE_BOOLEAN
        key_type = _DenseBooleanShare if dense else _PackedPointShare
        if any(
            type(key) is not key_type or (dense and key.expanded_bytes != key.key_bytes)
            for key in mask.comparison_keys
        ):
            raise SharedMPCError("packed Boolean key does not match its admitted encoding")
        size = mask.key_bytes
        if self._fss_key_bytes + size > self._max_fss_key_bytes:
            raise SharedMPCError("packed point key budget exceeded")
        if not dense:
            if deferred_keys is not None:
                deferred_keys.extend(mask.comparison_keys)
            else:
                for key in mask.comparison_keys:
                    key.prepare(for_delivery=for_delivery)
        self._fss_masks[mask.mask_id] = mask
        self._fss_key_bytes += size

    def _bind_wide(self, stock: ExactSessionAdmission) -> None:
        if self._wide_slots.keys() != self._wide_masks.keys():
            raise SharedMPCError("split-byte preprocessing is incomplete")
        self._seal_direct({s.operation_id for s in self.wide_admission.slots if s.method in _DIRECT_METHODS})
        # The SDK stock binder checks only its own slots. Its commitment still
        # binds the combined schedule, including every split-byte slot.
        self.bind_exact_admission(stock)

    @property
    def remaining(self) -> int:
        boolean = self.boolean_comparisons.remaining if self.boolean_comparisons is not None else 0
        return super().remaining + len(self._wide_masks) + boolean

    def _require_wide(self, operation_id: str, shape: tuple[int, ...], bits: int) -> _WideMask:
        mask = self._wide_masks.get(operation_id)
        compose = _compose_operation(operation_id)
        triple = self._triples.get(compose)
        slot = self._wide_slots.get(operation_id)
        two_exchange = slot is not None and slot.method in _TWO_EXCHANGE_SPLIT_METHODS
        valid_compose = triple is None if two_exchange else (
            triple is not None and (triple.shape, triple.triple_id) == (shape, compose)
        )
        if (
            slot is None or mask is None or (slot.shape, slot.bits) != (shape, bits)
            or (mask.value.shape, mask.bits) != (shape, bits)
            or self.exact_admission is None
            or self.exact_admission.schedule_digest != self.wide_admission.schedule_digest
            or any(key.expanded_bytes == 0 for key in mask.keys)
            or (mask.product_share is not None) != two_exchange or not valid_compose
        ):
            raise SharedMPCError("matching split-byte preprocessing is unavailable or consumed")
        return mask

    def _take_wide(self, operation_id: str, shape: tuple[int, ...], bits: int) -> _WideMask:
        with self._lock:
            mask = self._require_wide(operation_id, shape, bits)
            self._in_flight[operation_id] = self._wide_masks.pop(operation_id)
            return mask

    def _finish_wide(self, operation_id: str) -> None:
        with self._lock:
            if self._in_flight.pop(operation_id, None) is None:
                raise SharedMPCError("split-byte floor was cancelled during execution")

    def cancel(self) -> None:
        with self._lock:
            if self.boolean_comparisons is not None:
                self.boolean_comparisons.cancel()
            for masks in (self._wide_masks, self._in_flight):
                for mask in masks.values():
                    mask.cancel()
                masks.clear()
        super().cancel()


@dataclass(frozen=True, slots=True)
class WideStepPreparation:
    material: _IssuedMaterial
    entries: int
    rounds: int
    direct_floors: int
    direct_table_bytes: int
    seconds: float
    compact_key_bytes: int = 0
    packed_point_key_bytes: int = 0
    expanded_prefix_bytes: int = 0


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
    steps: tuple[WideStepPreparation, ...]


def _issue_wide(
    dealer: ReferenceDealer, slot: ExactSessionSlot, budget: int, keys: PointKeyDealer, *, packed: bool = False,
    two_exchange: bool = False, dense_tables: bool = False,
) -> tuple[_WideMask, _WideMask]:
    mask = _random_ring(slot.shape)
    choices_shape, _ = _split_array_shapes(slot.shape, two_exchange=two_exchange, dense_tables=dense_tables)
    choice_bits = (_random_ring(choices_shape) & np.uint64(1)).astype(np.uint8)
    xor0 = (_random_ring(choices_shape) & np.uint64(1)).astype(np.uint8)
    operation = slot.operation_id
    limb = slot.bits // 2
    limb_mask = (1 << limb) - 1
    specs = _split_key_specs(slot.bits, dense_tables=dense_tables)
    dense_widths = dense_split_widths(slot.bits) if dense_tables else None
    shares = tuple(dealer.split(value, f"{operation}.{name}") for name, value in (
        ("mask", mask), ("shifted", mask >> np.uint64(slot.bits)), ("sign", mask >> np.uint64(63)),
        ("choices", choice_bits.astype(np.uint64)),
    ))
    # Masked predicates open using mutually independent daBits. The dealer
    # splits each required monomial with an independent uniform ring share;
    # a holder sees neither the mask bits nor the unshared products.
    product_shares = (None, None)
    if dense_tables:
        products = np.stack([
            np.prod(choice_bits[..., indices], axis=-1, dtype=np.uint64) for indices in _DENSE_PRODUCTS
        ], axis=-1)
        product_shares = dealer.split(products, f"{operation}.choice_products")
    elif two_exchange:
        product_shares = dealer.split(choice_bits[..., 0] * choice_bits[..., 2], f"{operation}.choice_product")
    role_keys: tuple[list[PointKeyShare | _PackedPointShare | _DenseBooleanShare], ...] = ([], [])
    try:
        for index, word in enumerate(mask.flat):
            if dense_widths is None:
                low, high = int(word) & limb_mask, (int(word) >> limb) & limb_mask
                points = low, high, high
            else:
                points = _dense_split_digits(int(word), dense_widths)
            for (predicate, width), point in zip(specs, points, strict=True):
                gate = f"{operation}.{index}.{predicate}"
                if dense_tables:
                    pair = _dense_boolean_keys(
                        dealer.session_id, gate, point, width, equality=predicate.endswith("_equal"),
                    )
                elif packed:
                    pair = _packed_point_keys(keys, gate, point, width)
                else:
                    pair = keys.issue(gate, point, bits=width)
                for own_keys, key in zip(role_keys, pair, strict=True):
                    own_keys.append(key)
    except BaseException:
        for own_keys in role_keys:
            for key in own_keys:
                key.cancel()
        raise
    value, shifted, sign, ring = shares
    return tuple(
        _WideMask(dealer.session_id, operation, party, budget, value[party].values, shifted[party].values,
                  sign[party].values, xor, ring[party].values, tuple(role_keys[party]),
                  product_share=product.values if product is not None else None, bits=slot.bits, dense_tables=dense_tables)
        for party, (xor, product) in enumerate(zip((xor0, xor0 ^ choice_bits), product_shares, strict=True))
    )


def prepare_wide_session(
    session_id: str,
    graph_digest: str,
    slots: Sequence[ExactSessionSlot],
    core: Mapping[str, tuple[int, ...] | MatrixProduct],
    *,
    opened_element_budget: int = 16_384,
    max_key_bytes_per_party: int = 2 << 20,
    max_material_body_bytes_per_party: int = 8 << 20,
    direct_comparisons: bool = False,
    wide_arithmetic: bool = False,
    pack_wide_controls: bool = False,
) -> WideSessionPreparation:
    """Replace scheduled 16-bit tree floors, keep short FSS and other trees.

    Pass the stock ``hybrid_tree`` probe slots and core products. Preflight
    combined correlation and opening budgets before issuing any material.
    """
    return prepare_wide_steps(
        session_id, graph_digest, [(slots, core)], opened_element_budget=opened_element_budget,
        max_key_bytes_per_party=max_key_bytes_per_party,
        max_material_body_bytes_per_party=max_material_body_bytes_per_party,
        direct_comparisons=direct_comparisons, wide_arithmetic=wide_arithmetic, pack_wide_controls=pack_wide_controls,
    )


def prepare_wide_steps(
    session_id: str,
    graph_digest: str,
    stages: Sequence[tuple[Sequence[ExactSessionSlot], Mapping[str, tuple[int, ...] | MatrixProduct]]],
    *,
    opened_element_budget: int = 16_384,
    max_key_bytes_per_party: int = 2 << 20,
    max_material_body_bytes_per_party: int = 8 << 20,
    direct_comparisons: bool = False,
    compact_comparisons: bool = False,
    adaptive_comparisons: bool = False,
    wide_arithmetic: bool = False,
    pack_short_controls: bool = False,
    pack_wide_controls: bool = False,
    for_delivery: bool = False,
    packed_split_operations: frozenset[str] = frozenset(),
    packed_split_two_exchange: bool = False,
    dense_split_tables: bool = False,
    dense_short_tables: bool = False,
    on_delivery_step=None,
) -> WideSessionPreparation:
    """Admit the whole response, then issue and meter each step before use.

    Compact mode keeps wide floors and spends a soft key target on cheap
    single-opening short floors, with packed Boolean DPF for the remainder.
    Adaptive mode prices both direct encodings against packed Boolean DPF
    using the public replenishment cost policy.
    Wide arithmetic separately opts 16-bit slots into single-opening DCF,
    keeping the short-floor policy and the response limits independent.
    With adaptive allocation, pack_short_controls recodes only short DCF
    bodies and lets the allocator buy upgrades with the saved bytes.
    With wide arithmetic, pack_wide_controls recodes the 16-bit DCF bodies.
    Named 14- or 16-bit packed_split_operations use three packed limb predicates and one
    carry triple. packed_split_two_exchange replaces each such triple with
    one ring share of a daBit-mask product, saving one exchange.
    Dense split tables opt those two-exchange slots into three small limbs
    with independently shared predicates and carry-mask products.
    Dense short tables replace eligible adaptive two-exchange Boolean keys.
    For dealer delivery retain packed bodies until packetization or cancellation.
    The delivery hook may move each step's bodies after whole-response admission.
    """
    comparison_modes = direct_comparisons, compact_comparisons, adaptive_comparisons
    if (not 1 <= len(stages) <= 4096
             or any(type(mode) is not bool for mode in (
                 *comparison_modes, wide_arithmetic, pack_short_controls, pack_wide_controls, for_delivery,
                 packed_split_two_exchange, dense_split_tables, dense_short_tables,
             ))
             or (pack_short_controls and not adaptive_comparisons)
             or (dense_short_tables and not adaptive_comparisons)
            or (pack_wide_controls and not wide_arithmetic)
            or type(packed_split_operations) is not frozenset
            or (packed_split_operations and not wide_arithmetic)
             or (packed_split_two_exchange and not packed_split_operations)
             or (dense_split_tables and not packed_split_two_exchange)
             or (on_delivery_step is not None and (not for_delivery or not callable(on_delivery_step)))
            or sum(comparison_modes) > 1):
        raise SharedMPCError("invalid split-byte step schedule")
    stages = tuple((tuple(slots), dict(core)) for slots, core in stages)
    stock_slots = tuple(slot for slots, _ in stages for slot in slots)
    core = {name: shape for _, products in stages for name, shape in products.items()}
    if len(core) != sum(len(products) for _, products in stages):
        raise SharedMPCError("split-byte steps have colliding opening identifiers")
    if (
        type(session_id) is not str or not 0 < len(session_id.encode()) <= 128
        or type(graph_digest) is not str
        or not 1 <= len(stock_slots) <= 4096
        or type(opened_element_budget) is not int or opened_element_budget <= 0
        or type(max_key_bytes_per_party) is not int or max_key_bytes_per_party <= 0
        or type(max_material_body_bytes_per_party) is not int or max_material_body_bytes_per_party <= 0
        or len(core) > 4096
    ):
        raise SharedMPCError("split-byte session identity or limits are invalid")
    if adaptive_comparisons or wide_arithmetic:
        # Callers may tighten these limits; opt-ins never raise the default
        # response caps, including on the dealer-delivery path.
        opened_element_budget = min(opened_element_budget, ADAPTIVE_FLOOR_LIMIT)
        max_key_bytes_per_party = min(max_key_bytes_per_party, ADAPTIVE_KEY_LIMIT)
        max_material_body_bytes_per_party = min(max_material_body_bytes_per_party, ADAPTIVE_BODY_LIMIT)
    projected_dealer = ReferenceDealer(session_id, opened_element_budget=opened_element_budget)
    # Opening, shape and stage checks apply even to the stock quote. Only
    # the selected encoding is issued or charged against the aggregate cap.
    packed_comparisons = compact_comparisons or adaptive_comparisons
    if packed_comparisons or wide_arithmetic:
        projected = projected_dealer._quote_exact_session(graph_digest, stock_slots)
    else:
        projected = projected_dealer.admit_exact_session(
            graph_digest, stock_slots, max_key_bytes_per_party=max_key_bytes_per_party,
            max_material_body_bytes_per_party=max_material_body_bytes_per_party,
        )
    if any(slot.method not in ("fss", "hybrid_tree") or type(slot.shape) is not tuple for slot in stock_slots):
        raise SharedMPCError("split-byte session requires stock FSS or carry-tree slots")
    wide_slots = tuple(
        slot for slot in stock_slots if slot.bits == _SHIFT
        or (slot.bits == PACKED_SPLIT_COMPACT_BITS and slot.operation_id in packed_split_operations)
    )
    if (not wide_slots and (wide_arithmetic or not packed_comparisons)) or any(
        slot.low_bits != _LIMB for slot in wide_slots
    ):
        raise SharedMPCError("split-byte session requires a 16-bit slot or named 14-bit split with stock 8-bit limbs")
    if not packed_split_operations.issubset(slot.operation_id for slot in wide_slots):
        raise SharedMPCError("packed split operations must name scheduled 14- or 16-bit floors")
    split_slots = tuple(slot for slot in wide_slots
                        if not wide_arithmetic or slot.operation_id in packed_split_operations)
    arithmetic_slots = tuple(slot for slot in wide_slots
                             if wide_arithmetic and slot.operation_id not in packed_split_operations)
    wide_names = {slot.operation_id for slot in wide_slots}
    narrow_slots = tuple(slot for slot in stock_slots if slot.operation_id not in wide_names)
    core_elements = core_bytes = 0
    for shape in core.values():
        if isinstance(shape, MatrixProduct):
            core_elements += shape.work_elements
            core_bytes += shape.body_bytes
        else:
            lanes = _bounded_elements(_shape(shape), 1_048_576)
            core_elements += lanes
            core_bytes += 24 * lanes
    split_elements = sum(prod(slot.shape) for slot in split_slots)
    if packed_split_operations:
        split_key_sizes = tuple(
            packed_split_key_bytes(prod(slot.shape), bits=slot.bits, dense_tables=dense_split_tables)
            for slot in split_slots
        )
        split_body_bytes = sum(
            packed_split_body_bytes(prod(slot.shape), bits=slot.bits, two_exchange=packed_split_two_exchange,
                                    dense_tables=dense_split_tables)
            for slot in split_slots
        )
    else:
        split_key_sizes = tuple(prod(slot.shape) * _PREDICATES * _KEY_BYTES for slot in split_slots)
        split_body_bytes = split_elements * _WIDE_BYTES
    split_key_bytes = sum(split_key_sizes)
    packed_method = PACKED_SPLIT_TWO_EXCHANGE_METHOD if packed_split_two_exchange else PACKED_SPLIT_METHOD
    if dense_split_tables:
        packed_method = DENSE_SPLIT_TWO_EXCHANGE_METHOD
    arithmetic_elements = sum(prod(slot.shape) for slot in arithmetic_slots)
    arithmetic_bytes = sum(
        arithmetic_body_bytes(_SHIFT, prod(slot.shape), packed_controls=pack_wide_controls)
        for slot in arithmetic_slots
    )
    reserved_wide_keys = split_key_bytes + arithmetic_bytes
    reserved_wide_body = split_body_bytes + arithmetic_bytes + 24 * arithmetic_elements
    direct: set[str] = set()
    compact: set[str] = set()
    packed: set[str] = set()
    if direct_comparisons:
        # Each short table saves one exchange. Reserve wide and core material
        # first, then spend the remaining whole-response budgets cheapest first.
        tree = projected_dealer._quote_exact_session(graph_digest, wide_slots)
        spare = (
            max_key_bytes_per_party - projected.per_party_key_bytes + tree.per_party_key_bytes - reserved_wide_keys
        )
        body_spare = (max_material_body_bytes_per_party - projected.per_party_material_body_bytes
                      + tree.per_party_material_body_bytes - reserved_wide_body - core_bytes)
        candidates = []
        allocated_table_bytes = 0
        for slot in narrow_slots:
            if slot.method == "fss":
                lanes = prod(slot.shape)
                size = lanes * (8 << slot.bits)
                candidates.append((size - lanes * 17 * (1 + slot.bits), slot.operation_id, size, lanes))
        for delta, name, size, lanes in sorted(candidates):
            # Direct masks also drop the Boolean bit and ring conversion share.
            body_delta = delta - 9 * lanes
            if (delta <= max(0, spare) and body_delta <= max(0, body_spare)
                    and allocated_table_bytes + size <= _MAX_TABLE_BYTES):
                direct.add(name)
                spare -= delta
                body_spare -= body_delta
                allocated_table_bytes += size
    if compact_comparisons:
        direct, compact, packed = _compact_short_floors(
            narrow_slots, reserved_wide_keys, min(projected.per_party_key_bytes // 2, max_key_bytes_per_party),
        )
    if adaptive_comparisons:
        tree_slots = tuple(slot for slot in narrow_slots if slot.method == "hybrid_tree")
        tree_quote = projected_dealer._quote_exact_session(graph_digest, tree_slots) if tree_slots else None
        direct, compact, packed = allocate_short_floors(
            tuple(slot for slot in narrow_slots if slot.method == "fss"),
            reserved_key_bytes=reserved_wide_keys + (tree_quote.per_party_key_bytes if tree_quote else 0),
            reserved_body_bytes=(reserved_wide_body + core_bytes
                                 + (tree_quote.per_party_material_body_bytes if tree_quote else 0)),
            max_key_bytes=max_key_bytes_per_party,
            max_body_bytes=max_material_body_bytes_per_party,
            pack_short_controls=pack_short_controls,
            dense_short_tables=dense_short_tables,
        )
    dense_short = {
        slot.operation_id for slot in narrow_slots
        if dense_short_tables and slot.operation_id in packed and slot.bits <= DENSE_BOOLEAN_MAX_BITS
    }
    packed_controls = set(compact) if pack_short_controls else set()
    wide_dcf = {slot.operation_id for slot in arithmetic_slots}
    if pack_wide_controls:
        packed_controls.update(wide_dcf)
    direct |= wide_dcf
    compact |= wide_dcf
    narrow_slots = tuple(slot for slot in narrow_slots if slot.operation_id not in direct)
    direct_elements = table_bytes = compact_bytes = packed_bytes = 0
    for slot in stock_slots:
        lanes = prod(slot.shape)
        name = slot.operation_id
        if name in direct:
            direct_elements += lanes
            if name in compact:
                compact_bytes += arithmetic_body_bytes(slot.bits, lanes, packed_controls=name in packed_controls)
            else:
                table_bytes += lanes * (8 << slot.bits)
        elif name in packed:
            key_size = dense_boolean_key_bytes if name in dense_short else packed_point_key_bytes
            packed_bytes += lanes * key_size(slot.bits)
    compose_names = [_compose_operation(slot.operation_id) for slot in split_slots]
    openings = [
        *core, *(name for slot in narrow_slots for name, _ in _probe_carry_schedule(slot)),
        *(slot.operation_id for slot in stock_slots),
        *(f"{slot.operation_id}.bit" for slot in narrow_slots),
        *(_bit_operation(slot.operation_id) for slot in split_slots),
    ]
    # Keep the derived compose names reserved across both encodings.
    reserved_openings = [*openings, *compose_names]
    if not packed_split_two_exchange:
        openings = reserved_openings
    if (
        any(type(name) is not str or not 0 < len(name.encode()) <= 128 for name in reserved_openings)
        or len(set(reserved_openings)) != len(reserved_openings)
    ):
        raise SharedMPCError("split-byte session has invalid or colliding opening identifiers")
    narrow_dealer = ReferenceDealer(session_id, opened_element_budget=opened_element_budget)
    stock_narrow = tuple(slot for slot in narrow_slots if slot.operation_id not in packed)
    if stock_narrow:
        narrow = narrow_dealer.admit_exact_session(
            graph_digest, stock_narrow, max_key_bytes_per_party=max_key_bytes_per_party,
            max_material_body_bytes_per_party=max_material_body_bytes_per_party,
        )
    else:
        narrow = ExactSessionAdmission(session_id, graph_digest, "", 0, 0, ())
    packed_body = packed_bytes + 33 * sum(prod(slot.shape) for slot in narrow_slots if slot.operation_id in packed)
    direct_key_bytes = table_bytes + compact_bytes
    key_bytes = narrow.per_party_key_bytes + split_key_bytes + direct_key_bytes + packed_bytes
    body_bytes = (narrow.per_party_material_body_bytes + split_body_bytes + packed_body
                   + core_bytes + 24 * direct_elements + direct_key_bytes)
    if (
        key_bytes > max_key_bytes_per_party or body_bytes > max_material_body_bytes_per_party
        or table_bytes > _MAX_TABLE_BYTES
        or any(size > _STAGE_KEY_LIMIT for size in split_key_sizes)
    ):
        raise SharedMPCError("split-byte session exceeds aggregate or stage material budget")
    # Derive the combined digest from the already validated stock shape/operation
    # commitment, the actual replacement kernel, the core schedule and budget.
    manifest = ["pllm.wide-reference-schedule.v2", WIDE_TRUNCATION_METHOD, projected.schedule_digest,
                [(len(slots), sorted((name, shape.manifest() if isinstance(shape, MatrixProduct) else shape)
                                     for name, shape in products.items())) for slots, products in stages],
                opened_element_budget, _DIRECT, sorted(direct - compact)]
    if packed_comparisons:
        manifest.extend([_COMPACT, sorted(compact), _PACKED, sorted(packed - dense_short)])
    if dense_short:
        manifest.extend([_DENSE_BOOLEAN, sorted(dense_short)])
    if wide_arithmetic:
        manifest.extend(["pllm.wide-arithmetic-floor.v1", sorted(wide_dcf)])
    if packed_split_operations:
        manifest.extend([packed_method, sorted(packed_split_operations)])
    if packed_controls:
        manifest.extend([_COMPACT_PACKED_CONTROLS, sorted(packed_controls)])
    canonical = json.dumps(manifest, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    admitted = replace(
        projected, schedule_digest=digest, per_party_key_bytes=key_bytes,
        per_party_material_body_bytes=body_bytes,
        slots=tuple(replace(
                         slot,
                         method=_COMPACT_PACKED_CONTROLS if slot.operation_id in packed_controls else _COMPACT,
                         low_bits=0,
                     ) if slot.operation_id in wide_dcf else
                       replace(slot, method=packed_method,
                               low_bits=_split_key_specs(slot.bits, dense_tables=dense_split_tables)[0][1])
                      if slot.operation_id in packed_split_operations else
                    replace(slot, method=WIDE_TRUNCATION_METHOD) if slot.bits == _SHIFT else
                     replace(slot, method=_DENSE_BOOLEAN) if slot.operation_id in dense_short else
                     replace(slot, method=_PACKED) if slot.operation_id in packed else
                    replace(slot, method=_COMPACT_PACKED_CONTROLS) if slot.operation_id in packed_controls else
                    replace(slot, method=_COMPACT) if slot.operation_id in compact else
                    replace(slot, method=_DIRECT) if slot.operation_id in direct else slot
                    for slot in stock_slots),
    )
    entries = len(openings) - len(stock_slots) + len(direct)
    inventories = (
        WidePreprocessingInventory(admitted, 0, capacity=entries),
        WidePreprocessingInventory(admitted, 1, capacity=entries),
    )
    keys = PointKeyDealer(session_id)
    try:
        prepared_steps = []
        for index, (slots, products) in enumerate(stages):
            deferred_keys = [] if on_delivery_step is not None else None
            step = _issue_step(narrow_dealer, inventories, admitted, slots, products, direct, opened_element_budget,
                               keys, compact, packed, for_delivery, packed_controls, packed_split_operations,
                                packed_split_two_exchange, dense_split_tables, dense_short, deferred_keys)
            if on_delivery_step is not None:
                on_delivery_step(index, admitted, inventories, slots, opened_element_budget)
                # Holder delivery can proceed while the dealer expands its own
                # staged keys for the existing stock completeness checks.
                for key in deferred_keys:
                    key.prepare(for_delivery=True)
            prepared_steps.append(step)
        steps = tuple(prepared_steps)
        if (sum(step.material.body_bytes for step in steps) != body_bytes
                or sum(step.material.key_bytes for step in steps) != key_bytes
                or sum(step.rounds for step in steps) != len(openings)):
            raise SharedMPCError("split-byte step accounting differs from admission")
        for inventory in inventories:
            inventory._bind_wide(replace(
                narrow, schedule_digest=digest, slots=narrow_slots,
                per_party_key_bytes=narrow.per_party_key_bytes + packed_bytes,
                per_party_material_body_bytes=narrow.per_party_material_body_bytes + packed_body,
                total_opened_elements=sum(prod(slot.shape) for slot in narrow_slots),
            ))
            if inventory.remaining != entries:
                raise SharedMPCError("split-byte inventory differs from material admission")
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    prefix_bytes = sum(
        prod(slot.shape) * (((1 << (slot.low_bits or slot.bits)) + 7) // 8) for slot in narrow_slots
        if slot.operation_id not in dense_short
    ) + sum(prod(slot.shape) * _PREDICATES * ((1 << (slot.bits // 2)) // 8) for slot in split_slots
            if not dense_split_tables)
    return WideSessionPreparation(
        narrow_dealer, admitted, inventories, entries, len(openings), core_elements,
        sum(s.material.carry_triples for s in steps), sum(s.material.fss_keys for s in steps), prefix_bytes, steps,
    )


def _compact_short_floors(narrow_slots, wide_bytes, key_target):
    """Trade key bytes for the most single-opening floors under a soft target."""
    packed = {s.operation_id for s in narrow_slots if s.method == "fss"}
    direct, compact = set(), set()
    spare = key_target - wide_bytes
    candidates = []
    for slot in narrow_slots:
        lanes = prod(slot.shape)
        if slot.operation_id not in packed:
            spare -= lanes * 17 * (1 + (slot.low_bits or slot.bits))
            continue
        packed_size = packed_point_key_bytes(slot.bits)
        spare -= lanes * packed_size
        arithmetic = arithmetic_key_bytes(slot.bits)
        dense = 8 << slot.bits
        candidates.append((lanes * (min(arithmetic, dense) - packed_size), slot.operation_id, arithmetic < dense))
    for delta, name, use_dcf in sorted(candidates):
        if delta > max(0, spare):
            break
        spare -= delta
        packed.remove(name)
        direct.add(name)
        if use_dcf:
            compact.add(name)
    return direct, compact, packed


def _issue_step(
    dealer, inventories, admission, slots, core, direct, budget, keys, compact, packed, for_delivery, packed_controls,
    packed_split_operations, packed_split_two_exchange, dense_split_tables, dense_short, deferred_keys=None,
) -> WideStepPreparation:
    replacement = direct | packed | packed_split_operations
    narrow = tuple(s for s in slots if s.bits != _SHIFT and s.operation_id not in replacement)
    carries = dict(item for s in narrow for item in _probe_carry_schedule(s))
    began = perf_counter()
    issued = prepare_exact_probe(dealer, inventories, narrow, core, carries)
    tables = direct_count = wide_compose_count = compact_bytes = packed_bytes = 0
    expanded = sum(prod(s.shape) * (((1 << (s.low_bits or s.bits)) + 7) // 8) for s in narrow)
    for slot in slots:
        if slot.operation_id in direct:
            use_dcf = slot.operation_id in compact
            ArithmeticFssDealer._issue_direct(admission, slot, inventories, opened_element_budget=budget,
                                              compact=use_dcf, wide=slot.bits == _SHIFT)
            direct_count += 1
            for inventory, material in zip(inventories, issued, strict=True):
                mask = inventory._direct[slot.operation_id]
                comparison = mask._comparison_table
                assert comparison is not None
                if slot.operation_id in packed_controls:
                    if not isinstance(comparison, ArithmeticComparisons):
                        raise SharedMPCError("floor packing requires arithmetic comparison keys")
                    comparison._pack_controls(mask.value.size)
                size = comparison.nbytes
                material.key_bytes += size
                material.body_bytes += size + mask.value.nbytes + mask.shifted.nbytes + mask.sign_bit_share.nbytes
                material.masks += mask.value.size
                if use_dcf:
                    material.fss_keys += mask.value.size
            if use_dcf:
                compact_bytes += size
            else:
                tables += size
        elif slot.operation_id in packed:
            dense = slot.operation_id in dense_short
            mask_pair = issue_packed_masks(dealer, slot.operation_id, slot.shape, slot.bits, budget, dense_tables=dense)
            try:
                for inventory, material, mask in zip(inventories, issued, mask_pair, strict=True):
                    inventory._stage_packed(mask, for_delivery=for_delivery, deferred_keys=deferred_keys)
                    size = mask.key_bytes
                    material.body_bytes += size + sum(a.nbytes for a in (
                        mask.value, mask.shifted, mask.sign_bit_share, mask.ring_mask_share, mask.xor_mask_share,
                    ))
                    material.key_bytes += size
                    material.masks += mask.value.size
                    material.fss_keys += len(mask.comparison_keys)
                if not dense:
                    packed_bytes += size
                    expanded += len(mask.comparison_keys) * (((1 << slot.bits) + 7) // 8)
            except BaseException:
                for mask in mask_pair:
                    for key in mask.comparison_keys:
                        key.cancel()
                raise
        elif slot.bits == _SHIFT or slot.operation_id in packed_split_operations:
            use_packed = slot.operation_id in packed_split_operations
            two_exchange = use_packed and packed_split_two_exchange
            dense = use_packed and dense_split_tables
            if not dense:
                expanded += prod(slot.shape) * _PREDICATES * ((1 << (slot.bits // 2)) // 8)
            mask_pair = _issue_wide(
                dealer, slot, budget, keys, packed=use_packed, two_exchange=two_exchange, dense_tables=dense,
            )
            if use_packed and not dense:
                packed_bytes += sum(key.key_bytes for key in mask_pair[0].keys)
            try:
                triple_pair = (None, None)
                if not two_exchange:
                    triple_pair = dealer.multiplication_triples(slot.shape, _compose_operation(slot.operation_id))
                    wide_compose_count += 1
                for inventory, material, mask, triple in zip(inventories, issued, mask_pair, triple_pair, strict=True):
                    inventory._stage_wide(mask, for_delivery=for_delivery, deferred_keys=deferred_keys)
                    if triple is not None:
                        inventory.add_triple(triple.triple_id, triple)
                        material.body_bytes += triple.a.nbytes + triple.b.nbytes + triple.c.nbytes
                        material.carry_triples += triple.a.size
                    material.body_bytes += mask.body_bytes
                    material.masks += mask.value.size
                    material.fss_keys += len(mask.keys)
                    material.key_bytes += sum(key.key_bytes for key in mask.keys)
            except BaseException:
                for mask in mask_pair:
                    mask.cancel()
                raise
    elapsed = perf_counter() - began
    if issued[0] != issued[1]:
        raise SharedMPCError("unequal split-byte material")
    entries = len(slots) + len(core) + len(carries) + wide_compose_count
    return WideStepPreparation(issued[0], entries, entries + len(slots) - direct_count, direct_count, tables, elapsed,
                                compact_bytes, packed_bytes, expanded)


def _dense_split_carry(mask, public_bits, signs, comparisons):
    """Expand high_lt + high_eq*(middle_lt + middle_eq*low_lt)."""
    low, middle, middle_eq, high, high_eq = np.moveaxis(public_bits, -1, 0)
    low_share, middle_share, middle_eq_share, high_share, high_eq_share = np.moveaxis(comparisons, -1, 0)
    low_sign, middle_sign, middle_eq_sign, _, high_eq_sign = np.moveaxis(signs, -1, 0)
    middle_high, low_middle, low_high, eq_pair, all_three = np.moveaxis(mask.product_share, -1, 0)
    carry = (
        high_share + middle_share * high_eq + middle * high_eq_share + middle_sign * high_eq_sign * middle_high
        + low_share * middle_eq * high_eq + low * middle_eq_share * high_eq + low * middle_eq * high_eq_share
        + low_sign * middle_eq_sign * low_middle * high_eq + low_sign * high_eq_sign * low_high * middle_eq
        + middle_eq_sign * high_eq_sign * eq_pair * low + low_sign * middle_eq_sign * high_eq_sign * all_three
    )
    if mask.party == 0:
        carry += high + high_eq * (middle + middle_eq * low)
    return carry


class WideComputeParty(ArithmeticFssComputeParty):
    """Compute party for mixed stock, split-byte and arithmetic floors."""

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
        )
        self.preprocessing = preprocessing

    async def truncate(
        self, value: SharedTensor, operation_id: str, *, bits: int, signed_bound: int,
    ) -> SharedTensor:
        source = self.preprocessing
        peer = self.peer
        try:
            if source.boolean_comparisons is not None:
                floor = source.boolean_comparisons.lookup_truncation(operation_id)
                if floor is not None:
                    return await floor.run(self, value, bits=bits, signed_bound=signed_bound)
            if operation_id not in source._wide_slots:
                return await super().truncate(value, operation_id, bits=bits, signed_bound=signed_bound)
            runtime = self.runtime
            slot = source._wide_slots[operation_id]
            runtime._check(value)
            if type(bits) is not int or bits != slot.bits or value.shape != slot.shape:
                raise SharedMPCError("split-byte floor differs from admitted shape or shift")
            if type(signed_bound) is not int or not 0 < signed_bound < 1 << 62:
                raise SharedMPCError("exact truncation requires a strict signed gap")
            if value.scale % (1 << bits):
                raise SharedMPCError("tensor scale cannot be truncated by requested bits")
            two_exchange = slot.method in _TWO_EXCHANGE_SPLIT_METHODS
            dense = slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
            exchanges = 2 if two_exchange else 3
            elements = value.values.size
            if (
                elements > self.max_opening_elements
                or peer.stats.sent_frames + exchanges > peer.state.commitment.maximum_operations
                 or _split_payload_bytes(
                     runtime.session_id, operation_id, runtime.party, slot.shape, two_exchange=two_exchange,
                     dense_tables=dense,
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
            signs = np.uint64(1) - np.uint64(2) * public_bits
            comparisons = mask.ring_shares * signs
            if mask.product_share is not None:
                if dense:
                    carry_values = _dense_split_carry(mask, public_bits, signs, comparisons)
                else:
                    # Expand high_lt + low_lt*high_eq in the public
                    # XOR-masked bits, using the dealer-shared daBit product.
                    low, eq = public_bits[..., 0], public_bits[..., 2]
                    carry_values = (
                        comparisons[..., 1] + eq * comparisons[..., 0] + low * comparisons[..., 2]
                        + signs[..., 0] * signs[..., 2] * mask.product_share
                    )
                    if runtime.party == 0:
                        carry_values += public_bits[..., 1] + low * eq
                carry = SharedTensor(runtime.session_id, f"{operation_id}.carry", runtime.party,
                                     np.ascontiguousarray(carry_values), 1)
            else:
                if runtime.party == 0:
                    comparisons += public_bits
                low_lt, high_lt, high_eq = (
                    SharedTensor(runtime.session_id, f"{operation_id}.{label}", runtime.party,
                                 np.ascontiguousarray(comparisons[..., index]), 1)
                    for index, label in enumerate(("low_lt", "high_lt", "high_eq"))
                )
                product = await self.multiply(high_eq, low_lt, _compose_operation(operation_id))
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
