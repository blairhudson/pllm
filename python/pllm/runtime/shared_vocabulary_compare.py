"""Opt-in batched radix comparison for the test-dealer vocabulary tournament."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import prod
from time import perf_counter
from typing import cast

import numpy as np

from .shared_compact_fss import ArithmeticComparisons, arithmetic_key_bytes, issue_arithmetic_comparisons
from .shared_mpc import (
    ExactSessionAdmission, ExactTruncationMaskShare, ReferenceDealer, SharedMPCError,
    SharedTensor, ValueOpeningFrame, _random_ring, ring_opening_payload_bytes,
)
from .shared_norm_probe import _IssuedMaterial, exact_probe_schedule, prepare_exact_probe
from .shared_party import LocalPreprocessingInventory, SharedComputeParty


_LIMB_BITS = 10  # Existing compact arithmetic FSS domain limit.
_OPENING_LIMIT = 16_384
_PAYLOAD_LIMIT = 128 << 10
_KEY_LIMIT = 2 << 20
_BODY_LIMIT = 8 << 20


@dataclass(frozen=True, slots=True)
class VocabularyComparison:
    operation: str
    shape: tuple[int, int]
    bits: int
    plan_digest: str

    def __post_init__(self) -> None:
        if (
            type(self.operation) is not str or not 0 < len(self.operation.encode()) <= 112
            or type(self.shape) is not tuple or len(self.shape) != 2
            or type(self.shape[0]) is not int or not 1 <= self.shape[0] <= 128
            or type(self.shape[1]) is not int or self.shape[1] != 1
            or type(self.bits) is not int or not 1 <= self.bits <= 62
            or type(self.plan_digest) is not str or len(self.plan_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.plan_digest)
        ):
            raise SharedMPCError("invalid vocabulary comparison slot")

    @property
    def limbs(self) -> tuple[int, ...]:
        return tuple(min(_LIMB_BITS, self.bits - offset) for offset in range(0, self.bits, _LIMB_BITS))

    def carries(self) -> dict[str, tuple[int, ...]]:
        slots = {}
        nodes = len(self.limbs)
        while nodes > 1:
            pairs = nodes // 2
            # First segment contains the least significant limb: its
            # incoming borrow is zero, so its propagate bit is unused.
            slots[f"{self.operation}.radix.{len(slots)}"] = (2 * pairs - 1, *self.shape)
            nodes -= pairs
        return slots

    def check_openings(self, session: str, party: int, elements: int, payload: int) -> None:
        for name, shape in ((self.operation, self.shape), *self.carries().items()):
            if prod(shape) > elements or ring_opening_payload_bytes(
                session, name, party, shape, multiply=name != self.operation,
            ) > payload:
                raise SharedMPCError("vocabulary comparison exceeds peer opening limits")

    def quote(self) -> _IssuedMaterial:
        lanes = prod(self.shape)
        keys = self.limbs + self.limbs[1:]
        key_bytes = lanes * sum(map(arithmetic_key_bytes, keys))
        return _IssuedMaterial(masks=lanes, fss_keys=lanes * len(keys), key_bytes=key_bytes,
                               body_bytes=key_bytes + 24 * lanes)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class _ComparisonMask:
    session_id: str
    mask_id: str
    party: int
    bits: int
    opened_element_budget: int
    value: np.ndarray
    shifted: np.ndarray
    sign_bit_share: np.ndarray
    less: tuple[ArithmeticComparisons, ...]
    predecessor: tuple[ArithmeticComparisons, ...]

    def cancel(self) -> None:
        for key in (*self.less, *self.predecessor):
            key.cancel()


class FastVocabularyInventory(LocalPreprocessingInventory):
    """One holder's stock decoder inventory plus one-use vocabulary comparisons."""

    def __init__(self, session_id: str, party: int, *, capacity: int):
        super().__init__(session_id, party, capacity=capacity, max_fss_key_bytes=_KEY_LIMIT)
        self._comparisons: dict[VocabularyComparison, _ComparisonMask] = {}
        self._in_flight: dict[VocabularyComparison, _ComparisonMask] = {}

    @property
    def remaining(self) -> int:
        return super().remaining + len(self._comparisons)

    def __reduce_ex__(self, _):
        raise TypeError("vocabulary inventories cannot be copied or serialized")

    def cancel(self) -> None:
        for pending in (self._comparisons, self._in_flight):
            for mask in pending.values():
                mask.cancel()
            pending.clear()
        super().cancel()

    def check_comparisons(self, party: SharedComputeParty, slots: tuple[VocabularyComparison, ...]) -> None:
        peer = party.peer
        admission = self.exact_admission
        if (
            party.truncation_method == "probabilistic" or admission is None
            or (admission.session_id, admission.graph_digest, admission.schedule_digest) != (
                peer.state.commitment.session_id, peer.state.commitment.graph_fingerprint,
                peer.state.commitment.schedule_digest,
            )
        ):
            raise SharedMPCError("fast vocabulary comparison lacks a peer-bound admission")
        if party.preprocessing is not self or self._cancelled or any(s not in self._comparisons for s in slots):
            raise SharedMPCError("fast vocabulary comparison material is incomplete")
        for slot in slots:
            slot.check_openings(self.session_id, self.party, party.max_opening_elements, peer.max_payload_bytes)
            for name, dims in slot.carries().items():
                triple = self._triples.get(name)
                if triple is None or (triple.triple_id, triple.shape) != (name, dims):
                    raise SharedMPCError("fast vocabulary carry material is incomplete")

    async def floor(
        self, party: SharedComputeParty, value: SharedTensor, slot: VocabularyComparison, *, signed_bound: int,
    ) -> SharedTensor:
        """One masked opening, then a balanced borrow tree over arithmetic limb shares."""
        runtime, peer = party.runtime, party.peer
        mask = None
        try:
            self.check_comparisons(party, (slot,))
            mask = self._comparisons.pop(slot)
            self._in_flight[slot] = mask
            # Only the structural exact-mask fields are used here; radix
            # DCF keys replace stock exact/FSS carry material.
            state, local = runtime.begin_exact_truncate(
                value, cast(ExactTruncationMaskShare, mask), slot.operation, signed_bound=signed_bound,
            )
            remote = ValueOpeningFrame.unpack(
                await peer.exchange("vocabulary.fss.open", slot.operation, local.pack()),
                max_elements=party.max_opening_elements,
            )
            if self._cancelled:
                raise SharedMPCError("fast vocabulary comparison was cancelled")
            peer.state.channel_id
            opened = runtime._open_exact(state, local, remote)
            generates, propagates = [], [None]
            offset = 0
            for index, (width, key) in enumerate(zip(slot.limbs, mask.less, strict=True)):
                limit = np.uint64((1 << width) - 1)
                digit = ((opened >> np.uint64(offset)) & limit).ravel()
                less = key.compare_once(digit)
                generates.append(less.reshape(slot.shape))
                if index:
                    # [c-1 < r] - [c < r] = [c == r]. At c=0,
                    # replace the dummy query at the maximal digit with 1.
                    prior = mask.predecessor[index - 1].compare_once((digit - np.uint64(1)) & limit)
                    if self.party == 0:
                        prior += digit == 0
                    propagates.append((prior - less).reshape(slot.shape))
                offset += width

            def share(name: str, values: np.ndarray) -> SharedTensor:
                return SharedTensor(self.session_id, name, self.party, np.ascontiguousarray(values), 1)

            for name in slot.carries():
                higher = propagates[1::2]
                pairs = len(higher)
                # A higher segment maps b to G_hi + P_hi*b. Compose
                # all adjacent segments in one packed Beaver exchange.
                right = generates[:2 * pairs:2] + propagates[2:2 * pairs:2]
                result = (await party.multiply(
                    share(f"{name}.left", np.stack(higher + higher[1:])),
                    share(f"{name}.right", np.stack(right)), name,
                )).values
                if self._cancelled:
                    raise SharedMPCError("fast vocabulary comparison was cancelled")
                generates = [
                    high + carry for high, carry in zip(generates[1::2], result[:pairs], strict=True)
                ] + generates[2 * pairs:]
                propagates = [None, *result[pairs:], *propagates[2 * pairs:]]
            return runtime.finish_exact_truncate(
                state, opened, share(f"{slot.operation}.borrow", generates[0]), f"{slot.operation}.result",
            )
        except BaseException as exc:
            peer.state.abort(f"fast vocabulary comparison failed: {type(exc).__name__}")
            self.cancel()
            raise
        finally:
            if mask is not None:
                self._in_flight.pop(slot, None)
                mask.cancel()


def _issue_comparison(
    dealer: ReferenceDealer, inventories: tuple[FastVocabularyInventory, ...], slot: VocabularyComparison,
) -> None:
    clear = _random_ring(slot.shape)
    fields = tuple(dealer.split(word, slot.operation) for word in (clear, clear >> slot.bits, clear >> 63))
    less, previous = [], []
    offset = 0
    try:
        for width in slot.limbs:
            digit = (clear >> offset) & np.uint64((1 << width) - 1)
            less.append(issue_arithmetic_comparisons(digit, width))
            if offset:
                previous.append(issue_arithmetic_comparisons(digit, width))
            offset += width
        for role, inventory in enumerate(inventories):
            inventory._require_space(slot.operation)
            inventory._comparisons[slot] = _ComparisonMask(
                dealer.session_id, slot.operation, role, slot.bits, _OPENING_LIMIT,
                *(pair[role].values for pair in fields),
                tuple(pair[role] for pair in less), tuple(pair[role] for pair in previous),
            )
    except BaseException:
        for pair in (*less, *previous):
            for keys in pair:
                keys.cancel()
        raise


@dataclass(frozen=True, slots=True)
class VocabularyPreparedStep:
    material: _IssuedMaterial
    entries: int
    rounds: int
    seconds: float
    comparison_key_bytes: int


def _admit_fast_vocabulary_steps(
    dealer: ReferenceDealer,
    graph_digest: str,
    stages: Sequence[tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]],
    comparisons: Sequence[tuple[VocabularyComparison, ...]],
):
    """Bind and price a schedule before producing any correlated material."""
    if (dealer.opened_element_budget != _OPENING_LIMIT or not 1 <= len(stages) <= 4096
            or len(stages) != len(comparisons)):
        raise SharedMPCError("fast vocabulary requires standard whole-session opening limits")

    session = dealer.session_id
    issued_stages = []
    stock_slots = []
    names = []
    core_elements = 0
    masks = 0
    key_bytes = 0
    entries = 0
    for (floors, core), fast in zip(stages, comparisons, strict=True):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        radix = {name: shape for slot in fast for name, shape in slot.carries().items()}
        if carries.keys() & (core.keys() | radix.keys()) or core.keys() & radix.keys():
            raise SharedMPCError("fast vocabulary opening identifiers collide")
        for slot in fast:
            slot.check_openings(session, 0, _OPENING_LIMIT, _PAYLOAD_LIMIT)
        stock_slots.extend(slots)
        names.extend((*core, *carries, *radix, *(s.operation_id for s in slots), *(s.operation for s in fast),
                      *(f"{s.operation_id}.bit" for s in slots)))
        core_elements += sum(map(prod, (*core.values(), *radix.values())))
        quotes = tuple(slot.quote() for slot in fast)
        masks += sum(q.masks for q in quotes)
        key_bytes += sum(q.key_bytes for q in quotes)
        entries += len(core) + len(carries) + len(radix) + len(slots) + len(fast)
        issued_stages.append((slots, carries, core, radix, fast, quotes))
    if (not masks or not entries or len(names) > 4096 or len(names) != len(set(names))
            or any(type(name) is not str or not 0 < len(name.encode()) <= 128 for name in names)):
        raise SharedMPCError("invalid or colliding fast vocabulary schedule")
    reserved_body = key_bytes + 24 * (masks + core_elements)
    if key_bytes > _KEY_LIMIT or reserved_body > _BODY_LIMIT or masks > _OPENING_LIMIT:
        raise SharedMPCError(
            "fast vocabulary exceeds aggregate preprocessing budget before stock floors: "
            f"{key_bytes}/{_KEY_LIMIT} key bytes, {reserved_body}/{_BODY_LIMIT} body bytes, "
            f"{masks}/{_OPENING_LIMIT} masks per party"
        )
    if stock_slots:
        stock = dealer.admit_exact_session(graph_digest, stock_slots, max_key_bytes_per_party=_KEY_LIMIT,
                                          max_material_body_bytes_per_party=_BODY_LIMIT)
    else:
        if len(graph_digest) != 64 or any(c not in "0123456789abcdef" for c in graph_digest):
            raise SharedMPCError("invalid fast vocabulary graph digest")
        stock = ExactSessionAdmission(session, graph_digest, "", 0, 0, ())
    if (stock.total_opened_elements + masks > _OPENING_LIMIT
            or stock.per_party_key_bytes + key_bytes > _KEY_LIMIT
            or stock.per_party_material_body_bytes + reserved_body > _BODY_LIMIT):
        raise SharedMPCError(
            "fast vocabulary exceeds aggregate preprocessing budget with stock floors: "
            f"{stock.per_party_key_bytes + key_bytes}/{_KEY_LIMIT} key bytes, "
            f"{stock.per_party_material_body_bytes + reserved_body}/{_BODY_LIMIT} body bytes, "
            f"{stock.total_opened_elements + masks}/{_OPENING_LIMIT} masks per party"
        )
    manifest = [
        "pllm.vocabulary_radix_fss.v1", session, graph_digest, stock.schedule_digest, _OPENING_LIMIT, _LIMB_BITS,
        [[[(s.operation, s.shape, s.bits, s.plan_digest) for s in fast], sorted(core.items())]
         for _, _, core, _, fast, _ in issued_stages],
    ]
    digest = hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()
    admission = replace(
        stock, schedule_digest=digest, total_opened_elements=stock.total_opened_elements + masks,
        per_party_key_bytes=stock.per_party_key_bytes + key_bytes,
        per_party_material_body_bytes=stock.per_party_material_body_bytes + reserved_body,
    )
    return admission, issued_stages, entries, len(names)


def prepare_fast_vocabulary_steps(
    dealer: ReferenceDealer,
    graph_digest: str,
    stages: Sequence[tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]],
    comparisons: Sequence[tuple[VocabularyComparison, ...]],
) -> tuple[ExactSessionAdmission, tuple[FastVocabularyInventory, ...], tuple[VocabularyPreparedStep, ...]]:
    """Admit and issue stock layer material plus compact vocabulary slots offline.

    ``stages`` uses the normal (floors, products) SDK schedule; ``comparisons``
    has one tuple of vocabulary slots per stage. Use a fresh test dealer with
    the standard opening budget and distribute only the corresponding
    inventory to each holder.
    """
    admission, inventories, steps = _issue_fast_vocabulary_steps(
        dealer, _admit_fast_vocabulary_steps(dealer, graph_digest, stages, comparisons),
    )
    try:
        for inventory in inventories:
            inventory.bind_exact_admission(admission)
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    return admission, inventories, steps


def _issue_fast_vocabulary_steps(
    dealer: ReferenceDealer, admitted, inventory_type: type[FastVocabularyInventory] = FastVocabularyInventory,
) -> tuple[ExactSessionAdmission, tuple[FastVocabularyInventory, ...], tuple[VocabularyPreparedStep, ...]]:
    admission, issued_stages, entries, rounds = admitted
    inventories = tuple(
        inventory_type(dealer.session_id, party, capacity=entries) for party in (0, 1)
    )
    steps = []
    try:
        for slots, carries, core, radix, fast, quotes in issued_stages:
            began = perf_counter()
            a, b = prepare_exact_probe(dealer, inventories, slots, core | radix, carries)
            if a != b:
                raise SharedMPCError("fast vocabulary issued asymmetric material")
            radix_elements = sum(map(prod, radix.values()))
            a.core_triples -= radix_elements
            a.carry_triples += radix_elements
            for slot, quote in zip(fast, quotes, strict=True):
                _issue_comparison(dealer, inventories, slot)
                a.masks += quote.masks
                a.fss_keys += quote.fss_keys
                a.key_bytes += quote.key_bytes
                a.body_bytes += quote.body_bytes
            count = len(slots) + len(carries) + len(core) + len(radix) + len(fast)
            steps.append(VocabularyPreparedStep(a, count, count + len(slots), perf_counter() - began,
                                                sum(q.key_bytes for q in quotes)))
        if (sum(s.material.body_bytes for s in steps) != admission.per_party_material_body_bytes
                or sum(s.material.key_bytes for s in steps) != admission.per_party_key_bytes
                or sum(s.rounds for s in steps) != rounds):
            raise SharedMPCError("fast vocabulary material differs from admission")
    except BaseException:
        for inventory in inventories:
            inventory.cancel()
        raise
    return admission, inventories, tuple(steps)
