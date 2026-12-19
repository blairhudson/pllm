"""Experimental exact fusion for the zero-square attention scores."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import prod
from threading import Lock

import numpy as np

from .shared_attention_bounds import signed_qk_code_bound
from .shared_attention_reuse import PrefixAttentionRows
from .shared_indexed import IndexedLookupSchedule
from .shared_mpc import (
    ExactSessionAdmission,
    PartyRuntime,
    PublicQuantizedMatrix,
    SharedMPCError,
    SharedTensor,
    ValueOpeningFrame,
    _bounded_elements,
    _random_ring,
    _shape,
    ring_opening_payload_bytes,
)
from .shared_reciprocal import check_signed_gap
from .shared_score_carry import CarryScoreSelectors
from .shared_score_fusion_interval import (
    MAX_INTERVAL_BITS,
    evaluate_interval_batch,
    interval_key_bytes,
    issue_interval_batch,
    score_interval_share,
)
from .shared_score_fusion_packed import (
    MAX_PACKED_SCORE_BITS,
    finish_score_conversion,
    issue_packed_score_batch,
    packed_score_eval_hmacs,
    packed_score_issue_hmacs,
    packed_score_key_bytes,
    prepare_score_conversion,
)
from .shared_score_selectors import BooleanScoreSelectors, evaluate_score_selectors
from .shared_session import SharedPeerConnection


_MAX_OPENINGS = 16_384
_MAX_KEYS = 2 << 20
_MAX_BODY = 8 << 20
_MAX_HMAC_PER_ROLE = 8_000_000
_MASK_DTYPE = np.dtype(np.uint16)
_CARRY_ENCODING = "boolean_carry_selectors"
_SEEDED_CARRY_ENCODING = "boolean_seeded_carry_selectors"
_CARRY_ENCODINGS = (_CARRY_ENCODING, _SEEDED_CARRY_ENCODING)
_BOOLEAN_ENCODINGS = ("boolean_selectors", "boolean_paired_selectors", *_CARRY_ENCODINGS)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _valid_digest(value: str) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def projected_score_raw_bound(
    projection: PublicQuantizedMatrix, *, query_heads: int, kv_heads: int, width: int,
    query_hidden_bound: int, key_hidden_bound: int,
) -> int:
    """Certify QK before either floor, including independently bounded cached keys."""
    if (
        any(type(n) is not int or n <= 0 for n in
            (query_heads, kv_heads, width, query_hidden_bound, key_hidden_bound))
        or query_heads % kv_heads
        or projection.coefficients.shape[0] != (query_heads + 2 * kv_heads) * width
    ):
        raise SharedMPCError("score fusion projection geometry or bounds are invalid")
    # This also enforces the projection's signed accumulator contract.
    projection.scaled_bound(max(query_hidden_bound, key_hidden_bound))
    row_norms = [
        sum(abs(int(v)) for v in row) * int(multiplier)
        for row, multiplier in zip(projection.coefficients, projection.row_multipliers, strict=True)
    ]
    scale = projection.scale
    queries = [-(-norm * query_hidden_bound // scale) for norm in row_norms[:query_heads * width]]
    keys = [
        -(-norm * key_hidden_bound // scale)
        for norm in row_norms[query_heads * width:(query_heads + kv_heads) * width]
    ]
    repeats = query_heads // kv_heads
    try:
        bounds = [
            signed_qk_code_bound(
                queries[head * width:(head + 1) * width],
                keys[(head // repeats) * width:(head // repeats + 1) * width],
                accumulator_bits=63,
            )
            for head in range(query_heads)
        ]
    except ValueError as exc:
        raise SharedMPCError("score fusion QK exceeds the signed dot-product contract") from exc
    return max(1, max(bounds))


@dataclass(frozen=True, slots=True)
class ScoreFloorFusion:
    """Exact evaluation of S + floor(floor(QK/S)*c/S) on visible raw QK."""

    operation_id: str
    shape: tuple[int, int, int, int]
    scale: int
    coefficient: int
    raw_bound: int
    reuse_rows: bool = False
    encoding: str = "interval"
    selector_outputs: bool = False
    active_shape: tuple[int, int, int] = field(init=False)
    bits: int = field(init=False)
    fingerprint: str = field(init=False)
    _changes: tuple[tuple[int, int], ...] = field(init=False, repr=False)
    _last: int = field(init=False, repr=False)
    _minimum: int = field(init=False, repr=False)
    _flips: tuple[tuple[int, int], ...] = field(init=False, repr=False)
    _output_bits: int = field(init=False, repr=False)
    _boolean: BooleanScoreSelectors | CarryScoreSelectors | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not 0 < len(self.operation_id.encode()) <= 128
            or len(shape) != 4 or type(self.reuse_rows) is not bool
            or (self.reuse_rows and (shape[0] != 1 or shape[2] != 3 or shape[3] < 2))
            or (not self.reuse_rows and shape[2] > shape[3])
        ):
            raise SharedMPCError("score fusion causal geometry or operation identity is invalid")
        if (type(self.encoding) is not str or self.encoding not in ("interval", "packed_point", *_BOOLEAN_ENCODINGS)
                or type(self.selector_outputs) is not bool
                or (self.encoding in _BOOLEAN_ENCODINGS and not self.selector_outputs)):
            raise SharedMPCError("score fusion encoding is invalid")
        _bounded_elements(shape, _MAX_OPENINGS)
        scale, coefficient, bound = self.scale, self.coefficient, self.raw_bound
        if type(scale) is not int or scale < 2 or scale & (scale - 1):
            raise SharedMPCError("score fusion scale must be a power of two of at least two")
        if type(coefficient) is not int or not 0 < coefficient <= scale:
            raise SharedMPCError("score fusion coefficient is invalid")
        check_signed_gap(scale)
        check_signed_gap(bound)
        bits = (2 * bound).bit_length()
        if bits > MAX_INTERVAL_BITS:
            raise SharedMPCError("score fusion exceeds the cyclic domain limit")
        low, high = -bound // scale, bound // scale
        worst = max(-(low * coefficient // scale), high * coefficient // scale)
        if worst > scale // 2 or worst**2 >= 2 * scale:
            raise SharedMPCError("score fusion requires the certified zero-square range")

        minimum = last = scale + low * coefficient // scale
        changes = []
        flips = []
        for grid in range(low + 1, high + 1):
            current = scale + grid * coefficient // scale
            if current != last:
                offset = bound + grid * scale
                changes.append((offset, current - last))
                if self.encoding == "packed_point":
                    toggle = 1 << (len(changes) - 1) if self.selector_outputs else (
                        (current - minimum) ^ (last - minimum)
                    )
                    flips.append((offset, toggle))
                last = current
        batch, heads, queries, keys = shape
        active = queries * keys - 1 if self.reuse_rows else queries * (2 * keys - queries + 1) // 2
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "active_shape", (batch, heads, active))
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "_changes", tuple(changes))
        object.__setattr__(self, "_last", last)
        object.__setattr__(self, "_minimum", minimum)
        object.__setattr__(self, "_flips", tuple(flips))
        output_bits = len(changes) if self.selector_outputs else (last - minimum).bit_length()
        object.__setattr__(self, "_output_bits", max(1, output_bits))
        boolean = None
        if self.encoding in _BOOLEAN_ENCODINGS:
            # Boolean gates are bounded by the word width, not by the
            # exponential leaf enumeration of the packed-point evaluator.
            if not 1 <= output_bits <= 64 or self.conversion_bits > _MAX_OPENINGS:
                raise SharedMPCError("Boolean score fusion exceeds the domain or bit-conversion limit")
            low_bits = min(scale.bit_length() - 1, bits - 1)
            if self.encoding in _CARRY_ENCODINGS:
                # raw - (offset - bound) lies strictly inside the signed
                # domain of bits + 1 for every admitted raw and threshold.
                boolean = CarryScoreSelectors(
                    bits, low_bits, tuple(offset - bound for offset, _ in changes),
                    seeded=self.encoding == _SEEDED_CARRY_ENCODING,
                )
            else:
                boolean = BooleanScoreSelectors(
                    bits, low_bits, tuple(threshold for threshold, _ in changes),
                    paired_high=self.encoding == "boolean_paired_selectors",
                )
        object.__setattr__(self, "_boolean", boolean)
        identity = [
            "pllm.score-floor-interval.v1", shape, scale, coefficient, bound, self.reuse_rows, bits, changes, last,
        ]
        if self.encoding == "packed_point":
            if bits > MAX_PACKED_SCORE_BITS or output_bits > 64 or self.conversion_bits > _MAX_OPENINGS:
                raise SharedMPCError("packed score fusion exceeds the point or bit-conversion limit")
            identity.extend(["pllm.score-floor-packed-point.v1", self._output_bits, flips])
        if isinstance(boolean, CarryScoreSelectors):
            identity.extend(["pllm.score-floor-carry-selectors.v1", boolean.low_bits, boolean.gate_counts])
            if boolean.seeded:
                identity.append("pllm.seeded-boolean-material.v1")
        elif boolean is not None:
            identity.extend(["pllm.score-floor-boolean-selectors.v1", boolean.low_bits, boolean.gate_counts])
            if boolean.paired_high:
                identity.append("pllm.score-floor-paired-high.v1")
        if any(len(name.encode()) > 128 for name in self.frame_operations):
            raise SharedMPCError("score fusion bit-conversion identity is too long")
        if self.selector_outputs:
            identity.append("pllm.score-threshold-selectors.v1")
        object.__setattr__(self, "fingerprint", _digest(identity))

    @property
    def elements(self) -> int:
        return prod(self.active_shape)

    @property
    def opened_elements(self) -> int:
        """Ring openings; Boolean gates and daBit conversions use packed bits."""
        return 0 if self.encoding in _CARRY_ENCODINGS else self.elements

    @property
    def shift_shape(self) -> tuple[int, ...]:
        return self.active_shape if self.opened_elements else (0,)

    @property
    def shift_bytes(self) -> int:
        return self.opened_elements * _MASK_DTYPE.itemsize

    @property
    def frame_operations(self) -> tuple[str, ...]:
        if self.conversion_bits:
            extra = len(self._and_chunks) - int(self.encoding in _CARRY_ENCODINGS)
            return (self.operation_id, *(f"{self.operation_id}.and{i}" for i in range(extra)),
                     self.operation_id + ".bit")
        return (self.operation_id,)

    @property
    def exchanges(self) -> int:
        return len(self.frame_operations)

    @property
    def conversion_bits(self) -> int:
        """Bits opened by stock daBit conversion."""
        return self.elements * self._output_bits if self.encoding != "interval" else 0

    @property
    def _and_chunks(self) -> tuple[int, ...]:
        if self._boolean is None:
            return ()
        return tuple(size for round_sizes in self._boolean.opening_chunks(self.elements, _MAX_OPENINGS)
                     for size in round_sizes)

    @property
    def boolean_opening_bits(self) -> int:
        """Additional masked XOR bits opened by Boolean Beaver gates."""
        return sum(self._and_chunks)

    @property
    def score_alphabet(self) -> tuple[int, ...]:
        """Admitted score values in increasing order, starting with the minimum."""
        score = self._minimum
        values = [score]
        for _, delta in self._changes:
            score += delta
            values.append(score)
        return tuple(values)

    @property
    def key_bytes(self) -> int:
        if self._boolean is not None:
            return self._boolean.key_bytes(self.elements)
        if self.encoding == "packed_point":
            return packed_score_key_bytes(self.bits, self.elements, self._output_bits)
        return self.elements * interval_key_bytes(self.bits)

    @property
    def body_bytes(self) -> int:
        return self.key_bytes + self.shift_bytes

    @property
    def seeded_expanded_bytes(self) -> int:
        """Transient decoded material bytes, beyond the retained seeded body."""
        material = self._boolean.seeded_material(self.elements) if isinstance(self._boolean, CarryScoreSelectors) else None
        return material.expanded_bytes if material is not None else 0

    @property
    def seeded_expansion_bytes(self) -> int:
        """Bound the SHAKE output per role at this one-use score slot."""
        material = self._boolean.seeded_material(self.elements) if isinstance(self._boolean, CarryScoreSelectors) else None
        return material.stream_bytes if material is not None else 0

    @property
    def issue_hmacs(self) -> int:
        """Bound across both roles, including tree generation and any leaf correction."""
        if self._boolean is not None:
            return 0
        if self.encoding == "packed_point":
            return packed_score_issue_hmacs(self.bits) * self.elements
        return 10 * self.bits * self.elements

    @property
    def evaluate_hmacs(self) -> int:
        """Upper bound per role."""
        if self._boolean is not None:
            return 0
        if self.encoding == "packed_point":
            return packed_score_eval_hmacs(self.bits) * self.elements
        selectors = 2 * len(self._changes) if self.selector_outputs else 0
        return 3 * self.bits * (len(self._changes) + 1 + selectors) * self.elements

    def _positions(self) -> tuple[np.ndarray, np.ndarray]:
        _, _, queries, keys = self.shape
        if self.reuse_rows:
            return np.nonzero(PrefixAttentionRows(keys).active())
        return np.tril_indices(queries, k=keys - queries, m=keys)

    def _result_share(self, key: memoryview, party: int, y: int) -> int:
        return score_interval_share(key, party, self.bits, y, self._changes, self._last)


@dataclass(frozen=True, slots=True)
class ScoreFusionSchedule:
    """Immutable fusion manifest. Use its graph digest for parent session admission."""

    base_graph_digest: str
    stages: tuple[tuple[ScoreFloorFusion, ...], ...]
    graph_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not _valid_digest(self.base_graph_digest)
            or type(self.stages) is not tuple or not 1 <= len(self.stages) <= 4096
            or any(type(stage) is not tuple for stage in self.stages)
            or not 1 <= sum(map(len, self.stages)) <= 4096
        ):
            raise SharedMPCError("score fusion schedule is invalid")
        slots = tuple(slot for stage in self.stages for slot in stage)
        if any(type(slot) is not ScoreFloorFusion for slot in slots):
            raise SharedMPCError("score fusion schedule contains an invalid slot")
        names = tuple(name for slot in slots for name in slot.frame_operations)
        if len(set(names)) != len(names):
            raise SharedMPCError("score fusion schedule has duplicate operations")
        self.residual_budget()
        if sum(slot.evaluate_hmacs for slot in slots) > _MAX_HMAC_PER_ROLE:
            raise SharedMPCError("score fusion exceeds the aggregate evaluation work limit")
        object.__setattr__(self, "graph_digest", _digest([
            "pllm.score-fusion-schedule.v1", self.base_graph_digest,
            [[(slot.operation_id, slot.fingerprint) for slot in stage] for stage in self.stages],
        ]))

    @property
    def slots(self) -> tuple[ScoreFloorFusion, ...]:
        return tuple(slot for stage in self.stages for slot in stage)

    def residual_budget(
        self, *, opened_elements: int = _MAX_OPENINGS, key_bytes: int = _MAX_KEYS, body_bytes: int = _MAX_BODY,
    ) -> tuple[int, int, int]:
        """Charge fusion before allocating or admitting any remaining backend material."""
        if any(type(v) is not int or not 0 < v <= limit for v, limit in
               zip((opened_elements, key_bytes, body_bytes), (_MAX_OPENINGS, _MAX_KEYS, _MAX_BODY), strict=True)):
            raise SharedMPCError("score fusion budget is invalid")
        residual = (
            opened_elements - sum(slot.opened_elements for slot in self.slots),
            key_bytes - sum(slot.key_bytes for slot in self.slots),
            body_bytes - sum(slot.body_bytes for slot in self.slots),
        )
        if min(residual) < 0:
            raise SharedMPCError("score fusion exceeds the aggregate opening, key, or material budget")
        return residual


@dataclass(frozen=True, slots=True, repr=False)
class _SlotMaterial:
    fingerprint: str
    shift: np.ndarray
    keys: bytes


class ScoreFusionInventory:
    """One party's sealed material; only valid for its committed peer session."""

    def __init__(self, session_id: str, graph_digest: str, schedule_digest: str, party: int) -> None:
        self.session_id = session_id
        self.graph_digest = graph_digest
        self.schedule_digest = schedule_digest
        self.party = party
        self._material: dict[str, _SlotMaterial] = {}
        self._consumed_keys = self._consumed_body = 0
        self._cancelled = False
        self._bound = False
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("score fusion inventories cannot be copied or serialized")

    @property
    def remaining(self) -> int:
        with self._lock:
            return len(self._material)

    @property
    def ready_bytes(self) -> tuple[int, int]:
        """Current (key, material body) bytes; excludes Python object overhead."""
        with self._lock:
            keys = sum(len(entry.keys) for entry in self._material.values())
            return keys, keys + sum(entry.shift.nbytes for entry in self._material.values())

    @property
    def consumed_bytes(self) -> tuple[int, int]:
        """Actual (key, material body) bytes removed by one-use takes."""
        with self._lock:
            return self._consumed_keys, self._consumed_body

    def _lookup(self, slot: ScoreFloorFusion) -> _SlotMaterial:
        material = self._material.get(slot.operation_id)
        if material is None or self._cancelled:
            raise SharedMPCError("score fusion material is unavailable or consumed")
        if slot.fingerprint != material.fingerprint:
            raise SharedMPCError("score fusion slot differs from its admitted contract")
        return material

    def _check(self, slot: ScoreFloorFusion) -> None:
        with self._lock:
            self._lookup(slot)

    def _take(self, slot: ScoreFloorFusion) -> _SlotMaterial:
        with self._lock:
            material = self._lookup(slot)
            del self._material[slot.operation_id]
            self._consumed_keys += len(material.keys)
            self._consumed_body += len(material.keys) + material.shift.nbytes
            return material

    def require_active(self) -> None:
        with self._lock:
            if self._cancelled:
                raise SharedMPCError("score fusion material was cancelled")

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._material.clear()


class ScoreFusionDealer:
    """Trusted in-process issuer. Never give either compute party this object."""

    def __init__(
        self, schedule: ScoreFusionSchedule, session_id: str, *, parent_admission: ExactSessionAdmission | None = None,
        indexed_schedule: IndexedLookupSchedule | None = None,
    ) -> None:
        if (
            type(schedule) is not ScoreFusionSchedule
            or type(session_id) is not str or not 0 < len(session_id.encode()) <= 128
        ):
            raise SharedMPCError("score fusion dealer identity is invalid")
        graph = schedule.graph_digest
        names = {name for slot in schedule.slots for name in slot.frame_operations}
        opened, keys, body = schedule.residual_budget()
        if indexed_schedule is not None:
            if (
                type(indexed_schedule) is not IndexedLookupSchedule
                or indexed_schedule.base_graph_digest != schedule.graph_digest
                or parent_admission is None
            ):
                raise SharedMPCError("indexed lookup schedule does not extend the score fusion commitment")
            if any(slot.operation_id in names for stage in indexed_schedule.stages for slot in stage):
                raise SharedMPCError("score fusion and indexed lookup operations collide")
            opened, keys, body = indexed_schedule.residual_budget(
                opened_elements=opened, key_bytes=keys, body_bytes=body,
            )
            graph = indexed_schedule.graph_digest
        if parent_admission is not None:
            if (
                not isinstance(parent_admission, ExactSessionAdmission)
                or (parent_admission.session_id, parent_admission.graph_digest) != (session_id, graph)
                or not _valid_digest(parent_admission.schedule_digest)
                or any(slot.operation_id in names for slot in parent_admission.slots)
            ):
                raise SharedMPCError("parent admission does not bind the score fusion commitment")
            if (
                parent_admission.total_opened_elements > opened
                or parent_admission.per_party_key_bytes > keys
                or parent_admission.per_party_material_body_bytes > body
            ):
                raise SharedMPCError("parent admission exceeds the residual score fusion budget")
        self.schedule = schedule
        self.session_id = session_id
        self.graph_digest = graph
        self.schedule_digest = (
            parent_admission.schedule_digest if parent_admission is not None
            else _digest(["pllm.score-fusion-standalone.v1", session_id, graph])
        )
        self._issued = False
        self._lock = Lock()

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("score fusion dealers cannot be copied or serialized")

    def issue(self) -> tuple[ScoreFusionInventory, ScoreFusionInventory]:
        """Admitted issuance only. Failure burns the dealer and both partial inventories."""
        with self._lock:
            if self._issued:
                raise SharedMPCError("score fusion dealer was already consumed")
            self._issued = True
        left = ScoreFusionInventory(self.session_id, self.graph_digest, self.schedule_digest, 0)
        right = ScoreFusionInventory(self.session_id, self.graph_digest, self.schedule_digest, 1)
        try:
            for slot in self.schedule.slots:
                self._issue(slot, left, right)
            return left, right
        except BaseException:
            left.cancel()
            right.cancel()
            raise

    def _issue(self, slot: ScoreFloorFusion, left: ScoreFusionInventory, right: ScoreFusionInventory) -> None:
        if isinstance(slot._boolean, CarryScoreSelectors):
            shifts = (np.empty(slot.shift_shape, dtype=_MASK_DTYPE), np.empty(slot.shift_shape, dtype=_MASK_DTYPE))
            bodies = slot._boolean.issue(slot.elements)
        else:
            mask = np.uint64((1 << slot.bits) - 1)
            point = _random_ring(slot.active_shape) & mask
            left_share = _random_ring(slot.active_shape) & mask
            shifts = (left_share.astype(_MASK_DTYPE), ((point - left_share) & mask).astype(_MASK_DTYPE))
            if slot._boolean is not None:
                bodies = slot._boolean.issue(point)
            elif slot.encoding == "packed_point":
                bodies = issue_packed_score_batch(self.session_id, slot.operation_id, point, slot.bits, slot._output_bits)
            else:
                bodies = issue_interval_batch(self.session_id, slot.operation_id, point, slot.bits)
        for inventory, share, body in zip((left, right), shifts, bodies, strict=True):
            if len(body) != slot.key_bytes or len(body) + share.nbytes != slot.body_bytes:
                raise SharedMPCError("issued score fusion material differs from admission")
            share.flags.writeable = False
            inventory._material[slot.operation_id] = _SlotMaterial(slot.fingerprint, share, body)


class ScoreFusionParty:
    """Party-local evaluator. Parent close/cancel must retire this sidecar."""

    def __init__(
        self, runtime: PartyRuntime, peer: SharedPeerConnection, inventory: ScoreFusionInventory,
        *, max_opening_elements: int,
    ) -> None:
        commitment = peer.state.commitment
        if (
            (runtime.session_id, runtime.party) != (commitment.session_id, peer.state.party)
            or (inventory.session_id, inventory.party) != (runtime.session_id, runtime.party)
            or (inventory.graph_digest, inventory.schedule_digest) !=
               (commitment.graph_fingerprint, commitment.schedule_digest)
            or type(max_opening_elements) is not int or not 0 < max_opening_elements <= _MAX_OPENINGS
        ):
            raise SharedMPCError("score fusion inventory does not bind to its peer")
        with inventory._lock:
            if inventory._bound or inventory._cancelled:
                raise SharedMPCError("score fusion inventory is already bound or cancelled")
            inventory._bound = True
        self.runtime, self.peer, self._inventory = runtime, peer, inventory
        self.max_opening_elements = max_opening_elements

    def cancel(self) -> None:
        self._inventory.cancel()

    def check(self, slot: ScoreFloorFusion) -> None:
        """Preflight material identity and frame bounds before entering any score work."""
        if (
            slot.elements > self.max_opening_elements
            or slot.opened_elements and ring_opening_payload_bytes(
                self.runtime.session_id, slot.operation_id, self.runtime.party, slot.active_shape, multiply=False,
            ) > self.peer.max_payload_bytes
            or (slot.conversion_bits + 7) // 8 > self.peer.max_payload_bytes
            or (max(slot._and_chunks, default=0) + 7) // 8 > self.peer.max_payload_bytes
        ):
            raise SharedMPCError("score fusion exceeds the peer opening limit")
        self._inventory._check(slot)

    async def evaluate(self, slot: ScoreFloorFusion, raw: SharedTensor) -> SharedTensor:
        output, _ = await self._evaluate(slot, raw, selectors=False)
        return output

    async def evaluate_with_selectors(
        self, slot: ScoreFloorFusion, raw: SharedTensor,
    ) -> tuple[SharedTensor, SharedTensor | None]:
        """Return scores and additive >= indicators for all non-minimum score codes."""
        return await self._evaluate(slot, raw, selectors=True)

    async def _evaluate(
        self, slot: ScoreFloorFusion, raw: SharedTensor, *, selectors: bool,
    ) -> tuple[SharedTensor, SharedTensor | None]:
        runtime, peer, source = self.runtime, self.peer, self._inventory
        try:
            runtime._check(raw)
            if (raw.shape, raw.scale) != (slot.shape, slot.scale):
                raise SharedMPCError("score fusion input differs from its admitted shape or scale")
            if slot.selector_outputs != selectors:
                raise SharedMPCError("score fusion selector variant differs from the evaluation entry point")
            self.check(slot)
            material = source._take(slot)
            runtime.burn_indexed_lookup(slot.operation_id)
            rows, cols = slot._positions()
            values = np.ascontiguousarray(raw.values[..., rows, cols])
            operations = slot.frame_operations
            if slot.opened_elements:
                values = await self._open_masked(slot, values, material.shift)
                operations = operations[1:]
            indicators = None
            if slot.conversion_bits:
                final_code = (1 << len(slot._changes)) - 1 if selectors else slot._last - slot._minimum
                if slot._boolean is None:
                    bits, ring_share = prepare_score_conversion(
                        material.keys, runtime.session_id, slot.operation_id, runtime.party, slot.bits, values,
                        slot._flips, final_code, slot._output_bits,
                    )
                else:
                    and_operations = iter(operations[:-1])

                    async def exchange_and(payload: bytes) -> bytes:
                        runtime.stats.uploaded_bytes += len(payload)
                        remote = await peer.exchange("lookup.score_fusion.and", next(and_operations), payload)
                        source.require_active()
                        peer.state.channel_id
                        runtime.stats.downloaded_bytes += len(remote)
                        return remote

                    bits, ring_share = await slot._boolean.prepare_conversion(
                        material.keys, runtime.party, values, exchange_and, max_opening_bits=_MAX_OPENINGS,
                    )
                    if next(and_operations, None) is not None:
                        raise SharedMPCError("score Boolean circuit did not use all admitted frames")
                runtime.stats.uploaded_bytes += len(bits)
                remote_bits = await peer.exchange("lookup.score_fusion.bit", slot.frame_operations[-1], bits)
                converted = finish_score_conversion(bits, remote_bits, runtime.party, ring_share)
                runtime.stats.downloaded_bytes += len(remote_bits)
                if selectors:
                    converted = converted[:, :len(slot._changes)]
                    weights = np.array([delta for _, delta in slot._changes], dtype=np.uint64)
                    if slot._changes:
                        indicators = converted.reshape((*slot.active_shape, len(slot._changes)))
                else:
                    weights = np.uint64(1) << np.arange(slot._output_bits, dtype=np.uint64)
                shares = np.sum(converted * weights, dtype=np.uint64, axis=1)
                if runtime.party == 0:
                    shares += np.uint64(slot._minimum)
            else:
                shares = evaluate_interval_batch(
                    material.keys, runtime.party, slot.bits, values, slot._changes, slot._last,
                )
                if selectors and slot._changes:
                    indicators = evaluate_score_selectors(
                        material.keys, runtime.party, slot.bits, values, slot._changes,
                    )
            output = np.zeros(slot.shape, dtype=np.uint64)
            output[..., rows, cols] = shares.reshape(slot.active_shape)
            selector_share = None
            if indicators is not None:
                values = np.zeros((*slot.shape, len(slot._changes)), dtype=np.uint64)
                values[..., rows, cols, :] = indicators
                selector_share = SharedTensor(runtime.session_id, f"{slot.operation_id}.selectors", runtime.party,
                                              values, 1)
            source.require_active()
            peer.state.channel_id
            runtime.stats.opened_elements += slot.opened_elements
            return (
                SharedTensor(runtime.session_id, f"{slot.operation_id}.value", runtime.party, output, slot.scale),
                selector_share,
            )
        except BaseException as exc:
            self.cancel()
            peer.state.abort(f"shared score fusion failed: {type(exc).__name__}")
            raise

    async def _open_masked(self, slot: ScoreFloorFusion, values: np.ndarray, shift: np.ndarray) -> np.ndarray:
        runtime, peer = self.runtime, self.peer
        mask = np.uint64((1 << slot.bits) - 1)
        local = (values + shift) & mask
        if runtime.party == 0:
            local = (local + np.uint64(slot.raw_bound)) & mask
        payload = ValueOpeningFrame(runtime.session_id, slot.operation_id, runtime.party, local).pack()
        runtime.stats.uploaded_bytes += len(payload)
        remote = await peer.exchange("lookup.score_fusion.open", slot.operation_id, payload)
        self._inventory.require_active()
        peer.state.channel_id
        frame = ValueOpeningFrame.unpack(remote, max_elements=self.max_opening_elements)
        if (
            (frame.session_id, frame.operation_id, frame.party, frame.value.shape)
            != (runtime.session_id, slot.operation_id, 1 - runtime.party, slot.active_shape)
            or np.any(frame.value > mask)
        ):
            raise SharedMPCError("score fusion opening differs from its admitted shape or domain")
        runtime.stats.downloaded_bytes += len(remote)
        return (local + frame.value) & mask
