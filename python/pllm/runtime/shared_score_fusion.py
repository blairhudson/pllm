"""Experimental one-opening exact fusion for the zero-square attention scores."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from math import prod
from threading import Lock

import numpy as np

from .shared_attention_bounds import signed_qk_code_bound
from .shared_attention_reuse import PrefixAttentionRows
from .shared_dpf import PointKeyDealer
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
from .shared_score_fusion_interval import (
    MAX_INTERVAL_BITS,
    RING,
    interval_key_bytes,
    issue_interval_keys,
    weighted_strict_suffix,
)
from .shared_session import SharedPeerConnection


_MAX_OPENINGS = 16_384
_MAX_KEYS = 2 << 20
_MAX_BODY = 8 << 20
_MAX_HMAC_PER_ROLE = 8_000_000
_MASK_DTYPE = np.dtype(np.uint16)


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
    """One masked opening for each visible raw QK, yielding S + floor(floor(QK/S)*c/S)."""

    operation_id: str
    shape: tuple[int, int, int, int]
    scale: int
    coefficient: int
    raw_bound: int
    reuse_rows: bool = False
    active_shape: tuple[int, int, int] = field(init=False)
    bits: int = field(init=False)
    fingerprint: str = field(init=False)
    _changes: tuple[tuple[int, int], ...] = field(init=False, repr=False)
    _last: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape = _shape(self.shape)
        if (
            type(self.operation_id) is not str or not 0 < len(self.operation_id.encode()) <= 128
            or len(shape) != 4 or type(self.reuse_rows) is not bool
            or (self.reuse_rows and (shape[0] != 1 or shape[2] != 3 or shape[3] < 2))
            or (not self.reuse_rows and shape[2] > shape[3])
        ):
            raise SharedMPCError("score fusion causal geometry or operation identity is invalid")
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

        last = scale + low * coefficient // scale
        changes = []
        for grid in range(low + 1, high + 1):
            current = scale + grid * coefficient // scale
            if current != last:
                changes.append((bound + grid * scale, current - last))
                last = current
        batch, heads, queries, keys = shape
        active = queries * keys - 1 if self.reuse_rows else queries * (2 * keys - queries + 1) // 2
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "active_shape", (batch, heads, active))
        object.__setattr__(self, "bits", bits)
        object.__setattr__(self, "_changes", tuple(changes))
        object.__setattr__(self, "_last", last)
        object.__setattr__(self, "fingerprint", _digest([
            "pllm.score-floor-interval.v1", shape, scale, coefficient, bound, self.reuse_rows, bits, changes, last,
        ]))

    @property
    def elements(self) -> int:
        return prod(self.active_shape)

    @property
    def key_bytes(self) -> int:
        return self.elements * interval_key_bytes(self.bits)

    @property
    def body_bytes(self) -> int:
        return self.key_bytes + self.elements * _MASK_DTYPE.itemsize

    @property
    def issue_hmacs(self) -> int:
        """Bound across both roles, including existing tree generation and the second traversal."""
        return 10 * self.bits * self.elements

    @property
    def evaluate_hmacs(self) -> int:
        """Upper bound per role; shared public query prefixes reduce actual work."""
        return 3 * self.bits * (len(self._changes) + 1) * self.elements

    def _positions(self) -> tuple[np.ndarray, np.ndarray]:
        _, _, queries, keys = self.shape
        if self.reuse_rows:
            return np.nonzero(PrefixAttentionRows(keys).active())
        return np.tril_indices(queries, k=keys - queries, m=keys)

    def _result_share(self, key: memoryview, party: int, y: int) -> int:
        # A threshold t contributes except when hidden r lies in (y-t, y]
        # on the cycle. This interval wraps iff y < t.
        mask = (1 << self.bits) - 1
        queries = ((y, sum(delta for _, delta in self._changes)), *(
            ((y - t) & mask, -delta) for t, delta in self._changes
        ))
        value = weighted_strict_suffix(key, party, self.bits, queries)
        if party == 0:
            value += self._last - sum(delta for t, delta in self._changes if y < t)
        return value % RING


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
        if len({slot.operation_id for slot in slots}) != len(slots):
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
            opened_elements - sum(slot.elements for slot in self.slots),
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
        names = {slot.operation_id for slot in schedule.slots}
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
        mask = np.uint64((1 << slot.bits) - 1)
        point = _random_ring(slot.active_shape) & mask
        left_share = _random_ring(slot.active_shape) & mask
        shifts = (left_share.astype(_MASK_DTYPE), ((point - left_share) & mask).astype(_MASK_DTYPE))
        bodies: tuple[bytearray, bytearray] = (bytearray(), bytearray())
        points = PointKeyDealer(self.session_id)
        for lane, alpha in enumerate(point.flat):
            pair = issue_interval_keys(points, f"{slot.operation_id}.{lane}", int(alpha), slot.bits)
            for body, key in zip(bodies, pair, strict=True):
                body.extend(key)
        for inventory, share, body in zip((left, right), shifts, bodies, strict=True):
            if len(body) != slot.key_bytes or len(body) + share.nbytes != slot.body_bytes:
                raise SharedMPCError("issued score fusion material differs from admission")
            share.flags.writeable = False
            inventory._material[slot.operation_id] = _SlotMaterial(slot.fingerprint, share, bytes(body))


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
            or ring_opening_payload_bytes(
                self.runtime.session_id, slot.operation_id, self.runtime.party, slot.active_shape, multiply=False,
            ) > self.peer.max_payload_bytes
        ):
            raise SharedMPCError("score fusion exceeds the peer opening limit")
        self._inventory._check(slot)

    async def evaluate(self, slot: ScoreFloorFusion, raw: SharedTensor) -> SharedTensor:
        runtime, peer, source = self.runtime, self.peer, self._inventory
        try:
            runtime._check(raw)
            if (raw.shape, raw.scale) != (slot.shape, slot.scale):
                raise SharedMPCError("score fusion input differs from its admitted shape or scale")
            self.check(slot)
            material = source._take(slot)
            runtime.burn_indexed_lookup(slot.operation_id)
            rows, cols = slot._positions()
            values = np.ascontiguousarray(raw.values[..., rows, cols])
            mask = np.uint64((1 << slot.bits) - 1)
            local = (values + material.shift) & mask
            if runtime.party == 0:
                local = (local + np.uint64(slot.raw_bound)) & mask
            payload = ValueOpeningFrame(runtime.session_id, slot.operation_id, runtime.party, local).pack()
            runtime.stats.uploaded_bytes += len(payload)
            remote = await peer.exchange("lookup.score_fusion.open", slot.operation_id, payload)
            source.require_active()
            peer.state.channel_id
            frame = ValueOpeningFrame.unpack(remote, max_elements=self.max_opening_elements)
            if (
                (frame.session_id, frame.operation_id, frame.party, frame.value.shape)
                != (runtime.session_id, slot.operation_id, 1 - runtime.party, slot.active_shape)
                or np.any(frame.value > mask)
            ):
                raise SharedMPCError("score fusion opening differs from its admitted shape or domain")
            opened = (local + frame.value) & mask
            width = interval_key_bytes(slot.bits)
            key = memoryview(material.keys)
            shares = np.fromiter((
                slot._result_share(key[index * width:(index + 1) * width], runtime.party, int(y))
                for index, y in enumerate(opened.flat)
            ), dtype=np.uint64, count=slot.elements)
            output = np.zeros(slot.shape, dtype=np.uint64)
            output[..., rows, cols] = shares.reshape(slot.active_shape)
            source.require_active()
            peer.state.channel_id
            runtime.stats.opened_elements += slot.elements
            runtime.stats.downloaded_bytes += len(remote)
            return SharedTensor(runtime.session_id, f"{slot.operation_id}.value", runtime.party, output, slot.scale)
        except BaseException as exc:
            self.cancel()
            peer.state.abort(f"shared score fusion failed: {type(exc).__name__}")
            raise
