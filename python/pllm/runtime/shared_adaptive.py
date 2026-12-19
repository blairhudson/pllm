"""Cost-guided allocation of existing exact short-floor encodings."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from heapq import heappop, heappush
from math import prod
from typing import TYPE_CHECKING

from .shared_compact_fss import arithmetic_body_bytes, packed_point_key_bytes
from .shared_dense_floor import DENSE_BOOLEAN_MAX_BITS, dense_boolean_key_bytes
from .shared_mpc import ExactSessionSlot, SharedMPCError

if TYPE_CHECKING:
    from .shared_global import GlobalFloorSchedule

ADAPTIVE_KEY_LIMIT = 2 << 20
ADAPTIVE_BODY_LIMIT = 8 << 20
ADAPTIVE_FLOOR_LIMIT = 16_384


@dataclass(frozen=True, slots=True)
class AdaptiveComparisonPolicy:
    """Public cost model for a replenished request.

    CPU rates are nanoseconds per lane for both roles combined, indexed by
    short shift (1–10). ``exchange_ns`` is a measured synchronous *duplex*
    opening cost; both roles send concurrently, so it is not a full RTT.
    The key target limits upgrades; baseline material can exceed the target
    but must still fit every hard admission cap.
    With a global ``step_exchange_target``, choose the minimum-key schedule
    meeting that limit and enforce the key target as a hard cap.
    """

    key_target_bytes: int = ADAPTIVE_KEY_LIMIT
    exchange_ns: int = 16_000_000
    dealer_upload_bytes_per_second: int = 5_000_000
    # Rounded local calibration; callers can supply a profile for another host.
    packed_cpu_ns: tuple[int, ...] = (11_000, 11_000, 11_000, 11_000, 12_000, 12_000, 13_000, 32_000, 63_000, 119_000)
    compact_cpu_ns: tuple[int, ...] = (15_000, 23_000, 30_000, 39_000, 47_000, 54_000, 63_000, 70_000, 79_000, 86_000)
    dense_cpu_ns: tuple[int, ...] = (400, 400, 400, 500, 600, 800, 1_400, 2_400, 4_500, 8_400)
    step_exchange_target: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.key_target_bytes) is not int or not 1 <= self.key_target_bytes <= ADAPTIVE_KEY_LIMIT
            or any(type(n) is not int or n <= 0 for n in (self.exchange_ns, self.dealer_upload_bytes_per_second))
            or any(type(rates) is not tuple or len(rates) != 10 or any(type(n) is not int or n < 0 for n in rates)
                   for rates in (self.packed_cpu_ns, self.compact_cpu_ns, self.dense_cpu_ns))
            or (self.step_exchange_target is not None
                and (type(self.step_exchange_target) is not int or self.step_exchange_target <= 0))
        ):
            raise SharedMPCError("invalid adaptive comparison cost policy")


_POLICY = ContextVar("shared_adaptive_comparison_policy", default=AdaptiveComparisonPolicy())
_GLOBAL_SCHEDULE: ContextVar[GlobalFloorSchedule | None] = ContextVar("shared_global_floor_schedule", default=None)


@contextmanager
def adaptive_comparison_policy(
    policy: AdaptiveComparisonPolicy, *, global_schedule: GlobalFloorSchedule | None = None,
) -> Iterator[None]:
    """Scope public costs and, optionally, whole-request allocation geometry."""
    if type(policy) is not AdaptiveComparisonPolicy:
        raise SharedMPCError("invalid adaptive comparison cost policy")
    if global_schedule is not None:
        from .shared_global import GlobalFloorSchedule

        if type(global_schedule) is not GlobalFloorSchedule:
            raise SharedMPCError("invalid global floor schedule")
    elif policy.step_exchange_target is not None:
        raise SharedMPCError("a step exchange target requires a global floor schedule")
    token = _POLICY.set(policy)
    schedule_token = _GLOBAL_SCHEDULE.set(global_schedule)
    try:
        yield
    finally:
        _GLOBAL_SCHEDULE.reset(schedule_token)
        _POLICY.reset(token)


@dataclass(frozen=True, slots=True)
class _Encoding:
    name: str
    keys: int
    body: int
    ready: int
    cost_ns: int

    @property
    def extra_exchange(self) -> int:
        return int(self.name == "packed")


def _encodings(
    slot: ExactSessionSlot, policy: AdaptiveComparisonPolicy, *, pack_short_controls: bool = False,
    dense_short_tables: bool = False,
) -> tuple[_Encoding, ...]:
    bits, lanes = slot.bits, prod(slot.shape)
    prefix_bytes = ((1 << bits) + 7) // 8
    compact = arithmetic_body_bytes(bits, lanes, packed_controls=pack_short_controls)
    dense_boolean = dense_short_tables and bits <= DENSE_BOOLEAN_MAX_BITS
    packed = lanes * (dense_boolean_key_bytes(bits) if dense_boolean else packed_point_key_bytes(bits))
    dense = lanes * (8 << bits)
    encodings = []
    for name, keys, arrays, ready_keys, cpu_ns, extra_openings in (
        ("packed", packed, 33, lanes * prefix_bytes, policy.packed_cpu_ns[bits - 1], 1),
        ("compact", compact, 24, compact, policy.compact_cpu_ns[bits - 1], 0),
        ("dense", dense, 24, dense, policy.dense_cpu_ns[bits - 1], 0),
    ):
        body = keys + lanes * arrays
        # Both holder records share the dealer's upload bucket. Retained payload
        # is tracked separately: packed ready keys are prefixes, not wire bodies.
        delivery_ns = 2 * body * 1_000_000_000 // policy.dealer_upload_bytes_per_second
        encodings.append(_Encoding(name, keys, body, ready_keys + lanes * arrays,
                                   lanes * cpu_ns + extra_openings * policy.exchange_ns + delivery_ns))
    return tuple(encodings)


def allocate_short_floors(
    slots: Sequence[ExactSessionSlot],
    *,
    reserved_key_bytes: int,
    reserved_body_bytes: int,
    max_key_bytes: int,
    max_body_bytes: int,
    pack_short_controls: bool = False,
    dense_short_tables: bool = False,
) -> tuple[set[str], set[str], set[str]]:
    """Allocate whole slots; each direct slot saves one sequential exchange.

    Costs charge issuance, holder preparation, online comparison and dealer
    delivery. The default greedily takes estimated savings per share of
    scarce byte budgets, repricing alternative encodings after an upgrade.
    A scoped global schedule prioritizes peak then total exchanges, or
    minimizes keys at an explicit per-step exchange target.
    """
    policy = _POLICY.get()
    options = {
        slot.operation_id: _encodings(
            slot, policy, pack_short_controls=pack_short_controls, dense_short_tables=dense_short_tables,
        )
        for slot in slots
    }
    global_schedule = _GLOBAL_SCHEDULE.get()
    if global_schedule is not None:
        from .shared_global import _global_choice

        choices = _global_choice(
            global_schedule, slots, options, target_bytes=policy.key_target_bytes,
            reserved_keys=reserved_key_bytes, reserved_body=reserved_body_bytes,
            max_keys=max_key_bytes, max_body=max_body_bytes,
            step_exchange_target=policy.step_exchange_target,
        )
    else:
        choices = _greedy_choice(
            options, policy, reserved_key_bytes, reserved_body_bytes, max_key_bytes, max_body_bytes,
        )
    compact = {name for name, choice in choices.items() if choice.name == "compact"}
    packed = {name for name, choice in choices.items() if choice.name == "packed"}
    return set(choices) - packed, compact, packed


def _greedy_choice(options, policy, reserved_key_bytes, reserved_body_bytes, max_key_bytes, max_body_bytes):
    choices = {
        name: min(variants, key=lambda x: (x.keys, x.body, x.cost_ns))
        for name, variants in options.items()
    }
    base_keys = reserved_key_bytes + sum(x.keys for x in choices.values())
    base_body = reserved_body_bytes + sum(x.body for x in choices.values())
    if base_keys > max_key_bytes or base_body > max_body_bytes:
        raise SharedMPCError("split-byte session exceeds aggregate or stage material budget")
    key_room = max(0, min(max_key_bytes, policy.key_target_bytes) - base_keys)
    body_room = max_body_bytes - base_body
    key_weight = max(1, body_room)
    body_weight = max(1, key_room)
    candidates = []

    def queue(name: str, current: _Encoding) -> None:
        for candidate in options[name]:
            keys = candidate.keys - current.keys
            body = candidate.body - current.body
            saved = current.cost_ns - candidate.cost_ns
            if saved > 0 and 0 <= keys <= key_room and body <= body_room:
                scarce = max(1, keys * key_weight, body * body_weight)
                heappush(candidates, (-saved / scarce, candidate.ready - current.ready,
                                      name, candidate.name, current.name, keys, body, candidate))

    for name, current in choices.items():
        queue(name, current)
    while candidates:
        _, _, name, _, previous, keys, body, candidate = heappop(candidates)
        if choices[name].name == previous and keys <= key_room and body <= body_room:
            choices[name] = candidate
            key_room -= keys
            body_room -= body
            queue(name, candidate)

    return choices
