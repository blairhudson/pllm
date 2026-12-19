"""Bounded allocation of existing exact-floor encodings across public stages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from math import prod
from typing import TYPE_CHECKING

from .shared_adaptive import ADAPTIVE_BODY_LIMIT, ADAPTIVE_KEY_LIMIT, _Encoding
from .shared_mpc import ExactSessionSlot, SharedMPCError

if TYPE_CHECKING:
    from .shared_cycle_wide import CycleLookups

GLOBAL_KEY_TARGET_BYTES = 18 * (1 << 20) // 10
_MAX_STATES = 128
_MAX_STAGES = 4096


@dataclass(frozen=True, slots=True)
class GlobalFloorStage:
    """One public step, including its unavoidable exchanges."""

    short_floors: tuple[ExactSessionSlot, ...]
    fixed_exchanges: int


@dataclass(frozen=True, slots=True)
class GlobalFloorSchedule:
    """Opt-in stage geometry and externally reserved lookup material per holder."""

    stages: tuple[GlobalFloorStage, ...]
    lookup_key_bytes: int = 0
    lookup_body_bytes: int = 0

    @classmethod
    def from_wide_steps(
        cls, stages: Sequence[tuple[Sequence[ExactSessionSlot], Mapping[str, tuple[int, ...]]]],
        *, lookups: CycleLookups | None = None, wide_arithmetic: bool = False,
        packed_split_operations: frozenset[str] = frozenset(),
        packed_split_two_exchange: bool = False,
        dense_split_tables: bool = False,
    ) -> GlobalFloorSchedule:
        """Use the same wide stages and bound lookup schedule as the dealer."""
        from .shared_norm_probe import _probe_carry_schedule
        from .shared_wide import PACKED_SPLIT_WIDTHS, _SHIFT

        if (type(wide_arithmetic) is not bool or (lookups is not None and len(lookups.stages) != len(stages))
                or type(packed_split_operations) is not frozenset
                or (packed_split_operations and not wide_arithmetic)
                or type(packed_split_two_exchange) is not bool
                or type(dense_split_tables) is not bool
                or (dense_split_tables and not packed_split_two_exchange)
                or (packed_split_two_exchange and not packed_split_operations)):
            raise SharedMPCError("invalid global floor stage options")
        unmatched = set(packed_split_operations)
        lookup_counts = (
            tuple(sum(slot.exchanges for slot in step) for step in lookups.stages)
            if lookups is not None else (0,) * len(stages)
        )
        geometry = []
        for (slots, core), lookup_count in zip(stages, lookup_counts, strict=True):
            short = tuple(slot for slot in slots if slot.bits != _SHIFT and slot.method == "fss")
            fixed = len(core) + lookup_count + len(short)
            for slot in slots:
                if slot.bits in PACKED_SPLIT_WIDTHS and slot.operation_id in packed_split_operations:
                    fixed += 2 if packed_split_two_exchange else 3
                    unmatched.discard(slot.operation_id)
                elif slot.bits == _SHIFT:
                    fixed += 1 if wide_arithmetic else 3
                elif slot.method == "hybrid_tree":
                    fixed += 2 + sum(1 for _ in _probe_carry_schedule(slot))
            geometry.append(GlobalFloorStage(short, fixed))
        if unmatched:
            raise SharedMPCError("packed split operations must name scheduled 14- or 16-bit floors")
        return cls(
            tuple(geometry),
            lookups.key_bytes if lookups is not None else 0,
            lookups.body_bytes if lookups is not None else 0,
        )


@dataclass(frozen=True, slots=True)
class _State:
    keys: int
    body: int
    cost: int
    peak: int
    extra: int
    current: int
    code: int

    def rank(self) -> tuple[int, ...]:
        return self.peak, self.extra, self.cost, self.keys, self.body, self.code


def _state_for_choices(stages, options, choices) -> _State:
    keys = body = cost = extra = peak = code = 0
    for stage in stages:
        exchanges = stage.fixed_exchanges
        for slot in stage.short_floors:
            index = choices[slot.operation_id]
            variant = options[slot.operation_id][index]
            keys += variant.keys
            body += variant.body
            cost += variant.cost_ns
            extra += variant.extra_exchange
            exchanges += variant.extra_exchange
            code = code * 3 + index
        peak = max(peak, exchanges)
    return _State(keys, body, cost, peak, extra, 0, code)


def _stage_upgrades(stage, options, baseline):
    """Each upgrade trades material for exactly one fewer exchange."""
    for slot in stage.short_floors:
        name = slot.operation_id
        variants = options[name]
        current = variants[baseline[name]]
        if not current.extra_exchange:
            continue
        index, direct = min(
            ((index, item) for index, item in enumerate(variants) if not item.extra_exchange),
            key=lambda pair: (pair[1].keys, pair[1].body, pair[1].cost_ns),
        )
        yield direct.keys - current.keys, name, index


def _least_keys_for_target(stages, options, baseline, target):
    """Each stage independently buys its required one-exchange upgrades."""
    choices = baseline.copy()
    for stage in stages:
        if stage.fixed_exchanges > target:
            raise SharedMPCError(
                f"global floor exchange target {target} is below the fixed stage cost of {stage.fixed_exchanges}",
            )

        def rank(upgrade):
            keys, name, index = upgrade
            variants = options[name]
            return keys, variants[index].body - variants[baseline[name]].body, name

        upgrades = sorted(_stage_upgrades(stage, options, baseline), key=rank)
        count = max(0, stage.fixed_exchanges + len(upgrades) - target)
        for _, name, index in upgrades[:count]:
            choices[name] = index
    return choices


def _fewest_exchanges(stages, options, baseline, key_room):
    """Exact minimum peak, then total, when the body limit cannot bind."""
    upgrades_by_stage = []
    for stage in stages:
        upgrades = sorted(_stage_upgrades(stage, options, baseline))
        worst = stage.fixed_exchanges + len(upgrades)
        prefix = tuple(accumulate((delta for delta, _, _ in upgrades), initial=0))
        upgrades_by_stage.append((worst, upgrades, prefix))

    low = max(stage.fixed_exchanges for stage in stages)
    high = max(worst for worst, _, _ in upgrades_by_stage)
    while low < high:
        mid = (low + high) // 2
        required = sum(prefix[max(0, worst - mid)] for worst, _, prefix in upgrades_by_stage)
        if required <= key_room:
            high = mid
        else:
            low = mid + 1
    choices = baseline.copy()
    optional = []
    for worst, upgrades, _ in upgrades_by_stage:
        count = max(0, worst - low)
        for delta, name, index in upgrades[:count]:
            choices[name] = index
            key_room -= delta
        optional.extend(upgrades[count:])
    for delta, name, index in sorted(optional):
        if delta > key_room:
            break
        choices[name] = index
        key_room -= delta
    return choices


def _trim(candidates: dict[tuple[int, ...], _State]) -> list[_State]:
    if len(candidates) <= _MAX_STATES:
        return list(candidates.values())
    # Keep promising objectives and cheap prefixes in both resource dimensions.
    # Dict insertion order and explicit rank/tie keys make truncation repeatable.
    ranked = sorted(candidates.values(), key=_State.rank)
    distinct = dict.fromkeys(ranked[:_MAX_STATES // 2])
    for resource in ("keys", "body"):
        cheap = sorted(ranked, key=lambda state: getattr(state, resource))
        distinct.update(dict.fromkeys(cheap[:_MAX_STATES // 4]))
    for state in ranked:
        if len(distinct) == _MAX_STATES:
            break
        distinct[state] = None
    return list(distinct)


def _bounded_choice(stages, options, baseline, key_limit, body_limit, best):
    """Bounded multiple-choice DP; exact if no frontier is trimmed."""
    # Lower bounds used to reject prefixes that cannot fit any suffix.
    required_keys = sum(variants[baseline[name]].keys for name, variants in options.items())
    required_body = sum(variants[baseline[name]].body for name, variants in options.items())
    fixed_peak = max(stage.fixed_exchanges for stage in stages)
    states = [_State(0, 0, 0, fixed_peak, 0, 0, 0)]
    for stage in stages:
        states = [replace(state, current=stage.fixed_exchanges) for state in states]
        for slot in stage.short_floors:
            name = slot.operation_id
            variants = options[name]
            minimum = variants[baseline[name]]
            required_keys -= minimum.keys
            required_body -= minimum.body
            candidates = {}
            for state in states:
                for index, item in enumerate(variants):
                    keys, body = state.keys + item.keys, state.body + item.body
                    if keys + required_keys > key_limit or body + required_body > body_limit:
                        continue
                    current = state.current + item.extra_exchange
                    peak = max(state.peak, current)
                    extra = state.extra + item.extra_exchange
                    if (peak, extra) > (best.peak, best.extra):
                        continue
                    choice = _State(keys, body, state.cost + item.cost_ns, peak, extra, current, state.code * 3 + index)
                    signature = keys, body, peak, extra, current
                    previous = candidates.get(signature)
                    if previous is None or (choice.cost, choice.code) < (previous.cost, previous.code):
                        candidates[signature] = choice
            states = _trim(candidates)
    return min((best, *states), key=_State.rank)


def _global_choice(
    schedule: GlobalFloorSchedule, slots: Sequence[ExactSessionSlot], options: dict[str, tuple[_Encoding, ...]],
    *, target_bytes: int, reserved_keys: int, reserved_body: int, max_keys: int, max_body: int,
    step_exchange_target: int | None = None,
) -> dict[str, _Encoding]:
    if (
        type(schedule.stages) is not tuple or not 1 <= len(schedule.stages) <= _MAX_STAGES
        or any(type(stage) is not GlobalFloorStage or type(stage.short_floors) is not tuple
               or type(stage.fixed_exchanges) is not int or stage.fixed_exchanges < len(stage.short_floors)
               for stage in schedule.stages)
        or any(type(size) is not int or size < 0 for size in (schedule.lookup_key_bytes, schedule.lookup_body_bytes))
        or sum(len(stage.short_floors) for stage in schedule.stages) != len(slots)
        or tuple(slot for stage in schedule.stages for slot in stage.short_floors) != tuple(slots)
        or len(slots) > 4096 or len(options) != len(slots)
    ):
        raise SharedMPCError("global floor schedule does not match admitted short slots")
    stages = tuple(
        replace(stage, short_floors=tuple(sorted(stage.short_floors, key=lambda slot: slot.operation_id)))
        for stage in schedule.stages
    )
    # In each supported encoding set the minimum-key choice also minimizes
    # the material body. Its quote certifies soft and hard feasibility.
    baseline = {
        name: min(range(len(variants)), key=lambda i: (variants[i].keys, variants[i].body, variants[i].cost_ns))
        for name, variants in options.items()
    }
    keys = min(max_keys, ADAPTIVE_KEY_LIMIT - schedule.lookup_key_bytes) - reserved_keys
    body = min(max_body, ADAPTIVE_BODY_LIMIT - schedule.lookup_body_bytes) - reserved_body
    target = target_bytes - schedule.lookup_key_bytes - reserved_keys
    if step_exchange_target is not None:
        indices = _least_keys_for_target(stages, options, baseline, step_exchange_target)
        selected = _state_for_choices(stages, options, indices)
        if selected.keys > min(keys, target):
            required = selected.keys + reserved_keys + schedule.lookup_key_bytes
            raise SharedMPCError(
                f"global floor exchange target {step_exchange_target} requires at least "
                f"{required} key bytes per party",
            )
        if selected.body > body:
            raise SharedMPCError("minimum-key global floor allocation exceeds the material body budget")
        return {name: options[name][index] for name, index in indices.items()}
    best = _state_for_choices(stages, options, baseline)
    if best.keys > keys or best.body > body:
        raise SharedMPCError("split-byte session exceeds aggregate or stage material budget")
    keys = max(best.keys, min(keys, target))
    if keys + 33 * sum(prod(slot.shape) for slot in slots) <= body:
        seed = _fewest_exchanges(stages, options, baseline, keys - best.keys)
        best = _state_for_choices(stages, options, seed)

    chosen = _bounded_choice(stages, options, baseline, keys, body, best).code
    result = {}
    for stage in reversed(stages):
        for slot in reversed(stage.short_floors):
            chosen, index = divmod(chosen, 3)
            result[slot.operation_id] = options[slot.operation_id][index]
    return result
