"""Global floor allocation against exhaustive choices and SDK preflight."""

from dataclasses import replace
from itertools import product
from random import Random

import pytest

from pllm.runtime import shared_global, shared_wide
from pllm.runtime.shared_adaptive import (
    ADAPTIVE_BODY_LIMIT,
    ADAPTIVE_KEY_LIMIT,
    AdaptiveComparisonPolicy,
    _encodings,
    adaptive_comparison_policy,
    allocate_short_floors,
)
from pllm.runtime.shared_floor_pack import packed_floor_key_bytes
from pllm.runtime.shared_global import GLOBAL_KEY_TARGET_BYTES, GlobalFloorSchedule, GlobalFloorStage
from pllm.runtime.shared_mpc import ExactSessionSlot, SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule


def _stage(fixed, *shifts_and_lanes, prefix):
    return GlobalFloorStage(
        tuple(ExactSessionSlot(f"{prefix}.{i}", (lanes,), bits, "fss")
              for i, (bits, lanes) in enumerate(shifts_and_lanes)),
        fixed,
    )


def _allocate(stages, policy, *, keys, body, lookup_keys=0, lookup_body=0, reserved_keys=0, reserved_body=0):
    schedule = GlobalFloorSchedule(tuple(stages), lookup_key_bytes=lookup_keys, lookup_body_bytes=lookup_body)
    slots = tuple(slot for stage in stages for slot in stage.short_floors)
    with adaptive_comparison_policy(policy, global_schedule=schedule):
        direct, compact, packed = allocate_short_floors(
            slots, reserved_key_bytes=reserved_keys, reserved_body_bytes=reserved_body,
            max_key_bytes=keys, max_body_bytes=body,
        )
    assert direct | packed == {slot.operation_id for slot in slots}
    assert not direct & packed and compact <= direct
    return tuple(0 if slot.operation_id in packed else 1 if slot.operation_id in compact else 2 for slot in slots)


def _rank(stages, options, indices):
    flat = iter(zip(options, indices, strict=True))
    keys = body = cost = peak = extra = 0
    for stage in stages:
        rounds = stage.fixed_exchanges
        for _ in stage.short_floors:
            variants, index = next(flat)
            option = variants[index]
            keys += option.keys
            body += option.body
            cost += option.cost_ns
            rounds += option.name == "packed"
            extra += option.name == "packed"
        peak = max(peak, rounds)
    return peak, extra, cost, keys, body, indices


@pytest.mark.parametrize("body_binds", [True, False])
def test_global_matches_exhaustive_small_schedules(body_binds):
    rng = Random(42)
    for _ in range(20):
        stages = tuple(
            _stage(fixed, *((rng.randint(1, 10), rng.randint(1, 4)) for _ in range(2)), prefix=prefix)
            for fixed, prefix in ((5, "a"), (7, "b"))
        )
        policy = replace(AdaptiveComparisonPolicy(), exchange_ns=90_000)
        options = [_encodings(slot, policy) for stage in stages for slot in stage.short_floors]
        baseline_keys = sum(min(option.keys for option in variants) for variants in options)
        baseline_body = sum(min(option.body for option in variants) for variants in options)
        keys = baseline_keys + rng.randint(0, 800)
        body = baseline_body + rng.randint(0, 650) if body_binds else 100_000
        legal = [
            rank for choice in product(range(3), repeat=len(options))
            if (rank := _rank(stages, options, choice))[3] <= keys and rank[4] <= body
        ]
        assert _allocate(stages, policy, keys=keys, body=body) == min(legal)[-1]


def test_global_minimizes_peak_before_total_and_pins_lookup_bytes():
    # Updating either early cheap floor costs less, but only the later
    # promotion reduces the two-pair peak.
    stages = (_stage(3, (4, 1), (4, 1), prefix="a"), _stage(6, (4, 2), prefix="b"))
    policy = replace(AdaptiveComparisonPolicy(), key_target_bytes=405)
    options = [_encodings(slot, policy) for stage in stages for slot in stage.short_floors]
    baseline = sum(group[0].keys for group in options)
    later_delta = options[2][1].keys - options[2][0].keys
    lookup_bytes = policy.key_target_bytes - baseline - later_delta - 5
    choice = _allocate(stages, policy, keys=900, body=900, lookup_keys=lookup_bytes, reserved_keys=5)
    assert choice == (0, 0, 1)
    # Unattainable soft target buys only minimum-key material.
    assert _allocate(stages, replace(policy, key_target_bytes=1), keys=900, body=900) == (0, 0, 0)


def test_global_explicit_full_key_cap_can_choose_past_1_8_mib():
    stages = (_stage(1, (8, 9000), prefix="large"),)
    full_cap = AdaptiveComparisonPolicy(key_target_bytes=ADAPTIVE_KEY_LIMIT)
    soft_target = replace(full_cap, key_target_bytes=GLOBAL_KEY_TARGET_BYTES)
    limits = dict(keys=ADAPTIVE_KEY_LIMIT, body=ADAPTIVE_BODY_LIMIT)
    assert _allocate(stages, full_cap, **limits) == (1,)
    assert _allocate(stages, soft_target, **limits) == (0,)


def test_global_exchange_target_minimizes_keys_and_enforces_reserves():
    stages = (_stage(3, (4, 1), (6, 3), prefix="a"), _stage(4, (4, 1), (4, 2), prefix="b"))
    policy = AdaptiveComparisonPolicy(step_exchange_target=5)
    options = [_encodings(slot, policy) for stage in stages for slot in stage.short_floors]
    legal = [
        rank for choice in product(range(3), repeat=len(options))
        if (rank := _rank(stages, options, choice))[0] <= policy.step_exchange_target
    ]
    expected = min(legal, key=lambda rank: (rank[3], rank[4]))
    limits = dict(keys=900, body=2000, lookup_keys=56, reserved_keys=64)
    required = expected[3] + limits["lookup_keys"] + limits["reserved_keys"]
    assert _allocate(stages, replace(policy, key_target_bytes=required), **limits) == expected[-1]
    with pytest.raises(SharedMPCError, match=f"at least {required} key bytes per party"):
        _allocate(stages, replace(policy, key_target_bytes=required - 1), **limits)
    with pytest.raises(SharedMPCError, match="below the fixed stage cost"):
        _allocate(stages, replace(policy, step_exchange_target=3), **limits)
    with pytest.raises(SharedMPCError, match="material body budget"):
        _allocate(stages, policy, **dict(limits, body=expected[4] - 1))
    with pytest.raises(SharedMPCError, match="requires a global"):
        with adaptive_comparison_policy(policy):
            pytest.fail("scoped an exchange target without stage geometry")


def test_global_accounts_for_lookup_body_once_with_residual_limit():
    stage = _stage(1, (4, 1), prefix="body")
    policy = AdaptiveComparisonPolicy()
    min_body = min(codec.body for codec in _encodings(stage.short_floors[0], policy))
    lookup_body = ADAPTIVE_BODY_LIMIT - min_body - 24
    assert _allocate(
        (stage,), policy, keys=ADAPTIVE_KEY_LIMIT, body=min_body + 24,
        lookup_body=lookup_body, reserved_body=24,
    ) == (0,)
    with pytest.raises(SharedMPCError, match="material budget"):
        _allocate(
            (stage,), policy, keys=ADAPTIVE_KEY_LIMIT, body=ADAPTIVE_BODY_LIMIT,
            lookup_body=lookup_body, reserved_body=25,
        )


def test_global_is_deterministic_with_ties_and_scoped_reset():
    stage = _stage(2, (4, 1), (4, 1), prefix="equal")
    policy = AdaptiveComparisonPolicy()
    variants = _encodings(stage.short_floors[0], policy)
    budget = variants[0].keys + variants[1].keys
    reverse = replace(stage, short_floors=stage.short_floors[::-1])
    result = _allocate((stage,), policy, keys=budget, body=2000)
    assert result == (0, 1)
    assert _allocate((reverse,), policy, keys=budget, body=2000) == result[::-1]
    with adaptive_comparison_policy(policy, global_schedule=GlobalFloorSchedule((stage,))):
        with adaptive_comparison_policy(policy):
            assert allocate_short_floors(
                stage.short_floors, reserved_key_bytes=0, reserved_body_bytes=0, max_key_bytes=budget, max_body_bytes=2000,
            )[1] == {"equal.0"}
        with pytest.raises(SharedMPCError, match="does not match admitted short slots"):
            allocate_short_floors(
                reverse.short_floors, reserved_key_bytes=0, reserved_body_bytes=0, max_key_bytes=budget, max_body_bytes=2000,
            )


def test_global_beam_is_bounded_and_seed_preserves_optimal_rounds(monkeypatch):
    stages = (
        _stage(6, (4, 1), (5, 2), (7, 3), prefix="a"),
        _stage(8, (4, 2), (5, 1), (8, 3), prefix="b"),
    )
    width = 4
    monkeypatch.setattr(shared_global, "_MAX_STATES", width)
    trimmed = []
    trim = shared_global._trim

    def checked_trim(candidates):
        assert len(candidates) <= 3 * width
        trimmed.append(len(candidates) > width)
        result = trim(candidates)
        assert len(result) <= width
        return result

    monkeypatch.setattr(shared_global, "_trim", checked_trim)
    policy = AdaptiveComparisonPolicy()
    options = [_encodings(slot, policy) for stage in stages for slot in stage.short_floors]
    keys, body = 1150, 20_000
    oracle = min(rank for choice in product(range(3), repeat=len(options))
                 if (rank := _rank(stages, options, choice))[3] <= keys)
    actual = _allocate(stages, policy, keys=keys, body=body)
    assert _rank(stages, options, actual)[:2] == oracle[:2]
    assert any(trimmed)


@pytest.mark.parametrize(("name", "floors", "core", "limits", "error"), [
    ("elements", (("floor", (16_385,), 1),), {}, {"opened_element_budget": 20_000}, "opening budget"),
    ("keys", (("floor", (5000,), 16),), {}, {"max_key_bytes_per_party": 4 << 20}, "material budget"),
    ("body", (("floor", (1,), 1),), {"core": (350_000,)}, {"max_material_body_bytes_per_party": 9 << 20},
     "material budget"),
])
def test_global_sdk_overcaps_are_refused_before_issuance(monkeypatch, name, floors, core, limits, error):
    slots, _ = exact_probe_schedule(floors, "hybrid_tree")
    steps = [(slots, core)]
    geometry = GlobalFloorSchedule.from_wide_steps(steps)

    def forbidden(*args, **kwargs):
        pytest.fail("global allocation issued material before admission")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden)
    with adaptive_comparison_policy(AdaptiveComparisonPolicy(), global_schedule=geometry):
        with pytest.raises(SharedMPCError, match=error):
            shared_wide.prepare_wide_steps(name, "a" * 64, steps, adaptive_comparisons=True, **limits)


def test_global_sdk_exchange_target_charges_packed_wide_keys_before_issuance(monkeypatch):
    slots, _ = exact_probe_schedule((("short", (7,), 5), ("wide", (2,), 16)), "hybrid_tree")
    steps = [(slots, {"core": (2,)})]
    geometry = GlobalFloorSchedule.from_wide_steps(steps, wide_arithmetic=True)
    required = packed_floor_key_bytes(5, 7) + packed_floor_key_bytes(16, 2)

    def forbidden(*args, **kwargs):
        pytest.fail("issued floor material for an infeasible exchange target")

    monkeypatch.setattr(shared_wide, "_issue_step", forbidden)
    policy = AdaptiveComparisonPolicy(key_target_bytes=required - 1, step_exchange_target=3)
    with adaptive_comparison_policy(policy, global_schedule=geometry):
        with pytest.raises(SharedMPCError, match=f"at least {required} key bytes per party"):
            shared_wide.prepare_wide_steps(
                "floor-exchange-target", "a" * 64, steps, adaptive_comparisons=True,
                wide_arithmetic=True, pack_short_controls=True, pack_wide_controls=True,
            )


def test_global_wide_arithmetic_geometry_changes_only_fixed_exchanges():
    slots, _ = exact_probe_schedule(
        (("short", (2,), 8), ("wide", (2,), 16), ("tree", (2,), 12)), "hybrid_tree",
    )
    steps = [(slots, {"core": (2,)})]
    split, arithmetic = (
        GlobalFloorSchedule.from_wide_steps(steps, wide_arithmetic=wide)
        for wide in (False, True)
    )
    assert split.stages[0].short_floors == arithmetic.stages[0].short_floors == (slots[0],)
    assert split.stages[0].fixed_exchanges - arithmetic.stages[0].fixed_exchanges == 2
