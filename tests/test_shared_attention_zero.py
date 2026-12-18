import asyncio
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.metrics.shared_kv_probe import attention_oracle
from pllm.runtime.shared_attention import (
    NetworkSharedAttention,
    NetworkSharedKVAttention,
    SharedKVAttentionPlan,
)
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor, reconstruct
from pllm.runtime.shared_session import SessionStatus
from test_shared_reciprocal import _local, _run_metrics


_SQUARE_SLOTS = {"square", "square_truncate", "half_truncate"}


def _fixture():
    # Two query heads sharing one KV head, signed Q/K/V, tiled contexts, and a
    # projection floor whose conservative output bound is hidden_bound + 1.
    projection = PublicQuantizedMatrix(np.eye(4, dtype=np.int8), np.full(4, 2, dtype=np.int64), 2)
    plan = SharedKVAttentionPlan(projection, 2, 1, 1, 128, 1 << 16, key_tile_size=2)
    hidden = np.array([[
        [41, -41, 41, 40], [-41, 41, -41, -39], [26, -18, 25, 25],
        [-40, 39, 40, -19], [27, -29, -40, 34],
    ]], dtype=np.int64)
    return plan, hidden


def _operations(plan, *, start=0, stop=2, bound=41, kv_bound=None):
    return plan.operations(
        "kv", batch=1, query_tokens=stop - start, key_tokens=stop,
        hidden_bound=bound, kv_hidden_bound=kv_bound,
    )


def _schedule(operations):
    floors = [(op.operation_id, op.shape, op.shift) for op in operations if op.shift]
    products = {op.operation_id: op.shape for op in operations if not op.shift}
    return floors, products


@pytest.mark.parametrize("reduced,reciprocal", [(False, "newton"), (True, "newton"), (True, "lookup")])
def test_zero_square_schedule_only_removes_square_slots(reduced, reciprocal):
    baseline = replace(_fixture()[0], reduced_rounds=reduced, reciprocal_method=reciprocal)
    optimized = replace(baseline, score_method="zero_square")
    standard = _operations(baseline, start=2, stop=5, bound=40, kv_bound=41)
    expected = tuple(op for op in standard if op.operation_id.rsplit(".", 1)[-1] not in _SQUARE_SLOTS)
    assert len(standard) - len(expected) == (2 if reduced else 3)
    assert _operations(optimized, start=2, stop=5, bound=40, kv_bound=41) == expected


def test_zero_square_requires_a_strict_public_square_bound():
    baseline, _ = _fixture()
    plan = replace(baseline, score_method="zero_square")
    assert baseline.operations("kv", batch=1, query_tokens=1, key_tokens=1)
    # With width one, the SDK's public score bound is (raw // S) + 2.
    # Projection produces bound 42 or 43: 15² < 256, but 16² == 256.
    assert (42**2 // plan.scale + 2)**2 == 225 < 2 * plan.scale
    assert (43**2 // plan.scale + 2)**2 == 2 * plan.scale
    assert _operations(plan, bound=41)
    with pytest.raises(SharedMPCError, match="strictly below 2[*]S"):
        _operations(plan, bound=42)
    with pytest.raises(SharedMPCError, match="strictly below 2[*]S"):
        _operations(plan, start=1, bound=41, kv_bound=43)
    for bound, kv_bound in ((None, None), (0, None), (41.0, None), (41, 40)):
        with pytest.raises(SharedMPCError, match="positive hidden and KV bounds"):
            _operations(plan, bound=bound, kv_bound=kv_bound)


def test_zero_square_refuses_unknown_method_and_probabilistic_floors():
    baseline, _ = _fixture()
    party = SimpleNamespace(truncation_method="probabilistic")
    with pytest.raises(ValueError, match="score method is unsupported"):
        replace(baseline, score_method="unknown")
    with pytest.raises(ValueError, match="score method is unsupported"):
        NetworkSharedAttention(party, scale=baseline.scale, prefix="kv", score_method="unknown")
    with pytest.raises(SharedMPCError, match="requires exact truncation"):
        NetworkSharedAttention(party, scale=baseline.scale, prefix="kv", score_method="zero_square")
    with pytest.raises(SharedMPCError, match="requires exact truncation"):
        NetworkSharedKVAttention(
            party, replace(baseline, score_method="zero_square"), prefix="kv", maximum_tokens=2,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("qk_bound,match", [
    (43, "strictly below 2[*]S"),
    (48, "strictly below 2[*]S"),
    (92, "polynomial approximation range"),
    (1 << 31, "strict signed gap"),
    (41.0, "requires integer signed bounds"),
])
async def test_zero_square_runtime_rechecks_public_bounds_before_peer_work(qk_bound, match):
    party = SimpleNamespace(truncation_method="exact")
    attention = NetworkSharedAttention(party, scale=128, prefix="kv", score_method="zero_square")
    # These particular shares could never justify an unsafe public bound.
    # The stub exposes no runtime, so rejection must precede protocol work.
    zero = SharedTensor("test", "zero", 0, np.zeros((1, 1, 1, 1), dtype=np.uint64), 128)
    with pytest.raises(SharedMPCError, match=match):
        await attention.run(zero, zero, zero, query_bound=qk_bound, key_bound=qk_bound, value_bound=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend,reduced,saved", [
    ("beaver", False, 15), ("beaver", True, 9),
    ("hybrid_tree", False, 5), ("hybrid_tree", True, 3),
])
async def test_zero_square_kv_matches_oracle_and_saves_rounds(backend, reduced, saved):
    baseline, hidden = _fixture()
    baseline = replace(baseline, reduced_rounds=reduced)
    expected, keys, values, uniform = attention_oracle(baseline, hidden)
    assert not np.array_equal(expected[:, :, 1:], uniform[:, :, 1:])
    steps = ((0, 2, 41, 41), (2, 3, 26, 41), (3, 5, 40, 41))

    async def measure(plan):
        schedules = [
            _schedule(_operations(plan, start=start, stop=stop, bound=bound, kv_bound=kv_bound))
            for start, stop, bound, kv_bound in steps
        ]
        async with _local(schedules, backend) as (dealer, parties, rounds, material, sockets):
            runners = [NetworkSharedKVAttention(p, plan, prefix="kv", maximum_tokens=5) for p in parties]
            step_rounds = []
            prior_cache = None
            for start, stop, bound, _ in steps:
                before = parties[0].peer.stats.sent_frames
                shares = dealer.split(hidden[:, start:stop], f"input.{stop}", scale=plan.scale)
                result = await asyncio.gather(*(
                    runner.run(share, position=start, hidden_bound=bound)
                    for runner, share in zip(runners, shares, strict=True)
                ))
                step_rounds.append(parties[0].peer.stats.sent_frames - before)
                assert all(share.scale == plan.scale for share in result)
                np.testing.assert_array_equal(reconstruct(*result).view(np.int64), expected[:, :, start:stop])
                cache = [runner.cache_tensors() for runner in runners]
                for pair, clear in zip(zip(*cache, strict=True), (keys, values), strict=True):
                    np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), clear[:, :, :stop])
                if prior_cache is not None:
                    for old_pair, new_pair in zip(prior_cache, cache, strict=True):
                        for old, new in zip(old_pair, new_pair, strict=True):
                            np.testing.assert_array_equal(old.values, new.values[:, :, :start])
                prior_cache = cache
                assert [runner.projected_rows for runner in runners] == [stop, stop]
            return step_rounds, _run_metrics(parties, rounds, material, sockets)

    before, old = await measure(baseline)
    after, new = await measure(replace(baseline, score_method="zero_square"))
    assert [a - b for a, b in zip(before, after, strict=True)] == [saved] * len(steps)
    assert new[1] < old[1] and new[2] < old[2]
    print(f"local {backend}, reduced={reduced}: duplex rounds per step {before} -> {after}")


@pytest.mark.asyncio
async def test_zero_square_kv_retires_session_if_runtime_bound_differs_from_schedule():
    baseline, hidden = _fixture()
    plan = replace(baseline, score_method="zero_square")
    schedules = [_schedule(_operations(plan, bound=41))]
    async with _local(schedules, "beaver") as (dealer, parties, _, _, _):
        runners = [NetworkSharedKVAttention(p, plan, prefix="kv", maximum_tokens=2) for p in parties]
        shares = dealer.split(hidden[:, :2], "input", scale=plan.scale)
        errors = await asyncio.gather(*(
            runner.run(share, position=0, hidden_bound=42)
            for runner, share in zip(runners, shares, strict=True)
        ), return_exceptions=True)
        for error, runner, party in zip(errors, runners, parties, strict=True):
            assert isinstance(error, SharedMPCError) and "strictly below 2*S" in str(error)
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
            assert party.peer.stats.sent_frames == 1  # QKV projection floor; no attention openings.
            with pytest.raises(SharedMPCError, match="inactive"):
                runner.cache_tensors()
