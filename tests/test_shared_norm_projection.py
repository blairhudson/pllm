import asyncio

import numpy as np
import pytest

from pllm.metrics.shared_norm_projection import _prepare, _sample, projection_oracle, run_projection_benchmark
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, SharedMPCError
from pllm.runtime.shared_norm_projection import SharedNormProjection
from pllm.runtime.shared_session import SessionStatus


def _matrix(coefficients, multipliers, scale):
    return PublicQuantizedMatrix(np.array(coefficients), np.array(multipliers), scale)


def test_mixed_projection_scales_restore_order_and_match_signed_oracle():
    values = np.array([[-7, -1, 5], [7, 1, -3]], dtype=np.int64)
    inverse = np.array([[3], [-5]], dtype=np.int64)
    gamma = np.array([3, -2, 5], dtype=np.int64)
    matrices = (
        _matrix([[1, -2, 3]], [3], 4),
        _matrix([[0, 0, 0], [-2, 2, -3]], [1, 1], 1),
        _matrix([[-1, 2, -3], [3, 1, -2]], [3, 1], 4),
        _matrix([[1, 1, 1]], [7], 2),
    )
    expected = projection_oracle(values, inverse, gamma, matrices, 4)
    assert [array.tolist() for array in expected] == [
        [[3], [0]], [[0, 1], [0, 7]], [[-3, -6], [0, -7]], [[-7], [-11]],
    ]
    measurements = []
    for batched in (False, True):
        plan = SharedNormProjection("value", "inverse", (2, 3), 4, 7, 5, gamma, matrices, batched=batched)
        measurements.append(asyncio.run(_sample(plan, values, inverse, expected)))
    serial, fused = measurements
    assert serial["sends_by_holder"] == [10, 10]
    assert fused["sends_by_holder"] == [8, 8]
    assert fused["fresh_material_body_bytes_by_holder"] == serial["fresh_material_body_bytes_by_holder"]
    assert sum(fused["online_peer_frame_bytes_by_holder"]) < sum(serial["online_peer_frame_bytes_by_holder"])


@pytest.mark.parametrize(("inverse", "gamma"), [(2, 4), (4, 2)])
def test_moving_a_floor_through_projection_changes_signed_semantics(inverse, gamma):
    # A half-scale inverse or half-scale gamma each rounds the two -1 lanes
    # separately. Delaying either nontrivial floor through the dot gives -1.
    values = np.array([[-1, -1]], dtype=np.int64)
    inv = np.array([[inverse]], dtype=np.int64)
    weights = np.array([gamma, gamma], dtype=np.int64)
    matrix = _matrix([[1, 1]], [1], 1)
    expected = (np.array([[-2]], dtype=np.int64),)
    assert inverse * gamma * sum(values[0]) // (4 * 4) == -1
    assert projection_oracle(values, inv, weights, (matrix,), 4)[0].item() == -2
    plan = SharedNormProjection("value", "inverse", (1, 2), 4, 1, 4, weights, (matrix,))
    asyncio.run(_sample(plan, values, inv, expected))


def test_strict_bounds_and_public_snapshot():
    shape = (1, 2)
    gamma = np.array([1, -1])
    matrix = _matrix([[1, 2]], [1], 4)
    plan = SharedNormProjection("value", "inverse", shape, 4, 3, 3, gamma, (matrix,))
    gamma[:] = 100
    matrix.coefficients.setflags(write=True)
    matrix.coefficients[:] = 111
    expected = (np.array([[-1]], dtype=np.int64),)
    asyncio.run(_sample(plan, np.array([[-3, 1]]), np.array([[3]]), expected))
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        SharedNormProjection("value", "inverse", shape, 4, 1 << 61, 2, gamma, (matrix,))
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        SharedNormProjection("value", "inverse", shape, 4, 3, 2,
                             np.array([-(1 << 63), 0]), (matrix,))
    with pytest.raises(SharedMPCError, match="signed truncation range"):
        SharedNormProjection("value", "inverse", shape, 4, 4, 4, gamma,
                             (_matrix([[1, 1]], [1 << 62], 4),))


@pytest.mark.parametrize("wrong_tensor", [False, True])
def test_plan_rejects_replay_or_shape_mismatch_and_retires_local_inventory(wrong_tensor):
    async def check():
        plan = SharedNormProjection("value", "inverse", (1, 2), 4, 3, 3, np.array([4, 4]),
                                    (_matrix([[1, 1]], [1], 4),))
        dealer, parties, _ = _prepare(plan)
        values = dealer.split([[-1, 2]], "value", scale=4)
        inverse = dealer.split([[3, 3]] if wrong_tensor else [[3]], "inverse", scale=4)
        try:
            if not wrong_tensor:
                await asyncio.gather(*(plan.run(p, values[i], inverse[i]) for i, p in enumerate(parties)))
            party = parties[0]
            sent = party.peer.stats.sent_frames
            match = "input or exact admission" if wrong_tensor else "mask is unavailable"
            with pytest.raises(SharedMPCError, match=match):
                await plan.run(party, values[0], inverse[0])
            assert party.preprocessing.remaining == 0
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.peer.stats.sent_frames == sent
        finally:
            for party in parties:
                party.preprocessing.cancel()
                await party.peer.close()

    asyncio.run(check())


def test_local_benchmark_accounts_for_both_holder_directions():
    report = asyncio.run(run_projection_benchmark(width=8, repetitions=1))
    assert report["exact_oracle_lanes_per_sample"] == 10
    for arm, projection_sends in (("unfused", 36), ("batched", 12)):
        row = report["arms"][arm]
        assert row["projection_sends_per_holder"] == projection_sends
        assert row["samples"][0]["sends_by_holder"] == [25 + projection_sends] * 2
