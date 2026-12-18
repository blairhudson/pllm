from dataclasses import replace

import pytest

from pllm.metrics.shared_batch_probe import run_shared_batch_probe, shared_batch_dependency_paths
from pllm.metrics.shared_context_probe import reuse_prefix_attention
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_mpc import SharedMPCError


def _fixture():
    plan, _ = sustained_fixture(decisions=16, score_method="fusion", reciprocal_method="indexed")
    return reuse_prefix_attention(plan)


def test_fused_pair_witness_covers_every_opening_before_floor_expansion():
    paths = shared_batch_dependency_paths(_fixture())
    assert list(map(len, paths)) == [56] * 8
    for stop, path in zip(range(2, 17, 2), paths, strict=True):
        assert path[0] == f"layer0.{stop}.pre.square"
        assert path[26:28] == (f"layer0.{stop}.mlp.down_quantize.truncate", f"layer1.{stop}.pre.square")
        assert path[-2:] == (f"head.{stop}", f"commit.{stop}")


@pytest.mark.parametrize("change", ["tiled", "unstacked"])
def test_witness_rejects_graphs_with_different_dependencies(change):
    plan = _fixture()
    first, other = plan.feedback.layers
    if change == "tiled":
        first = replace(first, attention=replace(first.attention, key_tile_size=8))
    else:
        first = replace(first, batch_gate_up=False)
    plan = replace(plan, feedback=replace(plan.feedback, layers=(first, other)))
    with pytest.raises(SharedMPCError, match="batch dependency witness"):
        shared_batch_dependency_paths(plan)


def test_witness_rejects_schedule_drift(monkeypatch):
    plan = _fixture()
    schedule = type(plan).schedule

    def changed_schedule(self, **kwargs):
        stages = schedule(self, **kwargs)
        stages[0][0].pop(0)
        return stages

    monkeypatch.setattr(type(plan), "schedule", changed_schedule)
    with pytest.raises(SharedMPCError, match="differs from the SDK opening schedule"):
        shared_batch_dependency_paths(plan)


@pytest.mark.asyncio
async def test_measurement_rejects_frame_counts_below_witness(monkeypatch):
    async def inconsistent_cycle(*_):
        step = dict(dependent_duplex_rounds=55)
        return dict(status="measured", cycles=[dict(execution=dict(steps=[step]))] * 2)

    monkeypatch.setattr("pllm.metrics.shared_batch_probe._measure_cycles", inconsistent_cycle)
    with pytest.raises(SharedMPCError, match="contradict the dependency witness"):
        await run_shared_batch_probe(decisions=2, cycles=2, native_threads=0)
