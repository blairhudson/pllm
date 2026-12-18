from dataclasses import replace

import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_layer_probe import _arm, _fixture, run_shared_layer_probe
from pllm.runtime.shared_layer import NetworkSharedLayer
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_party import NetworkSharedMLP
from pllm.runtime.shared_session import SessionStatus


@pytest.mark.asyncio
async def test_layer_keeps_oracle_parity_across_residency_batching_and_carry_methods():
    report = await run_shared_layer_probe(rtt_ms=1)
    for arm in report["arms"]:
        sample = arm["wan"]
        assert sample["enforced"]
        assert sample["total_stream_bytes"] == arm["handshake_bytes"] + sum(
            sum(step["directed_tcp_bytes"]) for step in arm["steps"]
        )
        for party in sample["parties"].values():
            assert party["upload"]["bytes_per_second"] == 5e6
            assert party["download"]["bytes_per_second"] == 12.5e6
    for steps in zip(*(arm["steps"] for arm in report["arms"]), strict=True):
        assert len({step["last_row_sha256"] for step in steps}) == 1
    replay, resident, batched, hybrid = [arm["steps"][1] for arm in report["arms"]]
    assert replay["query_rows"] == 4 and resident["query_rows"] == 1
    assert replay["dependent_duplex_rounds"] == resident["dependent_duplex_rounds"]
    assert replay["material_per_party"]["body_bytes"] == 4 * resident["material_per_party"]["body_bytes"]
    assert resident["material_per_party"] == batched["material_per_party"]
    assert hybrid["dependent_duplex_rounds"] < batched["dependent_duplex_rounds"] < resident["dependent_duplex_rounds"]
    assert sum(hybrid["directed_tcp_bytes"]) < sum(batched["directed_tcp_bytes"])


@pytest.mark.asyncio
async def test_round_reductions_preserve_rows_and_charge_packed_carries_per_lane():
    report = await run_shared_layer_probe(rtt_ms=1, compare_rounds=True)
    for index, (rounds, extra_lanes) in enumerate([([136, 132, 112, 90], 36), ([136, 130, 110, 88], 12)]):
        steps = [arm["steps"][index] for arm in report["arms"]]
        assert len({s["last_row_sha256"] for s in steps}) == 1
        assert [s["dependent_duplex_rounds"] for s in steps] == rounds
        baseline, reduced, tree, staircase = [s["material_per_party"] for s in steps]
        assert reduced["body_bytes"] < baseline["body_bytes"]
        assert tree["carry_triples"] == reduced["carry_triples"] + extra_lanes
        assert tree["body_bytes"] == reduced["body_bytes"] + 24 * extra_lanes
        assert staircase["body_bytes"] > tree["body_bytes"]
        assert sum(steps[-1]["directed_tcp_bytes"]) < sum(steps[0]["directed_tcp_bytes"])


def test_layer_rejects_incompatible_geometry_and_out_of_capacity_steps():
    plan, _ = _fixture(True)
    with pytest.raises(SharedMPCError, match="requires staircase"):
        replace(plan, tight_attention_bound=True)
    with pytest.raises(SharedMPCError, match="geometry"):
        replace(plan, output=plan.attention.projection)
    with pytest.raises(SharedMPCError, match="matching scales"):
        replace(plan, mlp=replace(plan.mlp, up_scale=8))
    with pytest.raises(SharedMPCError, match="step"):
        plan.schedule("layer", 3, 5)


@pytest.mark.asyncio
async def test_failed_mlp_retires_appended_kv_and_unused_decode_inventory(monkeypatch):
    layers = []
    run = NetworkSharedLayer.run

    async def track(layer, *args, **kwargs):
        layers.append(layer)
        return await run(layer, *args, **kwargs)

    async def fail_after_attention(mlp, *args, **kwargs):
        layer = next(r for r in layers if r.party is mlp.party)
        assert layer.attention.cache_tensors()[0].shape[2] == 3
        assert mlp.party.preprocessing.remaining > 0
        raise RuntimeError("injected MLP failure")

    monkeypatch.setattr(NetworkSharedLayer, "run", track)
    monkeypatch.setattr(NetworkSharedMLP, "run", fail_after_attention)
    with pytest.raises(ExceptionGroup) as exc:
        await _arm(LinkConditions(latency_ms=0.5), True, True, "beaver")
    assert exc.value.subgroup(RuntimeError) is not None
    assert any(str(e) == "injected MLP failure" for e in exc.value.exceptions)
    assert len(layers) == 2
    for layer in layers:
        assert layer.party.peer.state.status is SessionStatus.ABORTED
        assert layer.party.preprocessing.remaining == 0
        with pytest.raises(SharedMPCError, match="inactive"):
            layer.attention.cache_tensors()
