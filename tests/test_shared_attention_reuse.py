import asyncio
from dataclasses import replace
from math import prod

import numpy as np
import pytest

from pllm.metrics.shared_attention_reuse_probe import run_shared_attention_reuse_probe
from pllm.metrics.shared_kv_probe import attention_oracle
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_prefix import NetworkSharedPrefixAttention
from pllm.runtime.shared_session import SessionStatus, SharedPeerConnection
from pllm.runtime.shared_sustained import NetworkSustainedFeedback
from test_shared_attention_zero import _fixture, _schedule
from test_shared_reciprocal import _local


def _enable_reuse(plan):
    layers = tuple(replace(layer, reuse_attention=True) for layer in plan.feedback.layers)
    return replace(plan, feedback=replace(plan.feedback, layers=layers))


def test_reuse_schedule_changes_only_attention_shapes_in_shared_prefix():
    plan, _ = sustained_fixture(decisions=4, score_method="zero_square")
    layer = plan.feedback.layers[0]
    reuse = replace(layer, reuse_attention=True)
    assert layer.reuse_attention is False
    assert layer.bounds == reuse.bounds
    assert layer.schedule("layer", 2, 4) == reuse.schedule("layer", 2, 4)
    control = layer.schedule("layer", 2, 4, batch=2, shared_prefix=True)
    optimized = reuse.schedule("layer", 2, 4, batch=2, shared_prefix=True)
    assert [(name, shift) for name, _, shift in control[0]] == [
        (name, shift) for name, _, shift in optimized[0]
    ]
    assert control[1].keys() == optimized[1].keys()
    for old, new in zip(control[0], optimized[0], strict=True):
        if ".attention." in old[0]:
            assert prod(new[1]) < prod(old[1])
        else:
            assert new == old
    for name, shape in control[1].items():
        if ".attention." in name:
            assert prod(optimized[1][name]) < prod(shape)
        else:
            assert optimized[1][name] == shape
    assert optimized[1]["layer.4.attention.qk.0"] == (1, 2, 3, 4, 2)
    with pytest.raises(SharedMPCError, match="reuse_attention must be a boolean"):
        replace(layer, reuse_attention=1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("score", "reciprocal", "reduced"), [
    ("standard", "newton", False),
    ("standard", "newton", True),
    ("zero_square", "lookup", True),
    ("raw", "lookup", True),
    ("after_first_floor", "lookup", True),
])
async def test_three_queries_match_independent_branches_with_tiled_resident_history(score, reciprocal, reduced):
    baseline, hidden = _fixture()
    plan = replace(baseline, score_method=score, reciprocal_method=reciprocal, reduced_rounds=reduced)
    steps = (hidden[:, :3], hidden[:, [3, 2, 4]])
    schedules = [
        _schedule(plan.operations("kv", batch=2, query_tokens=2, key_tokens=stop,
                                  hidden_bound=41, reuse_attention=True))
        for stop in (2, 4)
    ]
    history = hidden[:, :0]
    async with _local(schedules) as (dealer, parties, rounds, _, _):
        runners = [NetworkSharedPrefixAttention(party, plan, prefix="kv", maximum_tokens=4, reuse_attention=True)
                   for party in parties]
        for index, (rows, selected) in enumerate(zip(steps, (2, 1), strict=True)):
            position = 2 * index
            previous = [runner.cache_tensors() for runner in runners] if position else []
            shares = dealer.split(rows, f"input.{index}", scale=plan.scale)
            outputs = await asyncio.gather(*(runner.run(share, position=position, hidden_bound=41)
                                             for runner, share in zip(runners, shares, strict=True)))
            branches = [
                attention_oracle(plan, np.concatenate((history, rows[:, [0, candidate]]), axis=1))
                for candidate in (1, 2)
            ]
            expected = np.stack((branches[0][0][:, :, -2], branches[0][0][:, :, -1],
                                 branches[1][0][:, :, -1]), axis=2)
            np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
            assert np.any(expected[:, :, 1] != expected[:, :, 2])
            for runner in runners:
                staged = runner.candidate_tensors()
                assert all(tensor.party == runner.party.runtime.party for tensor in staged)
                runner.commit(*(
                    replace(tensor, values=np.ascontiguousarray(tensor.values[:, :, selected:selected + 1]))
                    for tensor in staged
                ))
            state = [runner.cache_tensors() for runner in runners]
            if previous:
                for old, new in zip(previous, state, strict=True):
                    for before, after in zip(old, new, strict=True):
                        np.testing.assert_array_equal(before.values, after.values[:, :, :position])
            history = np.concatenate((history, rows[:, [0, selected]]), axis=1)
            for pair, reference in zip(zip(*state, strict=True), branches[selected - 1][1:3], strict=True):
                np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), reference)
            assert [runner.projected_rows for runner in runners] == [3 * (index + 1)] * 2
        assert all(party.preprocessing.remaining == 0 and party.peer.stats.sent_frames == rounds for party in parties)


@pytest.mark.asyncio
async def test_budgeted_reuse_preserves_every_generated_prefix():
    report = await run_shared_attention_reuse_probe(decisions=4, rtt_ms=1, native_threads=0)
    control, reuse = report["arms"]
    assert control["tokens"] == reuse["tokens"] == [0, 1, 0, 1]
    assert control["kv_sha256_by_decision"] == reuse["kv_sha256_by_decision"]
    assert reuse["dependent_duplex_rounds"] <= control["dependent_duplex_rounds"]
    assert reuse["floor_elements"] < control["floor_elements"]
    assert all(after < before for before, after in zip(control["directed_tcp_bytes"], reuse["directed_tcp_bytes"]))


@pytest.mark.asyncio
async def test_reuse_cancellation_burns_later_inventory_and_discards_resident_history(monkeypatch):
    plan, prompt = sustained_fixture(decisions=6, score_method="zero_square")
    plan = _enable_reuse(plan)
    schedules = plan.schedule()
    ready = [asyncio.Event(), asyncio.Event()]
    blocked = asyncio.Event()
    exchange = SharedPeerConnection.exchange

    async def interrupt(peer, kind, operation_id, payload):
        if operation_id == "layer1.4.attention.qk.0":
            ready[peer.state.party].set()
            await blocked.wait()
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", interrupt)
    async with _local(schedules) as (dealer, parties, _, _, _):
        runners = [NetworkSustainedFeedback(party, plan) for party in parties]
        shares = dealer.split(prompt, "prompt", scale=plan.feedback.layers[0].attention.scale)
        await asyncio.gather(*(runner.run(share) for runner, share in zip(runners, shares, strict=True)))
        for runner in runners:
            party = runner.party
            with pytest.raises(SharedMPCError, match="consumed"):
                party.preprocessing.take_multiplication(
                    party.runtime.session_id, "layer0.2.attention.qk.0",
                    schedules[0][1]["layer0.2.attention.qk.0"], party.runtime.party,
                )
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(runner.run()) for runner in runners]
            async with asyncio.timeout(5):
                await asyncio.gather(*(event.wait() for event in ready))
            for task in tasks:
                task.cancel()
        for runner in runners:
            assert runner.position == 2
            assert runner.party.peer.state.status is SessionStatus.ABORTED
            assert runner.party.preprocessing.remaining == 0
            with pytest.raises(SharedMPCError, match="inactive"):
                runner.cache_tensors()
