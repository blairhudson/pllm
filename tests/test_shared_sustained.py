import asyncio
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_layer_probe import _oracle, measure_shared_steps
from pllm.metrics.shared_sustained_probe import measure_sustained_arm, run_shared_sustained_probe, sustained_fixture
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_sustained import NetworkSustainedFeedback
from pllm.runtime.shared_session import SharedPeerConnection, SessionStatus


def test_sustained_schedule_has_distinct_slots_and_constant_size_commits():
    plan, _ = sustained_fixture()
    operation_ids = set()
    assert len(plan.schedule()) == 8
    for stop, (floors, products) in enumerate(plan.schedule(), start=1):
        pos = 2 * stop
        names = [name for name, _, _ in floors] + list(products)
        assert len(names) == len(set(names))
        assert operation_ids.isdisjoint(names)
        operation_ids.update(names)
        assert products[f"commit.{pos}"] == (1, 9)
        assert dict((name, shape) for name, shape, _ in floors)[f"layer0.{pos}.qkv.truncate"] == (1, 3, 8)
        assert products[f"layer0.{pos}.attention.qk.0"] == (2, 2, 2, pos, 2)
    with pytest.raises(SharedMPCError, match="complete steps"):
        replace(plan, decisions=15)
    with pytest.raises(SharedMPCError, match="fit capacity"):
        replace(plan, decisions=18)


def test_probability_mass_bound_keeps_fixed_weights_across_capacity_and_rejects_outside_domain():
    plan, _ = sustained_fixture()
    layer = plan.feedback.layers[0]
    assert layer.bounds == replace(layer, capacity=2).bounds
    assert layer.bounds == replace(layer, capacity=layer.attention.probability_scale // 8).bounds
    assert layer.bounds[1] < replace(layer, bounded_probability_mass=False).bounds[1]
    with pytest.raises(SharedMPCError, match="fixed-point domain"):
        replace(layer, capacity=layer.attention.probability_scale // 8 + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("row", "first_token", "score_method"), [
    ([80, 24, 0, -23], 1, "standard"),
    ([52, 37, 52, -45], 0, "zero_square"),
])
async def test_sustained_lookahead_matches_serial_branch_and_tie(row, first_token, score_method):
    plan, _ = sustained_fixture(decisions=4, score_method=score_method)
    prompt = np.array([[row]], dtype=np.int64)
    if first_token == 0:
        hidden = prompt
        for layer in plan.feedback.layers:
            hidden, _, _ = _oracle(layer, hidden, check_decode=False)
        assert hidden[0, 0, plan.feedback.logits[0]] == hidden[0, 0, plan.feedback.logits[1]]
    link = LinkConditions(latency_ms=0.5)
    lookahead = await measure_sustained_arm(link, plan, prompt)
    serial = await measure_sustained_arm(link, replace(plan, lookahead=False), prompt)
    assert lookahead["tokens"] == serial["tokens"]
    assert lookahead["tokens"][0] == first_token
    assert len(lookahead["tokens"]) == 4
    assert lookahead["kv_sha256_by_decision"] == serial["kv_sha256_by_decision"]
    assert lookahead["kv_words"] == serial["kv_words"] == 32
    assert lookahead["dependent_duplex_rounds"] < serial["dependent_duplex_rounds"]
    assert [step["stop"] for step in lookahead["steps"]] == [2, 4]
    assert [step["stop"] for step in serial["steps"]] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_budgeted_feedback_preserves_every_committed_prefix_across_steps():
    report = await run_shared_sustained_probe(
        rtt_ms=1, decisions=4, score_method="zero_square", lookahead_only=True, compare_truncation=True,
    )
    tree, split, budgeted = report["arms"]
    assert tree["tokens"] == split["tokens"] == budgeted["tokens"] == [0, 1, 0, 1]
    assert tree["kv_sha256_by_decision"] == split["kv_sha256_by_decision"] == budgeted["kv_sha256_by_decision"]
    assert tree["floor_elements"] == split["floor_elements"] == budgeted["floor_elements"]
    assert tree["dependent_duplex_rounds"] > split["dependent_duplex_rounds"]
    assert split["dependent_duplex_rounds"] - budgeted["dependent_duplex_rounds"] == budgeted["direct_floors"] > 0
    assert 0 < budgeted["direct_table_bytes_per_party"] <= budgeted["key_bytes_per_party"] <= 2 << 20
    assert budgeted["material_body_bytes_per_party"] <= 8 << 20


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["commit", "cancel", "replace_input"])
async def test_later_failure_retires_committed_kv_and_future_inventory(monkeypatch, fault):
    plan, prompt = sustained_fixture(decisions=6)
    graph = json.dumps(asdict(plan), sort_keys=True, default=np.ndarray.tolist)
    runners = []
    initial = ()
    ready = [asyncio.Event(), asyncio.Event()]
    blocked = asyncio.Event()
    exchange = SharedPeerConnection.exchange

    async def interrupt(peer, kind, operation_id, payload):
        if operation_id == "commit.4" and fault == "commit":
            raise RuntimeError("injected second commit failure")
        if operation_id == "layer1.4.attention.qk.0" and fault == "cancel":
            ready[peer.state.party].set()
            await blocked.wait()
        return await exchange(peer, kind, operation_id, payload)

    async def execute(parties, index, inputs):
        nonlocal initial
        if not index:
            initial = inputs
            runners[:] = [NetworkSustainedFeedback(party, plan) for party in parties]
        if fault == "replace_input" and index == 1:
            inputs = initial
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(runner.run(value))
                    for runner, value in zip(runners, inputs, strict=True)
                ]
                if index == 1 and fault == "cancel":
                    async with asyncio.timeout(5):
                        await asyncio.gather(*(event.wait() for event in ready))
                    for task in tasks:
                        task.cancel()
            return tuple(task.result() for task in tasks)
        finally:
            if index == 1:
                for runner in runners:
                    assert runner.position == 2
                    assert runner.party.peer.state.status is SessionStatus.ABORTED
                    assert runner.party.preprocessing.remaining == 0
                    with pytest.raises(SharedMPCError, match="inactive"):
                        runner.cache_tensors()

    def prepare(dealer, index):
        return dealer.split(prompt, "prompt", scale=plan.feedback.layers[0].attention.scale) if not index else (
            None, None,
        )

    def verify(index, results):
        for runner in runners:
            assert runner.position == 2
            assert runner.projected_rows == (3, 3)
            assert all(tensor.shape[2] == 2 for tensor in runner.cache_tensors())
            with pytest.raises(SharedMPCError, match="consumed"):
                runner.party.preprocessing.take_multiplication(
                    runner.party.runtime.session_id, "commit.2", (1, 9), runner.party.runtime.party,
                )
        return {}

    monkeypatch.setattr(SharedPeerConnection, "exchange", interrupt)
    measurement = measure_shared_steps(
        LinkConditions(latency_ms=0.5), graph, plan.schedule(), "hybrid_tree", prepare, execute, verify,
    )
    if fault == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await measurement
    else:
        with pytest.raises(ExceptionGroup) as error:
            await measurement
        interpretation = "injected second commit failure" if fault == "commit" else "must use resident history"
        assert any(interpretation in str(exc) for exc in error.value.exceptions)
