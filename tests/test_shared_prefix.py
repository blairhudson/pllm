import asyncio
import json
from dataclasses import asdict, replace
from math import prod

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_feedback_probe import _feedback_fixture, _feedback_oracle
from pllm.metrics.shared_layer_probe import _oracle, measure_shared_steps
from pllm.runtime.shared_feedback import run_binary_feedback
from pllm.runtime.shared_layer import NetworkSharedLayer
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_session import SharedPeerConnection, SessionStatus


async def _measure(plan, prompt, *, shared_prefix, truncation, execute=None):
    expected_tokens, expected_kv = _feedback_oracle(plan, prompt)
    graph = json.dumps([asdict(plan), True, shared_prefix, truncation], sort_keys=True, default=np.ndarray.tolist)
    schedule = plan.schedule(True, shared_prefix=shared_prefix)

    def prepare(dealer, index):
        return dealer.split(prompt, "prompt", scale=plan.layers[0].attention.scale)

    async def evaluate(parties, index, inputs):
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(run_binary_feedback(party, plan, hidden, parallel=True, shared_prefix=shared_prefix))
                for party, hidden in zip(parties, inputs, strict=True)
            ]
        for party in parties:
            with pytest.raises(SharedMPCError, match="consumed"):
                party.preprocessing.take_multiplication(
                    party.runtime.session_id, "commit", schedule[1]["commit"], party.runtime.party,
                )
        return [task.result() for task in tasks]

    def verify(index, results):
        a, b = results
        np.testing.assert_array_equal(reconstruct(a.tokens, b.tokens).view(np.int64), [expected_tokens])
        for left, right, expected in zip(a.kv, b.kv, expected_kv, strict=True):
            assert left.scale == right.scale == plan.layers[0].attention.scale
            np.testing.assert_array_equal(reconstruct(left, right).view(np.int64), expected)
        return {"tokens": expected_tokens}

    return await measure_shared_steps(
        LinkConditions(latency_ms=0.5), graph, [schedule], truncation, prepare, execute or evaluate, verify,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("row", "expected", "reduced", "truncation", "reciprocal"), [
    ([80, 24, 0, -23], [1, 0], False, "hybrid", "newton"),
    ([52, 37, 52, -45], [0, 1], True, "hybrid_tree", "newton"),
    ([80, 24, 0, -23], [1, 0], True, "hybrid_tree", "lookup"),
])
async def test_shared_prefix_matches_both_branches_and_tie_with_less_material_and_traffic(
    row, expected, reduced, truncation, reciprocal,
):
    plan, _ = _feedback_fixture(reduced_rounds=reduced)
    if reduced:
        plan = replace(plan, layers=tuple(
            replace(layer, attention=replace(layer.attention, key_tile_size=1, reciprocal_method=reciprocal))
            for layer in plan.layers
        ))
    prompt = np.array([[row]], dtype=np.int64)
    if expected[0] == 0:
        hidden = prompt
        for layer in plan.layers:
            hidden = _oracle(layer, hidden, check_decode=False)[0]
        assert hidden[0, 0, plan.logits[0]] == hidden[0, 0, plan.logits[1]]

    baseline, compact = [
        (await _measure(plan, prompt, shared_prefix=shared_prefix, truncation=truncation))["steps"][0]
        for shared_prefix in (False, True)
    ]
    assert baseline["tokens"] == compact["tokens"] == expected
    assert baseline["dependent_duplex_rounds"] == compact["dependent_duplex_rounds"]
    assert baseline["inventory_entries"] == compact["inventory_entries"]
    for field in ("masks", "core_triples", "carry_triples", "body_bytes"):
        assert compact["material_per_party"][field] < baseline["material_per_party"][field]
    for before, after in zip(baseline["directed_tcp_bytes"], compact["directed_tcp_bytes"], strict=True):
        assert after < before


def test_shared_prefix_schedule_compacts_only_row_local_work_and_commit():
    plan, _ = _feedback_fixture()
    dense_floors, dense_products = plan.schedule(True)
    compact_floors, compact_products = plan.schedule(True, shared_prefix=True)
    assert plan.schedule(True, shared_prefix=False) == (dense_floors, dense_products)
    assert len(dense_floors) == len(compact_floors)
    for (name, shape, bits), (compact_name, compact_shape, compact_bits) in zip(
        dense_floors, compact_floors, strict=True,
    ):
        assert (name, bits) == (compact_name, compact_bits)
        if ".attention." in name:
            assert compact_shape == shape
        else:
            assert compact_shape == (1, 3, *shape[2:])
    assert dense_products.keys() == compact_products.keys()
    for name, shape in dense_products.items():
        if ".attention." in name:
            assert compact_products[name] == shape
        elif name == "commit":
            assert prod(compact_products[name]) == 1 + (plan.selection_width - 1) // 2
        else:
            assert compact_products[name] == (1, 3, *shape[2:])
    with pytest.raises(SharedMPCError, match="requires parallel"):
        plan.schedule(False, shared_prefix=True)
    with pytest.raises(SharedMPCError, match="boolean"):
        plan.schedule(True, shared_prefix=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_shared_prefix_retires_caches_and_material_on_commit_failure_or_attention_cancellation(
    monkeypatch, cancel,
):
    plan, prompt = _feedback_fixture()
    layers = []
    ready = [asyncio.Event(), asyncio.Event()]
    hold = asyncio.Event()
    step = NetworkSharedLayer.run
    exchange = SharedPeerConnection.exchange

    async def track(layer, *args, **kwargs):
        layers.append(layer)
        return await step(layer, *args, **kwargs)

    async def interrupt(peer, kind, operation_id, payload):
        if cancel and operation_id == "layer1.2.attention.qk.0":
            ready[peer.state.party].set()
            await hold.wait()
        if not cancel and operation_id == "commit":
            raise RuntimeError("injected prefix commit failure")
        return await exchange(peer, kind, operation_id, payload)

    async def execute(parties, index, inputs):
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(run_binary_feedback(party, plan, hidden, parallel=True, shared_prefix=True))
                    for party, hidden in zip(parties, inputs, strict=True)
                ]
                if cancel:
                    async with asyncio.timeout(5):
                        await asyncio.gather(*(event.wait() for event in ready))
                    assert all(party.preprocessing.remaining > 0 for party in parties)
                    for task in tasks:
                        task.cancel()
            return [task.result() for task in tasks]
        finally:
            # Inspect retirement before the measurement helper tears down the peers.
            assert len(layers) == 4
            for layer in layers:
                assert layer.party.peer.state.status is SessionStatus.ABORTED
                assert layer.party.preprocessing.remaining == 0
                with pytest.raises(SharedMPCError, match="inactive"):
                    layer.attention.cache_tensors()

    monkeypatch.setattr(NetworkSharedLayer, "run", track)
    monkeypatch.setattr(SharedPeerConnection, "exchange", interrupt)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await _measure(plan, prompt, shared_prefix=True, truncation="hybrid", execute=execute)
    else:
        with pytest.raises(ExceptionGroup) as error:
            await _measure(plan, prompt, shared_prefix=True, truncation="hybrid", execute=execute)
        assert error.value.subgroup(RuntimeError) is not None
        assert any(str(exc) == "injected prefix commit failure" for exc in error.value.exceptions)
