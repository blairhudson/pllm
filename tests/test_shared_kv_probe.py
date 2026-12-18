import asyncio

import numpy as np
import pytest

from pllm.metrics.shared_kv_probe import (
    _INPUT_BOUND,
    _fixture,
    _prepare,
    _runners,
    _slice,
    run_shared_kv_probe,
)
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_session import SessionStatus


def test_network_shared_kv_matches_private_prefix_replay() -> None:
    report = asyncio.run(run_shared_kv_probe(prefill=4, decode=2))
    assert all(report["checks"].values())
    resident, replay = report["arms"]
    for arm, projected in ((resident, [4, 1, 1]), (replay, [4, 5, 6])):
        rows = arm["steps"]
        assert [step["context"] for step in rows] == [4, 5, 6]
        assert [step["projected_rows_per_party"] for step in rows] == projected
        assert [step["resident_array_bytes_per_party"] for step in rows] == [128, 160, 192]
    assert [step["position"] for step in resident["steps"]] == [0, 4, 5]
    assert [step["position"] for step in replay["steps"]] == [0, 0, 0]
    for kept, repeated in zip(resident["steps"][1:], replay["steps"][1:], strict=True):
        assert kept["output_digest"] == repeated["output_digest"]
        assert kept["dependent_duplex_rounds"] == repeated["dependent_duplex_rounds"]
        assert kept["encoded_peer_bytes_0_to_1"] < repeated["encoded_peer_bytes_0_to_1"]
        assert kept["encoded_peer_bytes_1_to_0"] < repeated["encoded_peer_bytes_1_to_0"]
        assert 0 < kept["fresh_material"]["projection_bytes"] < repeated["fresh_material"]["projection_bytes"]
        assert 0 < kept["fresh_material"]["attention_bytes"] < repeated["fresh_material"]["attention_bytes"]


@pytest.mark.asyncio
async def test_shared_kv_cancellation_retires_cache_and_future_material(monkeypatch) -> None:
    plan, hidden = _fixture(4)
    prepared = _prepare(plan, hidden, ((0, 2), (2, 3), (3, 4)))
    runners = _runners(prepared, plan, 4)

    async def step(party: int, start: int, stop: int):
        return await runners[party].run(
            _slice(prepared.inputs[party], start, stop), position=start, hidden_bound=_INPUT_BOUND,
        )

    try:
        await asyncio.gather(*(step(i, 0, 2) for i in (0, 1)))
        stale = _slice(prepared.inputs[0], 0, 1)
        wrong_session = ReferenceDealer("different").split(hidden[:, 2:3], "wrong", scale=plan.scale)[0]
        remaining = prepared.parties[0].preprocessing.remaining
        with pytest.raises(SharedMPCError, match="stale"):
            await runners[0].run(stale, position=0, hidden_bound=_INPUT_BOUND)
        with pytest.raises(SharedMPCError, match="out of order"):
            await runners[0].run(stale, position=3, hidden_bound=_INPUT_BOUND)
        with pytest.raises(SharedMPCError, match="another party or session"):
            await runners[0].run(wrong_session, position=2, hidden_bound=_INPUT_BOUND)
        with pytest.raises(SharedMPCError, match="another party or session"):
            await runners[0].run(_slice(prepared.inputs[1], 2, 3), position=2, hidden_bound=_INPUT_BOUND)
        assert prepared.parties[0].preprocessing.remaining == remaining
        assert runners[0].cache_tensors()[0].shape[2] == 2
        for i, party in enumerate(prepared.parties):
            with pytest.raises(SharedMPCError, match="consumed"):
                party.preprocessing.take_multiplication(
                    party.runtime.session_id, "layer.2.attention.qk.0", (1, 2, 2, 2, 2), i,
                )

        # Stop both parties after the real decode projection and cache append,
        # after taking the first attention triple but before completing its exchange.
        entered = [asyncio.Event(), asyncio.Event()]
        hold = asyncio.Event()

        def pause_at_attention(party, arrived):
            exchange = party.peer.exchange

            async def wrapped(kind, operation_id, payload):
                if operation_id == "layer.3.attention.qk.0":
                    arrived.set()
                    await hold.wait()
                return await exchange(kind, operation_id, payload)

            monkeypatch.setattr(party.peer, "exchange", wrapped)

        for party, arrived in zip(prepared.parties, entered, strict=True):
            pause_at_attention(party, arrived)
        tasks = [asyncio.create_task(step(i, 2, 3)) for i in (0, 1)]
        try:
            async with asyncio.timeout(5):
                await asyncio.gather(*(event.wait() for event in entered))
            for i, (party, runner) in enumerate(zip(prepared.parties, runners, strict=True)):
                assert runner.projected_rows == 3
                assert party.preprocessing.remaining == remaining - 3
                with pytest.raises(SharedMPCError, match="in flight"):
                    runner.cache_tensors()
                with pytest.raises(SharedMPCError, match="in flight"):
                    await step(i, 2, 3)
        finally:
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(isinstance(result, asyncio.CancelledError) for result in results)
        for i, (party, runner) in enumerate(zip(prepared.parties, runners, strict=True)):
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
            with pytest.raises(SharedMPCError, match="inactive"):
                runner.cache_tensors()
            with pytest.raises(SharedMPCError, match="inactive"):
                await step(i, 2, 3)
            with pytest.raises(SharedMPCError, match="cancelled"):
                party.preprocessing.preflight_exact_truncation(
                    party.runtime.session_id, "layer.4.qkv.truncate", (1, 1, 8), i, 2,
                )
    finally:
        for party in prepared.parties:
            party.preprocessing.cancel()
            await party.peer.close()


def test_local_probe_refuses_unbounded_fixture() -> None:
    with pytest.raises(ValueError, match="prefill"):
        asyncio.run(run_shared_kv_probe(prefill=25, decode=2))
