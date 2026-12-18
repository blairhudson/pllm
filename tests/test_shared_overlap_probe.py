import asyncio
from threading import Event

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_layer_probe
from pllm.metrics.shared_layer_probe import execute_shared_steps, prepare_shared_steps
from pllm.metrics.shared_overlap_probe import _run_arm, run_shared_overlap_probe
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_session import SessionStatus


@pytest.mark.asyncio
async def test_overlap_matches_serial_on_fresh_shaped_feedback_pairs():
    report = await run_shared_overlap_probe(pairs=3, rtt_ms=1, native_threads=0)
    serial, overlap = report["arms"]
    pairs = serial["pairs"] + overlap["pairs"]
    assert report["independent_sessions"] == len({pair["session_id"] for pair in pairs}) == 6
    assert len({pair["steps"][0]["kv_sha256"] for pair in pairs}) == 1
    for pair in pairs:
        step, = pair["steps"]
        assert step["tokens"] == [0, 1]
        assert step["kv_words"] == 16
        assert step["dependent_duplex_rounds"] == 111
        assert step["material_per_party"]["body_bytes"] == 157_875
        assert step["directed_tcp_bytes"] == [39_813, 39_813]
        assert pair["wan"]["enforced"]
        assert pair["wan"]["total_stream_bytes"] == pair["handshake_bytes"] + sum(step["directed_tcp_bytes"])
        for party in pair["wan"]["parties"].values():
            assert party["upload"]["bytes_per_second"] == 5e6
            assert party["download"]["bytes_per_second"] == 12.5e6

    for arm in (serial, overlap):
        timings = [pair["timeline_seconds"] for pair in arm["pairs"]]
        for timing in timings:
            assert 0 <= timing["prepare_started"] <= timing["ready"] <= timing["execution_started"]
            assert timing["execution_started"] <= timing["online_started"] <= timing["online_finished"]
            assert timing["online_finished"] <= timing["completed"] <= arm["wall_seconds"]
        for current, following in zip(timings, timings[1:]):
            assert current["completed"] <= following["execution_started"]
        assert timings[0]["completed"] <= timings[2]["prepare_started"]
        assert arm["drain_seconds"] == arm["wall_seconds"] - timings[-2]["completed"]
    for current, following in zip(serial["pairs"], serial["pairs"][1:]):
        assert current["timeline_seconds"]["completed"] <= following["timeline_seconds"]["prepare_started"]
    assert serial["preparation_overlap_with_previous_online_seconds"] == 0


def _prepare_one_floor(prepare):
    return prepare_shared_steps("one exact signed floor", [([("floor", (1,), 1)], {})], "beaver", prepare)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["online-failure", "caller-cancelled"])
async def test_online_exit_retires_active_and_running_ahead_inventory(cancel):
    loop = asyncio.get_running_loop()
    ahead_started = asyncio.Event()
    online_waiting = asyncio.Event()
    release_ahead = Event()
    sessions = []
    active_parties = []

    def share(dealer, _):
        return dealer.split(np.array([4], dtype=np.int64), "input", scale=2)

    def prepare():
        if sessions:
            loop.call_soon_threadsafe(ahead_started.set)
            assert release_ahead.wait(timeout=5)
        prepared = _prepare_one_floor(share)
        inventories, _ = prepared._material
        sessions.append((prepared, inventories))
        return prepared

    async def execute(prepared, _):
        async def online(parties, index, shares):
            active_parties.extend(parties)
            try:
                await ahead_started.wait()
                assert len(sessions) == 1
                assert all(party.preprocessing.remaining == 1 for party in parties)
                if not cancel:
                    raise RuntimeError("injected online failure")
                online_waiting.set()
                await asyncio.Future()
            finally:
                release_ahead.set()

        await execute_shared_steps(LinkConditions(latency_ms=0.5), prepared, online, None)
        pytest.fail("failed execution returned an online result")

    async with asyncio.timeout(10):
        task = asyncio.create_task(_run_arm(3, prepare, execute, overlap=True))
        if cancel:
            await online_waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(RuntimeError, match="injected online failure"):
                await task

    assert len(sessions) == len({prepared.commitment.session_id for prepared, _ in sessions}) == 2
    assert len(active_parties) == 2
    for party in active_parties:
        assert party.peer.state.status is SessionStatus.ABORTED
        assert party.peer.socket.sock.fileno() == -1
    for prepared, inventories in sessions:
        assert all(inventory.remaining == 0 and inventory._cancelled for inventory in inventories)
        with pytest.raises(SharedMPCError, match="consumed or cancelled"):
            await execute_shared_steps(LinkConditions(latency_ms=0.5), prepared, None, None)


def test_partial_preparation_failure_retires_both_inventories(monkeypatch):
    inventories = []
    prepare_exact_probe = shared_layer_probe.prepare_exact_probe

    def track(dealer, holders, *args):
        inventories.extend(holders)
        return prepare_exact_probe(dealer, holders, *args)

    def fail_input(dealer, index):
        assert len(inventories) == 2 and all(inventory.remaining == 1 for inventory in inventories)
        raise RuntimeError("injected input preparation failure")

    monkeypatch.setattr(shared_layer_probe, "prepare_exact_probe", track)
    with pytest.raises(RuntimeError, match="injected input preparation failure"):
        _prepare_one_floor(fail_input)
    assert all(inventory.remaining == 0 and inventory._cancelled for inventory in inventories)
