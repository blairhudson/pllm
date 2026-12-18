import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.runtime import native_wan
from scripts import probe_private_continuous_batching as probe


async def fixture(arm=probe.ARMS[2], wait_ms=0):
    weights = np.array([[1, -2, 7], [-8, -1, 0]], dtype=np.int8)
    matrix = probe.MaskedGEMM(threads=1).compile(weights)
    profile = probe.seeded_ring_profile(weights.shape[1] * 64)
    inference = probe.Inference(matrix, arm, 2, wait_ms, 2, profile)
    links = probe.Links(False)
    slots = asyncio.Semaphore(2)
    clients = await asyncio.gather(*(probe.prepare(item, matrix, inference, links, slots)
                                     for item in probe.workload(2, 1)))
    return weights, inference, clients


def test_foreign_payload_and_response_rejected_without_burning_healthy_peer():
    async def run():
        weights, inference, (first, second) = await fixture()
        try:
            x1, x2 = np.array([[3, -7, 0]], np.int8), np.array([[-8, 1, 7]], np.int8)
            row1, row2 = first.row(0, x1), second.row(0, x2)
            first_id, second_id = first.root.session_id, second.root.session_id
            assert first.secret != second.secret
            assert not np.array_equal(first.inputs, second.inputs[:len(first.inputs)])
            assert not np.array_equal(first.outputs, second.outputs[:len(first.outputs)])
            assert not inference.peers[first_id].reservation & inference.peers[second_id].reservation
            routed_to_first = bytearray(second.encode(row2))
            routed_to_first[32:48] = bytes.fromhex(first_id)
            variants = [bytes(routed_to_first), first.encode(row2),
                        first.encode(replace(row2, session_id=first_id))]
            baseline = inference.inventory.stats()
            for wire in variants:
                reply = await inference.receive(wire)
                assert probe.authenticate(reply, first_id, first.secret) == (probe.REJECT, b"")
                assert inference.inventory.stats() == baseline
            assert not inference.batch_sizes

            result1, result2 = await asyncio.gather(inference.receive(first.encode(row1)),
                                                    inference.receive(second.encode(row2)))
            with pytest.raises(probe.Rejected, match="authentication"):
                first.decode(0, result2)
            for client, row, result in [(first, x1, result1), (second, x2, result2)]:
                expected = [sum(int(a) * int(b) for a, b in zip(row[0], weight, strict=True))
                            % client.root.modulus for weight in weights]
                np.testing.assert_array_equal(client.decode(0, result), [expected])
            replay = await inference.receive(first.encode(row1))
            assert probe.authenticate(replay, first_id, first.secret) == (probe.REJECT, b"")
            assert inference.inventory.stats()["consumed"] == 2
        finally:
            await inference.close()

    asyncio.run(run())


def test_cancel_in_flight_burns_suffix_suppresses_reply_and_keeps_batched_peer(monkeypatch):
    async def run():
        weights, inference, (first, second) = await fixture(wait_ms=20)
        release = threading.Event()
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        project = probe.project

        def blocked(matrix, rows, profile):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise RuntimeError("test did not release native work")
            return project(matrix, rows, profile)

        monkeypatch.setattr(probe, "project", blocked)
        value = np.array([[2, 6, -7]], np.int8)
        left = asyncio.create_task(inference.receive(first.encode(first.row(0, value))))
        right = asyncio.create_task(inference.receive(second.encode(second.row(0, value))))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert inference.batch_sizes == [2] and inference.inventory.stats()["consumed"] == 2
            sid = first.root.session_id
            ack = await inference.receive(probe.frame(sid, first.secret, probe.CANCEL))
            assert probe.authenticate(ack, sid, first.secret) == (probe.ACK, b"")
            assert inference.burned_unused == len(first.attempts) - 1
            assert inference.inventory.stats()["entries"] == len(second.attempts) - 1
            assert await inference.receive(first.encode(first.row(1, value))) is None
        finally:
            release.set()
            replies = await asyncio.gather(left, right)
            await inference.close()
        assert replies[0] is None
        np.testing.assert_array_equal(second.decode(0, replies[1]),
                                      value.astype(np.int64) @ weights.T % second.root.modulus)

    asyncio.run(run())


def test_pacer_shares_party_directions_across_routes(monkeypatch):
    tick = SimpleNamespace(value=1.0)
    monkeypatch.setattr(native_wan, "time", SimpleNamespace(monotonic=lambda: tick.value))
    pacer = probe.Links(True).pacer
    assert pacer.buckets["client", "upload"]["rate"] == 5_000_000
    assert pacer.buckets["inference", "download"]["rate"] == 12_500_000
    size = 7500
    tick.value += 0.00152  # 7600 available on each upload.
    assert not pacer.try_reserve("client", "preparation", size)
    assert pacer.try_reserve("client", "inference", size) > 0  # Same source cap.
    assert not pacer.try_reserve("preparation", "inference", size)
    assert not pacer.try_reserve("inference", "preparation", size)  # Full duplex.

    # Prefill the two source buckets, then leave a partial receiver bucket;
    # a concurrent sender must wait on the same receiver's download budget.
    tick.value += 0.01
    assert not pacer.try_reserve("preparation", "inference", 16000)
    assert pacer.try_reserve("client", "inference", size) > 0


def test_all_arms_use_same_workload_and_charge_setup_and_retirement():
    async def run():
        seed = 17
        weights = np.random.default_rng(seed).integers(-8, 8, (19, 17), dtype=np.int8)
        arrivals = probe.workload(4, 0)
        expected = probe.oracle(weights, arrivals, seed, probe.seeded_ring_profile(17 * 64).modulus)
        runs = []
        for arm in probe.ARMS:
            runs.append(await probe.cohort(arm, False, weights, arrivals, expected, seed, 4, 20))
        for item in runs:
            assert (item["completed"], item["cancelled"], item["exact_parity_requests"]) == (3, 1, 4)
            rows = item["rows"]
            assert rows["reserved"] == rows["consumed"] + rows["burned_unused"]
            assert item["live_state"]["peak_pending_inference_rows"] <= 4
            assert item["setup_plus_online_seconds"] > item["online_seconds"] > 0
            assert item["traffic"] == runs[0]["traffic"]
            assert item["traffic"]["total"]["all_link_bytes"] > item["traffic"]["total"]["client_bytes"]
        assert runs[0]["online_peak_launches_in_flight"] == 1
        assert runs[1]["online_peak_launches_in_flight"] > 1
        assert runs[0]["kernel_launches"]["online"] == runs[1]["kernel_launches"]["online"]
        assert runs[2]["kernel_launches"]["online"] < runs[1]["kernel_launches"]["online"]
        assert runs[2]["inference_queue_wait"]["p95_ms"] >= 10
        assert max(runs[2]["online_batch_histogram"]) <= 4

    asyncio.run(run())
