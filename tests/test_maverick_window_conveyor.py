"""Executed protocol controls; no model or native capsule."""

import asyncio
import threading

import numpy as np
import pytest

from scripts import probe_maverick_window_conveyor as probe


def test_exact_field_products_from_wire_at_maximum_inner_dimension():
    p = probe.FIELD
    left = np.array([[p - 1, p - 2, p // 2] * 128], dtype="<u4")
    right = np.array([[p - 3], [65537], [p - 5]] * 128, dtype="<u4")
    expected = sum(int(a) * int(b) for a, b in zip(left[0], right[:, 0])) % p
    assert probe.multiply(left, right).tolist() == [[expected]]


def test_serial_and_overlap_execute_same_schedule_output_and_wire():
    async def run():
        result = []
        for depth in (1, 4):
            trace = []
            row = await probe.run_case(width=8, windows=4, depth=depth, events=trace)
            result.append((row, trace))
        return result

    (serial, serial_trace), (parallel, trace) = asyncio.run(run())
    assert serial["output_sha256"] == parallel["output_sha256"]
    expected_leg = 8 * (probe.HEADER.size + 2 * 8 * 4) + 8 * (probe.HEADER.size + 2 * 16 * 4)
    assert serial["wire"] == parallel["wire"] == dict.fromkeys(serial["wire"], expected_leg)
    assert parallel["retained_transcript_frame_bytes"] == 2 * expected_leg
    assert serial["peak_chunks"] == 1
    assert 1 < parallel["peak_chunks"] <= 4
    assert parallel["peak_inflight_wire_bytes"] <= parallel["inflight_wire_budget_bytes"]
    assert parallel["issued"] == parallel["evaluated"] == 16
    assert serial["retirement"] == parallel["retirement"] == {
        "client_unused_burned": 0, "provider_unused_burned": 0, "outstanding_credits": 0,
    }
    assert serial["prepare_vs_other_request_delivery"]["seconds"] == 0
    assert serial["prepare_vs_other_reply_delivery"]["seconds"] == 0
    assert serial["evaluate_vs_other_request_socket_write"]["seconds"] == 0
    for events in (serial_trace, trace):
        position = {(entry["event"], entry["ordinal"]): i for i, entry in enumerate(events)}
        assert [entry["ordinal"] for entry in events if entry["event"] == "issued"] == list(range(16))
        for dependency, consumer in [(0, 2), (1, 4), (3, 6), (5, 7)]:
            assert position["original_fixed", dependency] < position["issued", consumer]
        assert position["original_fixed", 7] < position["primary_sample", 8]
        assert position["aux_fixed", 15] < position["secondary_sample", 0]
        assert position["secondary_sample", 7] < position["retired", None] < position["committed", None]


def test_byte_credits_backpressure_even_when_chunk_slots_remain():
    largest = 2 * (probe.HEADER.size + 16 * 2 * 4)
    result = asyncio.run(probe.run_case(width=8, windows=4, depth=4, max_bytes=largest))
    assert result["peak_chunks"] == 1
    assert result["peak_inflight_wire_bytes"] == largest
    with pytest.raises(ValueError, match="byte budget"):
        asyncio.run(probe.run_case(width=8, windows=4, depth=4, max_bytes=largest - 1))


@pytest.mark.parametrize(("fault", "message"), [
    ("original", "original window verification failed"),
    ("aux", "secondary window verification failed"),
    ("replay", "window frame binding/order/size mismatch"),
    ("trailing", "trailing window reply"),
    ("provider_terminal", "evaluator failed terminal transition"),
])
def test_late_failure_retires_attempt_without_commit(fault, message):
    events = []
    with pytest.raises(ValueError, match=message):
        asyncio.run(probe.run_case(width=8, windows=3, depth=4, fault=fault, events=events))
    assert events[-1]["event"] == "retired"
    assert len([entry for entry in events if entry["event"] == "original_fixed"]) == 6
    assert not any(entry["event"] == "committed" for entry in events)


@pytest.mark.parametrize("kernel", ["reply_values", "verify"])
def test_repeated_cancel_joins_active_kernel_and_burns_attempt(monkeypatch, kernel):
    evaluate = getattr(probe, kernel)

    async def run():
        started = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()
        loop = asyncio.get_running_loop()
        events = []

        def hold(*args):
            loop.call_soon_threadsafe(started.set)
            try:
                assert release.wait(3)
                return evaluate(*args)
            finally:
                finished.set()

        monkeypatch.setattr(probe, kernel, hold)
        existing = asyncio.all_tasks()
        case = asyncio.create_task(probe.run_case(width=8, windows=3, depth=4, events=events))
        try:
            await asyncio.wait_for(started.wait(), 3)
            case.cancel()
            await asyncio.sleep(0)
            case.cancel()
            await asyncio.sleep(0)
            assert not case.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await case
        assert finished.is_set()
        assert asyncio.all_tasks() == existing
        retired = events[-1]
        assert retired["event"] == "retired" and retired["outstanding_credits"] == 0
        assert retired["issued"] + retired["client_unused_burned"] == 12
        assert retired["evaluated"] + retired["provider_unused_burned"] == 12
        if kernel == "verify":
            assert retired["issued"] == retired["evaluated"] == 12
        else:
            # An already-sent second frame may reach the peer before close.
            assert 1 <= retired["evaluated"] <= retired["issued"] < 12
        assert not any(entry["event"] == "committed" for entry in events)

    asyncio.run(run())


def test_simulated_wan_applies_same_shared_profile_and_observes_compute_reply_overlap():
    report = asyncio.run(probe.compare(width=16, windows=4, depth=4, repeats=1, wan=True))
    serial, = report["arms"]["serial"]
    parallel, = report["arms"]["overlap"]
    for row in (serial, parallel):
        pacer = row["pacer"]
        assert pacer["enforced"]
        assert pacer["link_conditions"]["latency_ms"] == 15
        assert set(pacer["parties"]) == {"client", "provider"}
        for role in pacer["parties"].values():
            assert role["download"]["bytes_per_second"] == 12_500_000
            assert role["upload"]["bytes_per_second"] == 5_000_000
        assert pacer["total_stream_bytes"] == row["wire"]["client_tx"] + row["wire"]["provider_tx"]
    assert serial["prepare_vs_other_request_delivery"]["seconds"] == 0
    assert parallel["prepare_vs_other_request_delivery"]["seconds"] > 0
