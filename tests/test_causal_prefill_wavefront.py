import asyncio

import numpy as np
import pytest

from benchmarks.research.causal_prefill_wavefront import ARMS, Geometry, fixture, run_arm, serial_reference
from pllm.runtime.correction_rendezvous import CorrectionRendezvous, RendezvousError


GEOMETRY = Geometry(rows=13, width=12, chunk_rows=4, layers=3, depth=2)


@pytest.fixture
def generated():
    source, weights = fixture(GEOMETRY)
    return source, weights, serial_reference(source, weights)


def test_identical_work_full_kv_tail_and_dependencies(generated):
    async def run():
        baseline = None
        for arm in ARMS:
            events = []
            output, kv, sample = await run_arm(GEOMETRY, *generated, arm, events=events)
            current = (output.tobytes(), tuple((k.tobytes(), v.tobytes()) for k, v in kv), sample["wire"])
            if baseline is None:
                baseline = current
            assert current == baseline
            positions = {(event["event"], event["cell"]): index for index, event in enumerate(events)}
            for layer in range(GEOMETRY.layers):
                for chunk, span in enumerate(GEOMETRY.chunks):
                    cell = layer, chunk
                    start = positions["start", cell]
                    kv_ready = positions["kv", cell]
                    done = positions["done", cell]
                    assert start < kv_ready < done < positions["published", None]
                    assert events[kv_ready]["end"] == span.stop
                    if chunk:
                        assert positions["kv", (layer, chunk - 1)] < kv_ready
                    if layer:
                        assert positions["done", (layer - 1, chunk)] < start
                        if arm == "layer_major":
                            assert all(positions["done", (layer - 1, i)] < start
                                       for i in range(len(GEOMETRY.chunks)))
            count = GEOMETRY.rows * GEOMETRY.layers * 2
            assert sum(e["rows"] for e in events if e["event"] == "consumed") == count
            assert len({e["cell"] for e in events if e["event"] == "consumed"}) == GEOMETRY.layers * len(GEOMETRY.chunks) * 2
            assert sample["retirement"]["consumed_rows"] == count
            assert sample["retirement"]["remaining_provider_rows"] == 0
            assert events[-2]["event"] == "retired"
            assert events[-1]["event"] == "published"
            depth = 1 if arm == "serial_chunk" else GEOMETRY.depth
            assert sample["memory"]["peak_live_cells"] == depth
            assert sample["memory"]["peak_reserved_frame_bytes"] <= sample["memory"]["frame_budget_bytes"]
            if arm == "wavefront":
                assert sample["diagonal_overlapping_pairs"] > 0
            else:
                assert sample["diagonal_overlapping_pairs"] == 0
            if arm == "serial_chunk":
                assert [e["cell"] for e in events if e["event"] == "start"] == [
                    (layer, chunk) for chunk in range(len(GEOMETRY.chunks)) for layer in range(GEOMETRY.layers)
                ]

    asyncio.run(run())


def test_future_rows_cannot_change_output_or_kv_prefix(generated):
    async def run():
        source, weights, expected = generated
        cut = GEOMETRY.chunk_rows + 1  # Break inside a chunk as well as across chunks.
        changed = source.copy()
        changed[cut:] *= -3
        original, original_kv, _ = await run_arm(GEOMETRY, source, weights, expected, "wavefront")
        changed_output, changed_kv, _ = await run_arm(
            GEOMETRY, changed, weights, serial_reference(changed, weights), "wavefront",
        )
        np.testing.assert_array_equal(original[:cut], changed_output[:cut])
        assert not np.array_equal(original[cut:], changed_output[cut:])
        for (keys, values), (changed_keys, changed_values) in zip(original_kv, changed_kv, strict=True):
            np.testing.assert_array_equal(keys[:cut], changed_keys[:cut])
            np.testing.assert_array_equal(values[:cut], changed_values[:cut])

    asyncio.run(run())


@pytest.mark.parametrize(("fault", "error", "message"), [
    ("first_reply", ValueError, "mismatched prepared projection reply"),
    ("final_reply", ValueError, "mismatched prepared projection reply"),
    ("replay", RendezvousError, "attempt was already consumed or burned"),
    ("missing_inventory", RendezvousError, "attempt was already consumed or burned"),
])
def test_fault_burns_inventory_and_never_publishes(generated, fault, error, message):
    events = []
    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(run_arm(GEOMETRY, *generated, "wavefront", fault=fault, events=events))
    matching = raised.value.subgroup(error)
    assert matching is not None
    assert any(message in str(leaf) for leaf in matching.exceptions)
    assert "published" not in {e["event"] for e in events}
    retired = events[-1]
    assert retired["event"] == "retired"
    assert retired["in_flight"] == retired["remaining_provider_rows"] == retired["remaining_sessions"] == 0
    count = GEOMETRY.rows * GEOMETRY.layers * 2
    assert retired["consumed_rows"] + retired["already_burned_without_consumption"] + retired["unused_provider_rows_burned"] == count
    assert retired["client_claimed_rows"] + retired["unused_client_rows_burned"] == count
    if fault == "final_reply":
        assert retired["consumed_rows"] > GEOMETRY.chunk_rows
        assert any(e["event"] == "done" and e["cell"][0] == GEOMETRY.layers - 1 for e in events)
    else:
        assert retired["unused_client_rows_burned"] > 0
        assert retired["unused_provider_rows_burned"] > 0


def test_cancel_inflight_retires_before_return(generated):
    async def run():
        class CancelOnConsume(list):
            def append(self, event):
                super().append(event)
                if event["event"] == "consumed":
                    attempt.cancel()

        events = CancelOnConsume()
        attempt = asyncio.create_task(run_arm(GEOMETRY, *generated, "wavefront", events=events))
        with pytest.raises(asyncio.CancelledError):
            await attempt
        assert "published" not in {e["event"] for e in events}
        retired = events[-1]
        assert retired["event"] == "retired"
        assert retired["in_flight"] == retired["remaining_provider_rows"] == retired["remaining_sessions"] == 0
        assert retired["unused_provider_rows_burned"] > 0

    asyncio.run(run())


def test_preloads_only_offline_and_failed_final_acceptance_withholds_result(generated, monkeypatch):
    events = []
    calls = []
    preload = CorrectionRendezvous.preload_bulk

    def observe_preload(self, push, payload_bytes):
        assert not any(e["event"] == "online_start" for e in events)
        calls.append(push.rows)
        return preload(self, push, payload_bytes)

    monkeypatch.setattr(CorrectionRendezvous, "preload_bulk", observe_preload)
    source, weights, (expected_output, expected_kv) = generated
    wrong_output = expected_output.copy()
    wrong_output[-1, 0] += 1
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        asyncio.run(run_arm(
            GEOMETRY, source, weights, (wrong_output, expected_kv), "wavefront", events=events,
        ))
    assert calls == [GEOMETRY.rows] * (2 * GEOMETRY.layers)
    assert sum(e["event"] == "done" for e in events) == GEOMETRY.layers * len(GEOMETRY.chunks)
    assert "published" not in {e["event"] for e in events}
    assert events[-1]["event"] == "retired"
    assert events[-1]["consumed_rows"] == GEOMETRY.rows * GEOMETRY.layers * 2
    assert events[-1]["remaining_provider_rows"] == events[-1]["remaining_sessions"] == 0
