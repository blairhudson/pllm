"""Bounded native verification with fresh offline GKM admission."""

from contextlib import ExitStack
import json

import numpy as np
import pytest

from examples.benchmarks.gkm_offline_verification import (
    PreparedRequest, make_fixture, measure, output_state,
)
from test_delegated_decoder import clear_oracle


@pytest.fixture(scope="module")
def source():
    return make_fixture(width=8)


def expected(source, ids):
    contract = source.runtime["decoder"]
    arrays = {name: np.frombuffer(raw, dtype="<f4").reshape(contract["source_shapes"][name])
              for name, raw in source.tensors.items()}
    return clear_oracle(json.loads(source.args[1]), arrays, ids, source.args[3] - 1)


def assert_native_retired(request):
    for owner in (request.client, *request.peers.workers):
        with pytest.raises(ValueError, match="retired"):
            owner.request_id()
        with pytest.raises(ValueError, match="retired"):
            owner.finish()


def test_ready_windows_match_independent_full_state_and_are_single_use(source):
    with ExitStack() as stack:
        ready = []
        for _ in range(4):
            request = PreparedRequest(source)
            stack.callback(request.close)
            ready.append(request)
        assert len({request.request_id for request in ready}) == len(ready)
        for index, request in enumerate(reversed(ready)):
            ids = (index, 1, 8, 20)
            accepted = request.run(ids)
            assert output_state(accepted) == expected(source, ids)
            receipt = json.loads(accepted.acceptance)
            assert receipt["request"] == request.request_id.hex()
            assert receipt["steps"] == source.runtime["decoder"]["window_steps"]
            assert receipt["sharing"] == "seeded"
            assert request.bytes["seed_payload_subset"] == 32
            assert request.peers.completed_roles == 2
            assert_native_retired(request)
            with pytest.raises(ValueError, match="consumed or burned"):
                request.run(ids)


def test_post_fixation_native_verifier_rejects_late_fault_without_result(source):
    request = PreparedRequest(source)
    request.peers.late_fault = True
    published = []
    # A same-size last-linear arithmetic fault must pass row ingestion and both
    # worker completions, then fail in the genuine client terminal verifier.
    with pytest.raises(ValueError, match="(?i)verification"):
        published.append(request.run((0, 1, 8, 20)))
    assert not published
    assert request.peers.scalar_claims == source.runtime["decoder"]["window_steps"]
    assert request.peers.completed_roles == 2
    assert request.ns["client_terminal_verify"] > 0
    assert_native_retired(request)


@pytest.mark.parametrize("after_claim", [False, True])
def test_cancel_burns_issued_material_without_result(source, after_claim):
    request = None

    def cancelled():
        return request is not None and (not after_claim or request.peers.batch_exchanges >= 1)

    request = PreparedRequest(source, cancelled=cancelled)
    ids = (0, 1, 8, 20)
    published = []
    with pytest.raises(RuntimeError, match="cancelled"):
        published.append(request.run(ids))
    assert not published
    assert request.peers.batch_exchanges == int(after_claim)
    assert not request.peers.completed_roles
    assert not request.ns["client_terminal_verify"]
    assert_native_retired(request)
    with pytest.raises(ValueError, match="consumed or burned"):
        request.run(ids)


def test_early_terminal_verification_cannot_precede_claims(source):
    with ExitStack() as stack:
        request = PreparedRequest(source)
        stack.callback(request.close)
        with pytest.raises(ValueError, match="incomplete"):
            request.client.finish()
        with pytest.raises(ValueError, match="retired"):
            request.client.request_id()
        assert request.peers.batch_exchanges == 0


def test_foreign_claim_cannot_trigger_offline_seed_expansion(source):
    with ExitStack() as stack:
        first = PreparedRequest(source)
        stack.callback(first.close)
        second = PreparedRequest(source)
        stack.callback(second.close)
        request = first.client.lookup_batch((0, 1, 8, 20))[1]
        with pytest.raises(ValueError, match="(?i)binding"):
            second.peers.workers[1].execute(request)
        with pytest.raises(ValueError, match="retired"):
            second.peers.workers[1].request_id()


def test_bound_seeded_worker_cannot_execute_same_claim_twice(source):
    with ExitStack() as stack:
        request = PreparedRequest(source)
        stack.callback(request.close)
        seeded_worker = request.peers.workers[1]
        frame = request.client.lookup_batch((0, 1, 8, 20))[1]
        assert seeded_worker.execute(frame)
        with pytest.raises(ValueError, match="(?i)binding|schedule"):
            seeded_worker.execute(frame)
        with pytest.raises(ValueError, match="retired"):
            seeded_worker.request_id()


def test_seeded_packed_cannot_export_reusable_approved_publication(source):
    with ExitStack() as stack:
        importer = source.import_source(stack)
        with pytest.raises(ValueError, match="approval requires scalar full shares"):
            importer.export_publication()
        with pytest.raises(ValueError, match="retired"):
            importer.client()


def test_accounting_moves_admission_bytes_only(source):
    count = 4
    vocabulary = source.runtime["decoder"]["vocabulary"]
    outputs = [expected(source, tuple((index + row * 7) % vocabulary
                                      for row in range(source.args[2])))
               for index in range(count)]
    serial = measure(source, count, 0, outputs)
    prepared = measure(source, count, 4, outputs)
    assert serial["artifact_bytes_sum"] == prepared["artifact_bytes_sum"]
    assert serial["total_artifact_bytes"] == prepared["total_artifact_bytes"]
    assert serial["online_artifact_bytes"] - prepared["online_artifact_bytes"] == (
        prepared["artifact_bytes_sum"]["admission_artifact_upload"]
    )
    assert prepared["artifact_bytes_sum"]["seed_payload_subset"] == 32 * count
    assert serial["actual_network_bytes"] == prepared["actual_network_bytes"] == 0
