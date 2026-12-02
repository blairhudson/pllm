"""UNRUN installed-wheel generated public/checked/compact process SDK gate.

Run with the coordinated ordinary, noneditable wheel:
target/puma-sdk-integration-env-v1/bin/python -I -m pytest -o pythonpath=. tests/test_replicated_compact_process_sdk.py

This is a tiny generated V5 component/process gate, NOT trained Qwen, ChatML,
or four-token trained-source evidence. Its explicit synthetic source template
keeps the active fixture's two zero-embedding prefix IDs. Both final greedy
branches must survive ordinary SDK rendering, real subprocess workers, native
publisher acceptance and normal context shutdown. Missing ABI/admission/routing
fails this gate; no skip, fallback, injected worker or relaxed budget is allowed.

The standalone expanded control confirms the safe prefix selects the unsafe
feedback ID. The compact rejection gate checks that feedback causes final
refusal without partial output disclosure. Full-value and integer/stochastic
numeric oracle qualification, error margins and trained-source qualification
remain separate gates. The pre-seal cancellation gate below checks cleanup,
not numeric rejection.
"""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest

from pllm import OpenAI, _native
from pllm.runtime.replicated_protocol import ROLES, execution_policy
from pllm.runtime.replicated_source import ReplicatedSource, admit_source
from test_replicated_policy_sdk import (
    _assert_setup_byte_delta, assert_no_failed_output, assert_publishers_retired,
    combined_experiment, observe_publishers,
)
from test_replicated_sdk import (
    SYNTHETIC_BRANCHES, SYNTHETIC_TEMPLATE, active_sessions, experiment_fixture,
    rendered_synthetic_branch_ids,
)


WORKER_MODULE = "pllm.runtime.replicated_worker"


def _synthetic_compact_experiment(path):
    experiment = experiment_fixture(path, active=True, weights="public", chat_template=SYNTHETIC_TEMPLATE)
    root = Path(experiment.pipeline.model.source)
    options = json.loads((root / "tokenizer_config.json").read_text())
    # No special-token spelling/punctuation that Whitespace could split further.
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    assert tokenizer["model"]["type"] == "WordLevel"
    assert tokenizer["model"]["unk_token"] == "<unk>"
    assert tokenizer["model"]["vocab"] == {
        "<bos>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4,
    }
    assert tokenizer["pre_tokenizer"]["type"] == "Whitespace"
    assert options["add_bos_token"] is False
    experiment = experiment.with_params(
        pipeline__components__linear__range_policy="checked",
        pipeline__components__linear__max_abs_activation=256,
        pipeline__components__linear__storage="compact",
    )
    assert experiment.budget.max_input_tokens == 8
    assert experiment.budget.max_new_tokens == 2
    assert experiment.budget.requests == 8
    assert execution_policy(experiment)["peer_transport"] == "http"
    return experiment


def _child_identities():
    return {(process.pid, process.create_time())
            for process in psutil.Process().children(recursive=True)}


def _owned_sdk_workers(sdk, before):
    """Discover via real LocalServers owner; verify commands against SDK ports.

    No environment, credentials or process-table-wide scan. Child difference
    only detects an extra new replicated worker outside the owner's three roles.
    Retain Process/create_time identities so waits cannot target a reused PID.
    """
    topology = sdk._owned_topology
    assert topology is not None
    statuses = topology.statuses
    assert len(statuses) == 3
    assert {status.role for status in statuses} == set(ROLES)
    ports = {role: urlsplit(connection[0]).port
             for role, connection in sdk._core.role_connections.items()}
    assert set(ports) == set(ROLES)
    assert None not in ports.values() and len(set(ports.values())) == 3
    workers = {}
    for status in statuses:
        assert status.running and type(status.pid) is int and status.pid != os.getpid()
        process = psutil.Process(status.pid)
        created = process.create_time()
        assert (process.pid, created) not in before
        command = process.cmdline()
        assert command[1:] == [
            "-I", "-m", WORKER_MODULE, "--role", status.role,
            "--port", str(ports[status.role]),
        ]
        assert urlsplit(status.url).port == ports[status.role]
        workers[status.role] = (process, created)
    identities = {(process.pid, created) for process, created in workers.values()}
    assert len(identities) == len({pid for pid, _ in identities}) == 3
    new_workers = set()
    for child in psutil.Process().children(recursive=True):
        identity = (child.pid, child.create_time())
        if identity not in before:
            command = child.cmdline()
            if any(command[index:index + 2] == ["-m", WORKER_MODULE]
                   for index in range(len(command) - 1)):
                new_workers.add(identity)
    assert new_workers == identities, "unexpected SDK replicated worker ownership"
    _assert_workers_alive(workers)
    return topology, workers


def _assert_workers_alive(workers):
    for process, created in workers.values():
        # psutil.is_running checks cached PID/create-time identity, not PID alone.
        assert process.is_running() and process.create_time() == created
        assert process.status() != psutil.STATUS_ZOMBIE


def _observe_sealed_publishers(monkeypatch):
    # Read actual retained native Program discriminant, not Experiment/Manifest.
    # Missing readonly ABI is a gate failure, never a reason to skip observation.
    assert hasattr(_native.ReplicatedPublisher, "_storage_kind")
    owners = observe_publishers(monkeypatch)
    original = ReplicatedSource.publisher
    publications = []

    def publish(source, experiment, ids, outputs, cancelled, **kwargs):
        observed, manifest = original(source, experiment, ids, outputs, cancelled, **kwargs)
        try:
            publications.append((tuple(ids), outputs, observed.owner._storage_kind))
        except BaseException:
            observed.close()
            raise
        # Delegate unchanged: native factory, share publication, finish acceptance
        # and close remain ordinary implementations. No worker factory hooks.
        return observed, manifest

    monkeypatch.setattr(ReplicatedSource, "publisher", publish)
    return owners, publications


def test_generated_compact_checked_sdk_two_branches_use_owned_processes(tmp_path, monkeypatch):
    experiment = _synthetic_compact_experiment(tmp_path)
    rendered_ids = rendered_synthetic_branch_ids(admit_source(experiment))
    owners, publications = _observe_sealed_publishers(monkeypatch)
    captured = []
    before = _child_identities()
    with OpenAI(experiment=experiment, timeout=300) as sdk:
        topology, workers = _owned_sdk_workers(sdk, before)
        sdk._core._result_hook = captured.append
        for index, (prompt, _, expected) in enumerate(SYNTHETIC_BRANCHES, start=1):
            _assert_workers_alive(workers)
            before_request = sdk._core.audit.to_dict()
            response = sdk.responses.create(input=prompt, max_output_tokens=2)
            assert response.status == "incomplete"
            assert response.usage.input_tokens == len(rendered_ids[prompt])
            assert response.usage.output_tokens == 2
            assert len(captured) == index
            assert captured[-1].selected == expected
            assert len(publications) == len(owners) == index
            assert publications[-1] == (rendered_ids[prompt], 2, "compact")
            assert all(owner.finish_calls == 1 for owner in owners)
            assert_publishers_retired(owners)
            assert active_sessions(sdk._core) == [0, 0, 0]
            assert sdk._core._active is None
            _assert_workers_alive(workers)
            audit = sdk._core.audit.to_dict()
            _assert_setup_byte_delta(before_request, audit)
            assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0
    # Context owns normal shutdown. Bounded observation only: no kill/terminate,
    # broad process cleanup, retry loop or sleeps that could conceal a leak.
    _, alive = psutil.wait_procs([process for process, _ in workers.values()], timeout=10)
    assert not alive, "SDK-owned replicated workers survived normal context shutdown"
    assert all(not process.is_running() for process, _ in workers.values())
    assert all(not status.running for status in topology.statuses)
    assert_publishers_retired(owners)


def _checked_rejection_experiment(tmp_path, *, storage):
    # Reuse the checked-rejection source, not the active positive branch weights:
    # prompt IDs embed at ±0.25; the first selected ID 4 embeds at ±1.5, outside
    # the checked ±1 bound on the next full-prefix pass. Freeze before admission.
    experiment = combined_experiment(tmp_path, rejecting=True)
    root = Path(experiment.pipeline.model.source)
    options = json.loads((root / "tokenizer_config.json").read_text())
    options["chat_template"] = SYNTHETIC_TEMPLATE
    (root / "tokenizer_config.json").write_text(json.dumps(options))
    experiment = experiment.with_params(
        pipeline__components__linear__lookup="per_token",
        pipeline__components__linear__selection="expanded",
        pipeline__components__linear__peer_transport="http",
        pipeline__components__linear__storage=storage,
    )
    assert execution_policy(experiment) == {
        "range_policy": "checked", "max_abs_activation": 1,
        "lookup": "per_token", "selection": "expanded", "peer_transport": "http",
    }
    assert experiment.budget.max_input_tokens == 8
    assert experiment.budget.max_new_tokens == 2
    assert experiment.budget.requests == 8
    rendered_ids = rendered_synthetic_branch_ids(admit_source(experiment))["hello hello"]
    assert rendered_ids == (2, 2, 3, 3)
    return experiment, rendered_ids


@pytest.mark.parametrize("stream", [False, True])
def test_generated_compact_sdk_pre_seal_cancellation_releases_cleanup_slot(
        tmp_path, monkeypatch, stream):
    from pllm.runtime import replicated_source, replicated_transport as transport

    experiment = _synthetic_compact_experiment(tmp_path)
    owners, publications = _observe_sealed_publishers(monkeypatch)
    captured, collected, retired, requests = [], [], [], []
    original_append = ReplicatedSource._append_source
    original_retire = replicated_source._CompactPublisherOwner._retire
    original_post = transport._Peers.post

    def append_then_cancel(source, shapes, append, attempt):
        assert attempt is sdk._core._active and attempt.owner is sdk._core
        assert not attempt()
        # Complete ordinary source collection; cancel this same real request
        # before publisher() performs its post-append check and calls seal().
        result = original_append(source, shapes, append, attempt)
        assert not attempt() and not collected
        slot = sdk._core._compact_cleanup
        owner = slot._payload
        assert type(owner) is replicated_source._CompactPublisherOwner
        assert slot.owns(owner) and not slot.closed
        native = owner._owner
        # Collecting compact owner has no executable Program until seal().
        assert native is not None and native._storage_kind is None
        assert append.__self__ is native
        assert not owner._closed and owner._leases
        with slot._capacity.lock:
            assert slot._capacity._cleanup.get(slot._token) is slot
            assert slot._token in slot._capacity._owners
        collected.append((attempt, owner, native, slot))
        attempt.cancel()
        assert attempt()
        return result

    def retire(owner):
        assert len(collected) == 1 and not retired
        attempt, expected, native, slot = collected[0]
        assert owner is expected and owner._owner is native
        assert attempt() and slot.owns(owner)
        result = original_retire(owner)
        assert owner._closed and owner._owner is None and not owner._leases
        with pytest.raises(
                ValueError, match="^compact directory unavailable after failed operation$"):
            _ = native.collection_disk_directory
        retired.append(owner)
        return result

    def post(peers, index, action, payload=b"", **kwargs):
        # Record ENTRY, before cancellation could prevent HTTP delegation.
        requests.append((index, action))
        return original_post(peers, index, action, payload, **kwargs)

    monkeypatch.setattr(ReplicatedSource, "_append_source", append_then_cancel)
    monkeypatch.setattr(replicated_source._CompactPublisherOwner, "_retire", retire)
    before = _child_identities()
    with OpenAI(experiment=experiment, timeout=300) as sdk:
        topology, workers = _owned_sdk_workers(sdk, before)
        sdk._core._result_hook = captured.append
        # Startup and later status inspection are outside this traffic window.
        with monkeypatch.context() as request_patch:
            request_patch.setattr(transport._Peers, "post", post)
            if stream:
                with sdk.responses.create(
                        input="hello hello", max_output_tokens=2, stream=True) as events:
                    with pytest.raises(ValueError) as cancelled:
                        next(events)
                        pytest.fail("pre-seal cancellation exposed an event")
            else:
                with pytest.raises(ValueError) as cancelled:
                    sdk.responses.create(input="hello hello", max_output_tokens=2)
            assert type(cancelled.value) is ValueError  # Not NumericDomainRejected.
            assert str(cancelled.value) == "replicated source import cancelled"
            assert requests == []
        assert len(collected) == len(retired) == 1
        attempt, owner, native, slot = collected[0]
        assert retired[0] is owner and attempt.closed
        assert slot.closed and slot._payload is None and not slot.owns(owner)
        with slot._capacity.lock:
            assert slot._token not in slot._capacity._cleanup
            assert slot._token not in slot._capacity._owners
        assert not owners and not publications  # No sealed publisher returned.
        assert_no_failed_output(sdk, captured, 0, 0)
        _assert_workers_alive(workers)
    _, alive = psutil.wait_procs([process for process, _ in workers.values()], timeout=10)
    assert not alive, "cancelled request workers survived normal context shutdown"
    assert all(not process.is_running() for process, _ in workers.values())
    assert all(not status.running for status in topology.statuses)
    assert requests == [] and len(retired) == 1


def test_generated_expanded_checked_safe_prefix_selects_unsafe_feedback(tmp_path, monkeypatch):
    # Compact publication requires exactly two outputs. Prove the safe first
    # selection separately with expanded storage, keeping source/policy fixed.
    experiment, rendered_ids = _checked_rejection_experiment(tmp_path, storage="expanded")
    owners = observe_publishers(monkeypatch)
    captured = []
    before = _child_identities()
    with OpenAI(experiment=experiment, timeout=300) as sdk:
        topology, workers = _owned_sdk_workers(sdk, before)
        sdk._core._result_hook = captured.append
        response = sdk.responses.create(input="hello hello", max_output_tokens=1)
        assert response.output_text == "world"
        assert response.usage.input_tokens == len(rendered_ids)
        assert response.usage.output_tokens == 1
        assert len(captured) == 1 and captured[0].selected == (4,)
        assert len(owners) == 1 and owners[0].finish_calls == 1
        assert_publishers_retired(owners)
        assert active_sessions(sdk._core) == [0, 0, 0]
        assert sdk._core._active is None
        _assert_workers_alive(workers)
    _, alive = psutil.wait_procs([process for process, _ in workers.values()], timeout=10)
    assert not alive, "expanded control workers survived normal context shutdown"
    assert all(not process.is_running() for process, _ in workers.values())
    assert all(not status.running for status in topology.statuses)
    assert_publishers_retired(owners)


def test_generated_compact_checked_rejection_masks_feedback_and_retires_owned_processes(tmp_path, monkeypatch):
    experiment, rendered_ids = _checked_rejection_experiment(tmp_path, storage="compact")
    owners, publications = _observe_sealed_publishers(monkeypatch)
    captured = []
    before = _child_identities()
    with OpenAI(experiment=experiment, timeout=300) as sdk:
        topology, workers = _owned_sdk_workers(sdk, before)
        sdk._core._result_hook = captured.append
        assert not captured and not sdk._core.records
        assert not owners and not publications
        for index, stream in enumerate((False, True), start=1):
            if stream:
                with sdk.responses.create(input="hello hello", max_output_tokens=2, stream=True) as events:
                    with pytest.raises(_native.NumericDomainRejected) as refused:
                        next(events)
                    assert str(refused.value) == "replicated request failed protected range checks"
            else:
                with pytest.raises(_native.NumericDomainRejected) as refused:
                    sdk.responses.create(input="hello hello", max_output_tokens=2)
                assert str(refused.value) == "replicated request failed protected range checks"
            assert_no_failed_output(sdk, captured, 0, 0)
            assert len(owners) == len(publications) == index
            assert publications[-1] == (rendered_ids, 2, "compact")
            # Finish delegates to the actual sealed native owner. Early capacity,
            # binding, ABI, host or transport failures cannot satisfy this gate.
            assert all(owner.finish_calls == 1 for owner in owners)
            assert_publishers_retired(owners)
            _assert_workers_alive(workers)
        audit = sdk._core.audit.to_dict()
        assert audit["plaintext_prompt_bytes_sent"] == audit["plaintext_token_ids_sent"] == 0
    _, alive = psutil.wait_procs([process for process, _ in workers.values()], timeout=10)
    assert not alive, "SDK-owned replicated workers survived normal context shutdown"
    assert all(not process.is_running() for process, _ in workers.values())
    assert all(not status.running for status in topology.statuses)
    assert_publishers_retired(owners)
