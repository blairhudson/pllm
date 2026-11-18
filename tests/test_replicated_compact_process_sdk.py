"""UNRUN installed-wheel generated public/checked/compact process SDK gate.

Run with the coordinated ordinary, noneditable wheel:
target/puma-sdk-integration-env-v1/bin/python -I -m pytest -o pythonpath=. tests/test_replicated_compact_process_sdk.py

This is a tiny generated V5 component/process gate, NOT trained Qwen, ChatML,
or four-token trained-source evidence. Its explicit synthetic source template
keeps the active fixture's two zero-embedding prefix IDs. Both final greedy
branches must survive ordinary SDK rendering, real subprocess workers, native
publisher acceptance and normal context shutdown. Missing ABI/admission/routing
fails this gate; no skip, fallback, injected worker or relaxed budget is allowed.

Full-value and integer/stochastic numeric oracle qualification, error margins,
checked rejection, failure/cancellation cleanup and trained-source qualification
remain separate gates. Two accepted final-ID branches do not prove those claims.
"""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import psutil

from pllm import OpenAI, _native
from pllm.runtime.replicated_protocol import ROLES, execution_policy
from pllm.runtime.replicated_source import ReplicatedSource, admit_source
from test_replicated_policy_sdk import _assert_setup_byte_delta, observe_publishers, assert_publishers_retired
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
