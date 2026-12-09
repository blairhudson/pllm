"""Generated scalar/full SDK socket loopback for locally provisioned GKM approvals."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import socket
import threading
import time

import pytest
from starlette.testclient import TestClient
import uvicorn

from pllm import OpenAI, _native
from pllm.runtime import delegated_transport as transport
from pllm.runtime.client import ProtocolError
from pllm.runtime.delegated_protocol import ADMIT_APPROVED, ADMIT_LEGACY, BATCH_EXECUTION, ROLES, pack, unpack
from pllm.runtime.delegated_publication import _ApprovedPublication, _PublicationApproval
from pllm.runtime.delegated_source import AdmittedSource, admit_source
from pllm.runtime.delegated_worker import create_delegated_worker_app

from test_delegated_decoder import clear_oracle
from test_delegated_sdk import declared_single_user_prompt_ids, experiment_fixture


KEYS = dict(zip(ROLES, ("a" * 32, "b" * 32), strict=True))
PROMPT = "hello world"
IDS = (2, 2, 3, 4, 2, 2)
OUTPUTS = 3
requires_approved_native = pytest.mark.skipif(
    not all(hasattr(_native._GkmTransportImport, name)
            for name in ("export_publication", "approved_client", "approved_worker")),
    reason="requires native streamed approval bridge",
)


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("mode", ["missing", "unconfigured", "legacy-downgrade"])
def test_role_approval_gate_burns_id_before_source_import(tmp_path, monkeypatch, role, mode):
    experiment, _, _ = experiment_fixture(tmp_path)
    approval = _PublicationApproval(b"a" * 160) if mode == "legacy-downgrade" else None
    kwargs = {} if mode == "unconfigured" else {"approval": approval}
    app = create_delegated_worker_app(experiment, role, KEYS[role], **kwargs)
    owner = app.state.delegated_owner

    def forbidden(*args, **kwargs):
        pytest.fail("admission reached source import before its local approval gate")

    monkeypatch.setattr(AdmittedSource, "runtime_contract", forbidden)
    monkeypatch.setattr(AdmittedSource, "load_transport", forbidden)
    with TestClient(app, headers={"Authorization": f"Bearer {KEYS[role]}"}) as http:
        manifest = unpack(http.get("/v1/delegation/manifest").content)
        rid = "1" * 64
        value = {name: manifest[name] for name in ("configuration", "source_lock", "tokenizer", "epoch")}
        value.update(schema=ADMIT_APPROVED, request=rid, input_rows=1, output_tokens=1,
                     publication=b"candidate", start=b"not a start")
        if mode == "legacy-downgrade":
            value.update(schema=ADMIT_LEGACY, pin=b"p" * 32)
        body = pack(value)
        assert http.post("/v1/delegation/admit", content=body).status_code == 400
        assert owner.seen == {rid}
        assert http.post("/v1/delegation/admit", content=body).status_code == 400
        assert owner.active is owner.reservation is owner.retirement is None


def test_client_missing_approval_stops_before_native_import(tmp_path, monkeypatch):
    experiment, _, _ = experiment_fixture(tmp_path)
    connections = {role: (f"http://127.0.0.1:{32000 + i}", KEYS[role]) for i, role in enumerate(ROLES)}

    def forbidden(*args, **kwargs):
        pytest.fail("client reached native import without a local approval")

    monkeypatch.setattr(AdmittedSource, "load_transport", forbidden)
    with OpenAI(experiment=experiment, role_connections=connections, _automatic=False,
                _gkm_publication=_ApprovedPublication(b"candidate", None)) as client:
        accepted = []
        client._core._result_hook = accepted.append
        with pytest.raises((ValueError, ProtocolError), match="missing local publication approval"):
            client.responses.create(input=PROMPT, max_output_tokens=OUTPUTS)
        assert accepted == []


@pytest.mark.parametrize("params", [{"sharing": "seeded"}, {"execution": BATCH_EXECUTION}])
def test_approval_cannot_select_seeded_or_batch_runtime(tmp_path, params):
    experiment, _, _ = experiment_fixture(tmp_path, **params)
    approval = _PublicationApproval(bytes(160))
    with pytest.raises(ValueError, match="requires scalar full shares"):
        create_delegated_worker_app(experiment, "worker_a", KEYS["worker_a"], approval=approval)
    with pytest.raises(ValueError, match="requires scalar full shares"):
        OpenAI(experiment=experiment, role_connections={}, _automatic=False,
               _gkm_publication=_ApprovedPublication(b"candidate", approval))


@pytest.mark.parametrize("role", ["client", *ROLES])
def test_streamed_import_passes_local_identity_and_candidate_separately(tmp_path, monkeypatch, role):
    experiment, _, _ = experiment_fixture(tmp_path)
    source = admit_source(experiment)
    publication = _ApprovedPublication(b"candidate", _PublicationApproval(bytes(range(160))))
    forwarded = []
    native_import = _native._GkmTransportImport

    class BridgeSpy:
        def __init__(self, *args):
            self.inner = native_import(*args)
            self.pushed = 0

        def push(self, name, offset, data):
            self.inner.push(name, offset, data)
            self.pushed += len(data)

        def approved_client(self, candidate, identity):
            assert role == "client"
            assert self.pushed == source.source_float32_bytes
            forwarded.append((candidate, identity))

        def approved_worker(self, candidate, identity, index, start):
            assert role == ROLES[index]
            assert self.pushed == source.source_float32_bytes
            forwarded.append((candidate, identity, index, start))

        def abort(self):
            self.inner.abort()

    monkeypatch.setattr(_native, "_GkmTransportImport", BridgeSpy)
    role_start = None if role == "client" else (ROLES.index(role), b"start")
    source.load_transport(experiment, 1, 1, worker=role_start, approved=publication)
    assert forwarded == [(publication.candidate, publication.approval.identity, *(role_start or ()))]


@contextmanager
def loopback(apps):
    with ExitStack() as stack:
        connections, servers = {}, []
        for role, app in apps.items():
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, lifespan="on", log_level="error", access_log=False))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)

            def close(server=server, thread=thread):
                server.should_exit = True
                thread.join(10)
                assert not thread.is_alive()

            thread.start()
            stack.callback(close)
            servers.append((server, thread))
            connections[role] = (f"http://127.0.0.1:{port}", KEYS[role])
        deadline = time.monotonic() + 10
        for server, thread in servers:
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline
                time.sleep(0.01)
        yield connections


def role_apps(experiment, approval, *, rejected_role=None, rejected_approval=None):
    return {
        role: create_delegated_worker_app(
            experiment, role, KEYS[role],
            approval=rejected_approval if role == rejected_role else _PublicationApproval(approval.identity),
        )
        for role in ROLES
    }


@requires_approved_native
@pytest.mark.parametrize(("method", "arguments", "message"), [
    ("export_publication", (None,), "argument"),
    ("approved_client", (b"candidate", None), "approval must be bytes"),
    ("approved_worker", (b"candidate", bytes(160), True, b"start"), "role must be an integer"),
])
def test_native_approval_bridge_consumes_importer_on_argument_refusal(tmp_path, method, arguments, message):
    experiment, _, _ = experiment_fixture(tmp_path)
    source = admit_source(experiment)
    importer = _native._GkmTransportImport(
        experiment.canonical_bytes(), source.config_bytes, 1, 1,
        source.source_lock_digest, source.tokenizer_digest,
    )
    with pytest.raises((TypeError, ValueError), match=message):
        getattr(importer, method)(*arguments)
    with pytest.raises(ValueError, match="retired"):
        importer.client()


@requires_approved_native
def test_approved_publication_reused_in_two_fresh_sdk_windows(tmp_path, monkeypatch):
    experiment, config, arrays = experiment_fixture(tmp_path)
    source = admit_source(experiment)
    ids = declared_single_user_prompt_ids(tmp_path / "source", PROMPT)
    assert ids == IDS
    publication = source._export_publication(experiment, len(ids), OUTPUTS)
    expected = clear_oracle(config, arrays, ids, OUTPUTS - 1)
    apps = role_apps(experiment, publication.approval)
    assert all(app.state.delegated_owner.approval is not publication.approval for app in apps.values())

    admissions = {role: [] for role in ROLES}
    first_frames = {}
    post = transport._Peers.post
    post_async = transport._Peers._post

    def inspect_admit(self, index, action, payload=b"", **kwargs):
        if action == "admit":
            value = unpack(payload)
            assert set(value) == {"schema", "request", "epoch", "configuration", "source_lock",
                                  "tokenizer", "input_rows", "output_tokens", "publication", "start"}
            assert value["schema"] == ADMIT_APPROVED
            assert value["publication"] == publication.candidate
            admissions[ROLES[index]].append((value["request"], value["start"]))
        return post(self, index, action, payload, **kwargs)

    async def inspect_claim(self, index, action, payload, **kwargs):
        if kwargs["phase"] == "online":
            first_frames.setdefault((ROLES[index], self.request_id), payload)
        return await post_async(self, index, action, payload, **kwargs)

    monkeypatch.setattr(transport._Peers, "post", inspect_admit)
    monkeypatch.setattr(transport._Peers, "_post", inspect_claim)
    accepted = []
    with loopback(apps) as connections:
        for _ in range(2):
            client_publication = replace(publication, approval=_PublicationApproval(publication.approval.identity))
            with OpenAI(experiment=experiment, role_connections=connections, _automatic=False,
                        _gkm_publication=client_publication) as client:
                client._core._result_hook = accepted.append
                response = client.responses.create(input=PROMPT, max_output_tokens=OUTPUTS)
                assert response.usage.input_tokens == len(ids)
                assert response.usage.output_tokens == OUTPUTS
                result = accepted[-1]
                assert (result.logits, result.kv, result.selected, result.executed, result.position) == expected
                assert response.output_text == source.tokenizer().decode(list(result.selected))
    requests = [json.loads(result.acceptance)["request"] for result in accepted]
    assert len(set(requests)) == 2
    for result in accepted:
        receipt = json.loads(result.acceptance)
        assert receipt["publication"] == publication.approval.identity[-32:].hex()
        assert receipt["sharing"] == "full"
    for role, app in apps.items():
        owner = app.state.delegated_owner
        assert owner.active is None
        assert owner.seen == set(requests)
        assert [rid for rid, _ in admissions[role]] == requests
        assert admissions[role][0][1] != admissions[role][1][1]
        assert first_frames[role, requests[0]] != first_frames[role, requests[1]]


@requires_approved_native
@pytest.mark.parametrize("role", ["client", *ROLES])
@pytest.mark.parametrize("failure", ["missing", "wrong", "replacement"])
def test_approved_sdk_refuses_independent_role_failure_before_window(
        tmp_path, monkeypatch, role, failure):
    experiment, _, _ = experiment_fixture(tmp_path)
    source = admit_source(experiment)
    publication = source._export_publication(experiment, len(IDS), OUTPUTS)
    approval = publication.approval
    foreign = source._export_publication(experiment, len(IDS), OUTPUTS)
    assert foreign.approval.identity[:-32] == approval.identity[:-32]
    assert foreign.candidate != publication.candidate
    assert foreign.approval.identity[-32:] != approval.identity[-32:]
    if role == "client":
        if failure == "missing":
            publication = replace(publication, approval=None)
        elif failure == "wrong":
            publication = replace(publication, approval=foreign.approval)
        else:
            publication = replace(publication, candidate=foreign.candidate)
    rejected_role = role if role in ROLES and failure != "replacement" else None
    apps = role_apps(experiment, approval, rejected_role=rejected_role,
                     rejected_approval=foreign.approval if failure == "wrong" else None)

    if role in ROLES and failure != "missing":
        original_post = transport._Peers.post

        def change_candidate(self, index, action, payload=b"", **kwargs):
            if action == "admit" and ROLES[index] == role:
                value = unpack(payload)
                # A pin refusal must win over invalid start decoding.
                value["start"] = b"invalid-start"
                if failure == "replacement":
                    value["publication"] = foreign.candidate
                payload = pack(value)
            return original_post(self, index, action, payload, **kwargs)

        monkeypatch.setattr(transport._Peers, "post", change_candidate)
    refusals = []
    load_transport = AdmittedSource.load_transport

    def capture(self, *args, worker=None, **kwargs):
        label = "client" if worker is None else ROLES[worker[0]]
        if label == role and failure == "missing":
            pytest.fail("missing approval reached streamed native import")
        try:
            result = load_transport(self, *args, worker=worker, **kwargs)
        except ValueError as exc:
            refusals.append((label, str(exc)))
            raise
        assert label != role, "rejected role opened a native window"
        return result

    monkeypatch.setattr(AdmittedSource, "load_transport", capture)
    with loopback(apps) as connections:
        with OpenAI(experiment=experiment, role_connections=connections, _automatic=False,
                    _gkm_publication=publication) as client:
            accepted = []
            client._core._result_hook = accepted.append
            with pytest.raises((ProtocolError, ValueError)):
                client.responses.create(input=PROMPT, max_output_tokens=OUTPUTS)
            assert accepted == []
    if failure == "missing":
        assert refusals == []
    else:
        [(label, message)] = refusals
        assert label == role
        assert "binding" in message.lower()
    for worker_role, app in apps.items():
        owner = app.state.delegated_owner
        assert owner.active is None
        if role == "client":
            assert not owner.seen
        elif role == worker_role:
            assert len(owner.seen) == 1
