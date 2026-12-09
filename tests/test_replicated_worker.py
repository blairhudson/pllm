"""Authenticated peer isolation and response-owned replicated admission."""

import asyncio
import json
import threading
import weakref
from types import SimpleNamespace

import httpx
import pytest

from pllm.deployment import resources
from pllm.runtime import replicated_worker as worker
from pllm.runtime.delegated_protocol import pack, unpack
from pllm.runtime.replicated_source import admit_source
from test_replicated_sdk import experiment_fixture


@pytest.mark.asyncio
@pytest.mark.parametrize("weights,range_policy,lookup,selection,transport,expected", [
    ("public", "checked", "per_token", "expanded", "http", "source"),
    ("private", "static", "per_token", "expanded", "http", "legacy"),
    ("public", "static", "per_token", "expanded", "http", "legacy"),
    ("public", "checked", "per_token", "expanded", "streams", "legacy"),
])
@pytest.mark.parametrize("failure", [None, "missing", "old_signature", "constructor", "source",
    "config", "binding", "runtime", "disk", "import", "client_policy"])
async def test_source_request_route_mock(tmp_path, monkeypatch, weights, range_policy,
                                         lookup, selection, transport, expected, failure):
    """Real canonical policy/admit envelope; no native call or filesystem source IO."""
    from pllm import Model, Deployment, ExecutionBudget
    from pllm.configuration import Experiment
    from pllm.profiles import PumaThreePartyCpu
    from pllm.protocols import PumaThreePartyDecoder
    from pllm.runtime.replicated_protocol import execution_binding

    experiment = Experiment("route-mock", PumaThreePartyCpu(Model.path(str(tmp_path)),
        linear=PumaThreePartyDecoder(weights=weights, range_policy=range_policy,
            lookup=lookup, selection=selection, peer_transport=transport)),
        Deployment.local(root=str(tmp_path / "roles")), ExecutionBudget(requests=8,
            max_input_tokens=8, max_new_tokens=2))
    events, held = [], []
    retained_experiment = bytes(bytearray(experiment.canonical_bytes()))
    retained_config = bytes(bytearray(b"server config"))

    class Reservation:
        def __enter__(self):
            held.append(self)
            events.append("reserved")
            return self

        def __exit__(self, *_):
            events.append("refund")

    class Native:
        def __init__(self, manifest, role):
            events.append("legacy")

        @staticmethod
        def _from_source_request(manifest, role, *, server_policy):
            events.append("source")
            assert type(manifest) is bytes and role == 1
            assert type(server_policy) is tuple and len(server_policy) == 2
            assert server_policy[0] is retained_experiment
            assert server_policy[1] is retained_config
            if failure == "client_policy":
                assert json.loads(manifest)["server_policy"] != [list(item) for item in server_policy]
            if failure == "constructor":
                raise ValueError("constructor refused")
            return SimpleNamespace(close=lambda: events.append("close"))

        def close(self):
            events.append("close")

    if failure == "missing":
        del Native._from_source_request
    if failure == "old_signature":
        def old_signature(manifest, role):
            raise AssertionError("old constructor body must not be entered")
        Native._from_source_request = staticmethod(old_signature)

    def runtime(*args):
        events.append("runtime")
        if failure == "runtime":
            raise ValueError("runtime refused")

    def populate(owner, cancelled):
        events.append("populate")
        assert not cancelled() and "refund" not in events
        if failure == "import":
            raise ValueError("source import refused")

    source = SimpleNamespace(source_lock_digest="a" * 64, config_bytes=retained_config,
        experiment_bytes=retained_experiment,
        contract={"weights": weights, "public_weight_snapshot_bytes_per_worker": 1},
        runtime_contract=runtime, populate_public_worker=populate,
        runtime_contract_digest="b" * 64, tokenizer_digest="d" * 64)
    monkeypatch.setattr(worker, "admit_source", lambda _: source)
    monkeypatch.setattr(worker._native, "ReplicatedWorker", Native)
    monkeypatch.setattr(worker, "reserve_incremental_memory", lambda _: Reservation())
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda _: SimpleNamespace(
        free=0 if failure == "disk" else 1 << 40))
    key = "client-secret-12345678"
    peers = {"worker_a": ("http://127.0.0.1:1", "outgoing-a-12345678", "incoming-a-12345678"),
             "worker_c": ("http://127.0.0.1:2", "outgoing-c-12345678", "incoming-c-12345678")}
    app = worker.create_replicated_worker_app(experiment, "worker_b", key, peers)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": f"Bearer {key}"}) as client:
        epoch = unpack((await client.get("/v1/replicated/manifest")).content)["epoch"]
        value = {"session": list(bytes.fromhex("c" * 64)),
                 "source": list(bytes.fromhex("a" * 64)),
                 "composition": list(bytes.fromhex(experiment.pipeline.digest())),
                 "config": list(source.config_bytes), "weights": weights, "rows": 2, "outputs": 2}
        if execution_binding(experiment) is not None:
            value["execution"] = execution_binding(experiment)
        if failure == "source":
            value["source"] = [0] * 32
        if failure == "config":
            value["config"] = list(b"other config")
        if failure == "binding":
            value["execution"] = {}
        if failure == "client_policy":
            # Untrusted manifest metadata cannot replace admitted server owners
            # or select the source route on a canonical legacy server policy.
            value["server_policy"] = [list(b"attacker enlarged policy"), list(b"other config")]
        response = await client.post("/v1/replicated/admit", content=pack({
            "request": "c" * 64, "epoch": epoch, "manifest": json.dumps(value).encode()}))
        rejected = (failure in {"source", "config", "binding", "runtime"}
                    or failure == "disk" and weights == "public"
                     or failure in {"missing", "old_signature", "constructor"} and expected == "source"
                    or failure == "import" and weights == "public")
        assert response.status_code == (400 if rejected else 200)
        if failure in {"source", "config", "binding", "runtime"} or failure == "disk" and weights == "public":
            assert "source" not in events and "legacy" not in events
        elif not (failure in {"missing", "old_signature"} and expected == "source"):
            assert expected in events
            assert ("legacy" if expected == "source" else "source") not in events
        else:
            assert "source" not in events and "legacy" not in events
        if not rejected:
            assert "refund" not in events
            assert events.index("runtime") < events.index(expected)
            assert ("populate" in events) == (weights == "public")
            assert (await client.post(f'/v1/replicated/{"c" * 64}/cancel')).status_code == 200
        assert events[-1] == "refund"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_constructor", [False, True])
async def test_asgi_manifest_retired_before_native_constructor(tmp_path, monkeypatch, cancel_constructor):
    experiment = experiment_fixture(tmp_path, weights="public").with_params(
        pipeline__components__linear__range_policy="checked")
    source = admit_source(experiment)
    publisher, manifest = source.publisher(experiment, (3, 4), 2, lambda: False)
    try:
        request_id = bytes(json.loads(manifest)["session"]).hex()
    finally:
        publisher.close()

    capacity = resources._ClientCapacity()
    monkeypatch.setattr(resources, "_capacity", capacity)
    monkeypatch.setattr(capacity, "observe", lambda: SimpleNamespace(headroom_bytes=1 << 40))

    def assert_one_charge():
        with capacity.lock:
            assert tuple(capacity._owners.values()) == (worker.REQUEST_MEMORY,)

    class TrackedManifest(dict):
        pass

    decoded = []

    def track_manifest(pairs):
        if any(key == "session" for key, _ in pairs):
            public = TrackedManifest(pairs)
            decoded.append(weakref.ref(public))
            return public
        return dict(pairs)

    monkeypatch.setattr(worker, "json", SimpleNamespace(
        loads=lambda raw: json.loads(raw, object_pairs_hook=track_manifest)))
    constructor = worker._native.ReplicatedWorker._from_source_request
    entered, release = threading.Event(), threading.Event()
    events = []

    class ObservedOwner:
        def __init__(self, owner):
            self.owner = owner

        def __getattr__(self, name):
            return getattr(self.owner, name)

        def close(self):
            assert_one_charge()
            self.owner.close()
            assert_one_charge()
            events.append("closed")

    class Native:
        @staticmethod
        def _from_source_request(raw, role, *, server_policy):
            mapping, = decoded
            assert mapping() is None
            assert type(raw) is bytes and raw == manifest and role == 1
            assert_one_charge()
            owner = constructor(raw, role, server_policy=server_policy)
            events.append("constructed")
            # Keep the real owner inside the constructor call until the ASGI
            # waiter has been cancelled. The join must still dispose of it.
            entered.set()
            assert release.wait(5)
            assert_one_charge()
            return ObservedOwner(owner)

    monkeypatch.setattr(worker._native, "ReplicatedWorker", Native)
    key = "client-secret-12345678"
    peers = {"worker_a": ("http://127.0.0.1:1", "outgoing-a-12345678", "incoming-a-12345678"),
             "worker_c": ("http://127.0.0.1:2", "outgoing-c-12345678", "incoming-c-12345678")}
    app = worker.create_replicated_worker_app(experiment, "worker_b", key, peers)
    async with asyncio.timeout(30), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": f"Bearer {key}"}) as client:
        epoch = unpack((await client.get("/v1/replicated/manifest")).content)["epoch"]
        task = asyncio.create_task(client.post("/v1/replicated/admit", content=pack({
            "request": request_id, "epoch": epoch, "manifest": manifest})))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if cancel_constructor:
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done() and events == ["constructed"]
                    assert_one_charge()
            release.set()
            done, _ = await asyncio.wait({task}, timeout=10)
            assert task in done, "admission did not finish after constructor release"
            if cancel_constructor:
                with pytest.raises(asyncio.CancelledError):
                    task.result()
            else:
                assert task.result().status_code == 200
                assert_one_charge()
                assert (await client.post(f"/v1/replicated/{request_id}/cancel")).status_code == 200
            assert events == ["constructed", "closed"]
            assert not capacity._owners
        finally:
            release.set()
            done, _ = await asyncio.wait({task}, timeout=10)
            assert task in done, "admission cleanup did not finish"
            if not task.cancelled():
                task.exception()


@pytest.mark.asyncio
@pytest.mark.parametrize("manifest,error_type,payload_attr", [
    (b'{"session":', json.JSONDecodeError, "doc"),
    (b"\xff", UnicodeDecodeError, "object"),
])
async def test_asgi_malformed_manifest_releases_parser_payload_before_refund(
        tmp_path, monkeypatch, manifest, error_type, payload_attr):
    experiment = experiment_fixture(tmp_path)
    observed = []
    refunded = []

    class Lifetime:
        pass

    class TrackedDoc(str):
        pass

    class TrackedBytes(bytes):
        pass

    def loads(raw):
        try:
            return json.loads(raw)
        except error_type as error:
            # Instrument the real exception and its payload independently.
            # bytes subclasses cannot be weak-referenced; track their marker.
            original = getattr(error, payload_attr)
            payload = (TrackedDoc if payload_attr == "doc" else TrackedBytes)(original)
            assert payload == (raw.decode() if payload_attr == "doc" else raw)
            payload.lifetime = Lifetime()
            error.lifetime = Lifetime()
            setattr(error, payload_attr, payload)
            observed.append((weakref.ref(error.lifetime), weakref.ref(payload.lifetime)))
            raise

    class Reservation:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            (error_ref, payload_ref), = observed
            assert error_ref() is None and payload_ref() is None
            refunded.append(True)

    monkeypatch.setattr(worker, "json", SimpleNamespace(loads=loads))
    monkeypatch.setattr(worker, "reserve_incremental_memory", lambda _: Reservation())
    key = "client-secret-12345678"
    peers = {"worker_a": ("http://127.0.0.1:1", "outgoing-a-12345678", "incoming-a-12345678"),
             "worker_c": ("http://127.0.0.1:2", "outgoing-c-12345678", "incoming-c-12345678")}
    app = worker.create_replicated_worker_app(experiment, "worker_b", key, peers)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": f"Bearer {key}"}) as client:
        epoch = unpack((await client.get("/v1/replicated/manifest")).content)["epoch"]
        response = await client.post("/v1/replicated/admit", content=pack({
            "request": "c" * 64, "epoch": epoch, "manifest": manifest}))
        assert response.status_code == 400
        assert refunded == [True]


@pytest.mark.parametrize("error_type", [ValueError, asyncio.CancelledError])
def test_public_import_preserves_original_error_when_cleanup_fails(monkeypatch, error_type):
    from pllm.runtime.replicated_source import ReplicatedSource
    original = error_type("import failed")

    def fail(*args):
        raise original

    monkeypatch.setattr(ReplicatedSource, "_append_source", fail)
    source = SimpleNamespace(contract={"weights": "public", "source_shapes": {}}, _append_source=fail)
    owner = SimpleNamespace(append_public_source=lambda *args: None,
        close=lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed")))
    with pytest.raises(error_type) as caught:
        ReplicatedSource.populate_public_worker(source, owner, lambda: False)
    assert caught.value is original
    assert "RuntimeError" in original.__notes__[0]


@pytest.mark.asyncio
async def test_cancelled_source_constructor_closes_before_reservation_refund():
    from functools import partial
    import threading
    entered, release = threading.Event(), threading.Event()
    events = []
    identities = []

    def constructor(manifest, role, *, server_policy):
        assert manifest == b"request" and role == 1
        assert tuple(map(id, server_policy)) == tuple(identities)
        entered.set()
        assert release.wait(5)
        assert tuple(map(id, server_policy)) == tuple(identities)
        assert server_policy == (b"retained server experiment", b"retained server config")
        events.append("returned")
        return SimpleNamespace(close=lambda: events.append("closed"))

    async def admission():
        source = SimpleNamespace(experiment_bytes=bytes(bytearray(b"retained server experiment")),
            config_bytes=bytes(bytearray(b"retained server config")))
        identities.extend((id(source.experiment_bytes), id(source.config_bytes)))
        bound = partial(constructor, server_policy=(source.experiment_bytes, source.config_bytes))
        source = None  # Only the bound call/native thread need retain these exact bytes.
        try:
            await worker.native_call(bound, b"request", 1, _discard=lambda owner: owner.close())
        finally:
            events.append("refund")

    task = asyncio.create_task(admission())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and events == []
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == ["returned", "closed", "refund"]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_error_type", [RuntimeError, asyncio.CancelledError])
async def test_cancel_hook_failure_still_drains_and_discards_before_refund(hook_error_type):
    import sys
    import threading

    entered, release = threading.Event(), threading.Event()
    events, cancellations = [], []

    def constructor():
        entered.set()
        assert release.wait(5)
        events.append("returned")
        return SimpleNamespace(close=lambda: events.append("closed"))

    def cancel():
        cancellations.append(sys.exception())
        events.append("cancel hook")
        raise hook_error_type("private hook payload")

    async def admission():
        try:
            await worker.native_call(constructor, _cancel=cancel,
                                     _discard=lambda owner: owner.close())
        finally:
            events.append("refund")

    task = asyncio.create_task(admission())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel("original cancellation")
        await asyncio.sleep(0)
        assert events == ["cancel hook"] and not task.done()
        for _ in range(3):
            task.cancel("later cancellation")
            await asyncio.sleep(0)
            assert events == ["cancel hook"] and not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert len(cancellations) == 1 and cancellations[0] is caught.value
        assert caught.value.args == ("original cancellation",)
        assert caught.value.__notes__ == [
            f"cancelled native cleanup: {hook_error_type.__name__}"]
        assert events == ["cancel hook", "returned", "closed", "refund"]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_hook_and_discard_failures_preserve_original_cancellation():
    """Diagnostics do not certify retirement or supply failed-owner custody."""
    import sys
    import threading

    entered, release = threading.Event(), threading.Event()
    events, cancellations = [], []

    def close():
        events.append("close attempted")
        raise ValueError("private close payload")

    # Test owns this reference; native_call itself has no failed-close registry.
    owner = SimpleNamespace(close=close)

    def constructor():
        entered.set()
        assert release.wait(5)
        events.append("returned")
        return owner

    def cancel():
        cancellations.append(sys.exception())
        events.append("cancel hook")
        raise RuntimeError("private hook payload")

    task = asyncio.create_task(worker.native_call(constructor, _cancel=cancel,
                                                 _discard=lambda result: result.close()))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel("original cancellation")
        await asyncio.sleep(0)
        task.cancel("later cancellation")
        await asyncio.sleep(0)
        assert not task.done() and events == ["cancel hook"]
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert len(cancellations) == 1 and cancellations[0] is caught.value
        assert caught.value.args == ("original cancellation",)
        assert caught.value.__notes__ == [
            "cancelled native cleanup: RuntimeError",
            "cancelled native cleanup: ValueError"]
        assert events == ["cancel hook", "returned", "close attempted"]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_peer_credentials_stale_sessions_and_burned_owner(tmp_path, monkeypatch):
    experiment = experiment_fixture(tmp_path)
    publisher, manifest = admit_source(experiment).publisher(experiment, (3, 4), 1, lambda: False)
    import json
    request_id = bytes(json.loads(manifest)["session"]).hex()
    client_key, incoming_a, incoming_c = "client-key-12345678", "a-to-b-key-12345678", "c-to-b-key-12345678"
    peers = {"worker_a": ("http://127.0.0.1:1", "b-to-a-key-12345678", incoming_a),
             "worker_c": ("http://127.0.0.1:2", "b-to-c-key-12345678", incoming_c)}
    reservations = []

    class Reservation:
        def __init__(self, size):
            self.size, self.closed = size, False
            reservations.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            assert not self.closed
            self.closed = True

    monkeypatch.setattr(worker, "reserve_incremental_memory", Reservation)
    app = worker.create_replicated_worker_app(experiment, "worker_b", client_key, peers)
    try:
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": f"Bearer {client_key}"},
        ) as client:
            public = unpack((await client.get("/v1/replicated/manifest")).content)
            body = pack({"request": request_id, "epoch": public["epoch"], "manifest": manifest})
            assert (await client.post("/v1/replicated/admit", content=body)).status_code == 200
            held, = reservations
            assert held.size == worker.REQUEST_MEMORY and not held.closed
            assert (await client.post("/v1/replicated/admit", content=body)).status_code == 400

            # Neither a client credential on the peer endpoint nor a correctly
            # authenticated stale peer can consume the active request.
            path = f"/v1/replicated/{request_id}/peer/public"
            frame = pack({"sender": "worker_a", "payload": b"bad"})
            assert (await client.post(path, content=frame)).status_code == 401
            assert (await client.post(path.replace(request_id, "f" * 64), content=frame,
                headers={"authorization": f"Bearer {incoming_a}"})).status_code == 409
            assert (await client.get("/v1/replicated/metrics")).json()["active_sessions"] == 1
            assert not held.closed

            # An authenticated role cannot substitute the other peer's sender.
            assert (await client.post(path, content=frame,
                headers={"authorization": f"Bearer {incoming_c}"})).status_code == 400
            assert (await client.post(f"/v1/replicated/{request_id}/setup_public")).status_code == 409
            # Malformed authenticated traffic retires the attempt without a
            # second client request. Refund happens before the shielded join
            # returns and retirement releases the active admission seat.
            async with asyncio.timeout(3):
                while (await client.get("/v1/replicated/metrics")).json()["active_sessions"]:
                    await asyncio.sleep(0)
            assert held.closed
            assert (await client.post(f"/v1/replicated/{request_id}/cancel")).status_code == 409
            assert (await client.post("/v1/replicated/admit", content=body)).status_code == 400
            assert all(item.closed for item in reservations)
    finally:
        publisher.close()


@pytest.mark.asyncio
async def test_native_base_exception_while_joining_preserves_original_cancellation(monkeypatch):
    import sys
    import threading

    class NativeUnwind(BaseException):
        pass

    entered, release = threading.Event(), threading.Event()
    draining = asyncio.Event()
    joined, cleared, discarded, cancellations = [], [], [], []
    primary = NativeUnwind("private native failure")
    payload = b"retained by native"
    clear = worker.clear_failure_frames

    def operation(frame):
        entered.set()
        assert release.wait(5)
        assert frame is payload
        raise primary

    def clear_frames(error):
        assert joined[0].done() and joined[0].exception() is primary
        cleared.append(error)
        clear(error)

    def cancel():
        cancellations.append(sys.exception())
        # The helper next enters its second shield with native still gated.
        draining.set()

    shield = asyncio.shield

    def capture_native(task):
        if asyncio.current_task() is caller and not joined:
            joined.append(task)
        return shield(task)

    monkeypatch.setattr(worker, "clear_failure_frames", clear_frames)
    monkeypatch.setattr(asyncio, "shield", capture_native)
    caller = asyncio.create_task(worker.native_call(operation, payload, _cancel=cancel, _discard=discarded.append))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        caller.cancel("original cancellation")
        await asyncio.wait_for(draining.wait(), 2)
        assert not caller.done() and not joined[0].done() and not cleared
        release.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await caller
        assert len(cancellations) == 1 and cancellations[0] is caught.value
        assert caught.value.args == ("original cancellation",)
        assert caught.value.__notes__ == ["cancelled native cleanup: NativeUnwind"]
        assert cleared == [primary] and not discarded
    finally:
        release.set()
        await asyncio.gather(caller, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_native_operation_drains_before_owner_refund():
    import threading

    entered, release = threading.Event(), threading.Event()
    finished = []

    def operation():
        entered.set()
        assert release.wait(5)
        finished.append(True)

    task = asyncio.create_task(worker.native_call(operation))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and not finished
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished == [True]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


class _PeerHTTP:
    """Drive the real ASGI route with independent body and ACK gates."""

    def __init__(self, request_id, sender, action="receive", *, payload=b"frame",
                 body_ready=True, ack_ready=True):
        self.path = f"/v1/replicated/{request_id}/peer/{action}"
        self.sender = sender
        self.raw = pack({"sender": sender, "payload": payload})
        self.reads = 0
        self.messages = []
        self.body_entered = asyncio.Event()
        self.body_gate = asyncio.Event()
        self.ack_entered = asyncio.Event()
        self.ack_gate = asyncio.Event()
        if body_ready:
            self.body_gate.set()
        if ack_ready:
            self.ack_gate.set()

    async def run(self, app):
        async def receive():
            self.reads += 1
            self.body_entered.set()
            await self.body_gate.wait()
            return {"type": "http.request", "body": self.raw, "more_body": False}

        async def send(message):
            self.messages.append(message)
            if message["type"] == "http.response.start":
                self.ack_entered.set()
                await self.ack_gate.wait()

        key = f"incoming-{self.sender[-1]}-12345678"
        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": self.path, "raw_path": self.path.encode(),
            "query_string": b"", "root_path": "", "server": ("test", 80),
            "client": ("test", 1), "headers": [
                (b"authorization", f"Bearer {key}".encode()),
                (b"content-length", str(len(self.raw)).encode())]}, receive, send)
        return self.messages[0]["status"]


def _http_lane_app(tmp_path, monkeypatch):
    """Pure policy fixture and mocked native/source work; real ASGI and leases."""
    from test_replicated_execution_policy import experiment_for

    attempts, refunds = [], []

    class Manager:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            refunds.append(True)

    class Native:
        def __init__(self, *_):
            pass

        def call(self, *_):
            return False, ()

        def close(self):
            pass

    original = worker._Attempt

    class Attempt(original):
        def __init__(self, *args):
            super().__init__(*args)
            self.phase = "run"
            attempts.append(self)

    monkeypatch.setattr(worker, "_Attempt", Attempt)
    monkeypatch.setattr(worker, "_native", SimpleNamespace(ReplicatedWorker=Native))
    monkeypatch.setattr(worker, "reserve_incremental_memory", lambda _: Manager())
    monkeypatch.setattr(worker, "_validate_admission_manifest", lambda *args: None)
    monkeypatch.setattr(worker, "admit_source", lambda _: SimpleNamespace(
        source_lock_digest="a" * 64, tokenizer_digest="b" * 64, contract={"weights": "private"}))
    peers = {f"worker_{name}": (f"http://127.0.0.1:{port}", f"outgoing-{name}-12345678",
        f"incoming-{name}-12345678") for name, port in (("a", 1), ("c", 2))}
    app = worker.create_replicated_worker_app(
        experiment_for(), "worker_b", "client-secret-12345678", peers)
    return app, attempts, refunds


async def _admit_http_lane(client, request_id):
    epoch = unpack((await client.get("/v1/replicated/manifest")).content)["epoch"]
    assert (await client.post("/v1/replicated/admit", content=pack({
        "request": request_id, "epoch": epoch, "manifest": b"mock manifest"}))).status_code == 200


@pytest.mark.asyncio
async def test_admit_owning_parser_error_dies_before_refund(tmp_path, monkeypatch):
    app, attempts, refunds = _http_lane_app(tmp_path, monkeypatch)
    observed, tracebacks = [], []

    class Decoded(dict):
        pass

    class Lifetime:
        pass

    def parse(_raw, **_kwargs):
        try:
            raise ValueError("synthetic parser failure")
        except ValueError as error:
            error.decoded = Decoded(payload=b"decoded parser-owned value")
            error.lifetime = Lifetime()
            observed.extend((weakref.ref(error.decoded), weakref.ref(error.lifetime)))
            tracebacks.append(error.__traceback__)
            raise

    class Manager:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            assert tracebacks and all(ref() is None for ref in observed)
            refunds.append(True)

    monkeypatch.setattr(worker, "reserve_incremental_memory", lambda _: Manager())
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        monkeypatch.setattr(worker, "unpack", parse)
        # Deliberately inject parser behavior, rather than rely on a particular
        # MessagePack implementation's exception attributes or malformed bytes.
        response = await client.post("/v1/replicated/admit", content=b"mock parser input")
        assert response.status_code == 400 and refunds == [True] and not attempts
        assert tracebacks and all(ref() is None for ref in observed)


@pytest.mark.asyncio
async def test_admit_cancelled_during_failed_admission_retirement(tmp_path, monkeypatch):
    app, attempts, refunds = _http_lane_app(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    close = worker._Attempt._close

    async def gated_close(attempt):
        entered.set()
        await release.wait()
        await close(attempt)

    def fail_response(*args, **kwargs):
        raise ValueError("synthetic admission response failure")

    monkeypatch.setattr(worker._Attempt, "_close", gated_close)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        with monkeypatch.context() as response_patch:
            response_patch.setattr(worker, "_PayloadResponse", fail_response)
            epoch = unpack((await client.get("/v1/replicated/manifest")).content)["epoch"]
            task = asyncio.create_task(client.post("/v1/replicated/admit", content=pack({
                "request": "c" * 64, "epoch": epoch, "manifest": b"mock manifest"})))
            try:
                await entered.wait()
                failed, = attempts
                assert task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not refunds and failed.reservation is not None
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert task.cancelled() and refunds == [True]
                assert failed.native is None and failed.reservation is None
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)

        await _admit_http_lane(client, "d" * 64)
        assert len(attempts) == 2 and refunds == [True]


@pytest.mark.asyncio
async def test_http_peer_same_sender_busy_before_body_or_lease(tmp_path, monkeypatch):
    app, attempts, refunds = _http_lane_app(tmp_path, monkeypatch)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts
        incumbent = _PeerHTTP(attempt.request_id, "worker_a", body_ready=False)
        task = asyncio.create_task(incumbent.run(app))
        try:
            await incumbent.body_entered.wait()
            assert attempt.http_peer_lanes == [True, False, False]
            references = attempt.reservation._references
            busy = _PeerHTTP(attempt.request_id, "worker_a", body_ready=False)
            assert await busy.run(app) == 409
            assert busy.reads == 0 and busy.messages[-1]["body"] == b""
            assert attempt.reservation._references == references
            assert not attempt.closed and attempt.close_task is None and not refunds
            incumbent.body_gate.set()
            assert await task == 200
            assert attempt.http_peer_lanes == [False, False, False]
        finally:
            incumbent.body_gate.set()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_http_peer_coordinator_and_two_data_lanes_overlap(tmp_path, monkeypatch):
    app, attempts, _ = _http_lane_app(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()
    original = worker.native_call

    async def native(function, *args, **kwargs):
        if args and args[0] == "advance":
            entered.set()
            await release.wait()
        return await original(function, *args, **kwargs)

    monkeypatch.setattr(worker, "native_call", native)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts
        requests = [_PeerHTTP(attempt.request_id, "worker_a", "advance", payload=b""),
                    _PeerHTTP(attempt.request_id, "worker_a"),
                    _PeerHTTP(attempt.request_id, "worker_c")]
        tasks = [asyncio.create_task(requests[0].run(app))]
        try:
            await entered.wait()
            tasks.extend(asyncio.create_task(request.run(app)) for request in requests[1:])
            for request in requests[1:]:
                await request.body_entered.wait()
            assert attempt.http_peer_lanes == [True, True, True]
            for request in requests:
                duplicate = _PeerHTTP(attempt.request_id, request.sender,
                    request.path.rsplit("/", 1)[-1], payload=b"", body_ready=False)
                assert await duplicate.run(app) == 409 and duplicate.reads == 0
            assert not attempt.closed and attempt.close_task is None
            release.set()
            assert await asyncio.gather(*tasks) == [200, 200, 200]
            assert attempt.http_peer_lanes == [False, False, False]
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_http_peer_delayed_ack_releases_lane_but_keeps_own_lease(tmp_path, monkeypatch):
    app, attempts, refunds = _http_lane_app(tmp_path, monkeypatch)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        old, = attempts
        root = old.reservation
        request = _PeerHTTP(old.request_id, "worker_a", ack_ready=False)
        task = asyncio.create_task(request.run(app))
        try:
            await request.ack_entered.wait()
            assert old.http_peer_lanes == [False, False, False]
            assert root._references == 2  # Native root plus independently owned ACK.
            assert await _PeerHTTP(old.request_id, "worker_a").run(app) == 200
            assert root._references == 2
            assert (await client.post(f"/v1/replicated/{old.request_id}/cancel")).status_code == 200
            assert old.reservation is None and root._references == 1 and not refunds
            await _admit_http_lane(client, "d" * 64)
            current = attempts[-1]
            incumbent = _PeerHTTP(current.request_id, "worker_a", body_ready=False)
            current_task = asyncio.create_task(incumbent.run(app))
            try:
                await incumbent.body_entered.wait()
                request.ack_gate.set()
                assert await task == 200
                assert refunds == [True]
                assert current.http_peer_lanes == [True, False, False]
                incumbent.body_gate.set()
                assert await current_task == 200
            finally:
                incumbent.body_gate.set()
                await asyncio.gather(current_task, return_exceptions=True)
        finally:
            request.ack_gate.set()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_http_peer_old_request_cleanup_cannot_release_new_attempt_lane(tmp_path, monkeypatch):
    app, attempts, refunds = _http_lane_app(tmp_path, monkeypatch)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        old, = attempts
        root = old.reservation
        old_request = _PeerHTTP(old.request_id, "worker_a", body_ready=False)
        old_task = asyncio.create_task(old_request.run(app))
        current_request = current_task = None
        try:
            await old_request.body_entered.wait()
            assert (await client.post(f"/v1/replicated/{old.request_id}/cancel")).status_code == 200
            assert old.reservation is None and root._references == 1 and not refunds
            await _admit_http_lane(client, "d" * 64)
            current = attempts[-1]
            current_request = _PeerHTTP(current.request_id, "worker_a", body_ready=False)
            current_task = asyncio.create_task(current_request.run(app))
            await current_request.body_entered.wait()
            old_request.body_gate.set()
            assert await old_task == 400
            assert old.http_peer_lanes == [False, False, False] and refunds == [True]
            assert current.http_peer_lanes == [True, False, False] and not current.closed
            current_request.body_gate.set()
            assert await current_task == 200
        finally:
            old_request.body_gate.set()
            if current_request is not None:
                current_request.body_gate.set()
            await asyncio.gather(*(task for task in (old_task, current_task) if task is not None),
                                 return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("sender,action,payload", [
    ("worker_c", "advance", b""),
    ("worker_a", "advance", b"not empty"),
    ("worker_a", "seal", b""),
    ("worker_a", "unknown", b""),
])
async def test_http_peer_lanes_do_not_expand_control_permissions(
        tmp_path, monkeypatch, sender, action, payload):
    app, attempts, _ = _http_lane_app(tmp_path, monkeypatch)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts
        assert await _PeerHTTP(attempt.request_id, sender, action, payload=payload).run(app) == 400
        assert attempt.closed and attempt.http_peer_lanes == [False, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_http_peer_failure_custody_cleared_before_lane_release(tmp_path, monkeypatch, cancelled):
    app, attempts, _ = _http_lane_app(tmp_path, monkeypatch)
    entered = asyncio.Event()
    observed = []
    tracebacks = []
    original = worker.native_call
    original_unpack = worker.unpack

    class Lifetime:
        pass

    class Decoded(dict):
        pass

    def unpack_tracked(raw, **kwargs):
        value = original_unpack(raw, **kwargs)
        if set(value) == {"sender", "payload"}:
            value = Decoded(value)
            observed.append(weakref.ref(value))
        return value

    async def native(function, *args, **kwargs):
        if args and args[0] == "peer":
            frame_owner = Lifetime()
            observed.append(weakref.ref(frame_owner))
            try:
                entered.set()
                if cancelled:
                    await asyncio.Event().wait()
                raise ValueError("native refused")
            except BaseException as error:
                # An ordinary failure may also own data outside its frames.
                # Do not attach application data to asyncio's cancellation.
                if not cancelled:
                    error.payload = Lifetime()
                    observed.append(weakref.ref(error.payload))
                # Keep frames alive independently, without retaining the error.
                tracebacks.append(error.__traceback__)
                raise
        return await original(function, *args, **kwargs)

    class Lanes(list):
        def __setitem__(self, index, value):
            if not value:
                assert observed and all(ref() is None for ref in observed)
            super().__setitem__(index, value)

    monkeypatch.setattr(worker, "native_call", native)
    monkeypatch.setattr(worker, "unpack", unpack_tracked)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts
        attempt.http_peer_lanes = Lanes(attempt.http_peer_lanes)
        task = asyncio.create_task(_PeerHTTP(attempt.request_id, "worker_a").run(app))
        await entered.wait()
        if cancelled:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == 400
        assert attempt.closed and attempt.http_peer_lanes == [False, False, False]
        assert tracebacks and all(ref() is None for ref in observed)


@pytest.mark.asyncio
async def test_http_peer_failed_lease_releases_claim(tmp_path, monkeypatch):
    app, attempts, _ = _http_lane_app(tmp_path, monkeypatch)
    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts

        def fail():
            raise ValueError("lease refused")

        monkeypatch.setattr(attempt.reservation, "lease", fail)
        request = _PeerHTTP(attempt.request_id, "worker_a", body_ready=False)
        assert await request.run(app) == 400
        assert request.reads == 0 and attempt.http_peer_lanes == [False, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["second_lease", "construction"])
async def test_http_peer_ack_failure_custody_cleared_before_lane_release(
        tmp_path, monkeypatch, failure):
    app, attempts, _ = _http_lane_app(tmp_path, monkeypatch)
    observed, tracebacks = [], []
    original_unpack = worker.unpack

    class Lifetime:
        pass

    class Decoded(dict):
        pass

    def unpack_tracked(raw, **kwargs):
        value = original_unpack(raw, **kwargs)
        if set(value) == {"sender", "payload"}:
            value = Decoded(value)
            observed.append(weakref.ref(value))
        return value

    def fail():
        try:
            raise ValueError("ACK owner refused")
        except ValueError as error:
            error.payload = Lifetime()
            observed.append(weakref.ref(error.payload))
            tracebacks.append(error.__traceback__)
            raise

    class PayloadResponse(worker._PayloadResponse):
        def __new__(cls, *args, **kwargs):
            response = super().__new__(cls)
            observed.append(weakref.ref(response))
            return response

        def init_headers(self, headers=None):
            if failure == "construction":
                fail()
            return super().init_headers(headers)

    async with asyncio.timeout(10), app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test",
            headers={"authorization": "Bearer client-secret-12345678"}) as client:
        await _admit_http_lane(client, "c" * 64)
        attempt, = attempts
        root = attempt.reservation
        original_lease = root.lease
        calls = 0

        def lease():
            nonlocal calls
            calls += 1
            if failure == "second_lease" and calls == 2:
                fail()
            return original_lease()

        class Lanes(list):
            def __setitem__(self, index, value):
                if not value:
                    assert tracebacks and all(ref() is None for ref in observed)
                    assert root._references == 1 and not root._closed
                super().__setitem__(index, value)

        attempt.http_peer_lanes = Lanes(attempt.http_peer_lanes)
        monkeypatch.setattr(root, "lease", lease)
        monkeypatch.setattr(worker, "_PayloadResponse", PayloadResponse)
        monkeypatch.setattr(worker, "unpack", unpack_tracked)
        assert await _PeerHTTP(attempt.request_id, "worker_a").run(app) == 400
        assert calls == 2 and attempt.closed
        assert attempt.http_peer_lanes == [False, False, False]
        assert tracebacks and all(ref() is None for ref in observed)
