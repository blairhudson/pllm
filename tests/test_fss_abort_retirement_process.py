"""Generated Qwen-shaped serial material abort over real process/socket boundaries."""

import asyncio
from contextlib import ExitStack, asynccontextmanager
import multiprocessing
import os
import secrets
import socket
import threading
import time
from unittest.mock import patch

import httpx
import pytest
import uvicorn

from examples.papers.fusefss_smoke import _experiment
from pllm import _native
from pllm.configuration import Experiment
from pllm.deployment import resources
from pllm.runtime import fss_protocol as p, fss_source, fss_worker as worker


def _serve(role, spec, pins, sock, api_key, outgoing, incoming, directory, mode, shared):
    events, release, stop, proof_a = shared
    original_init = worker._Attempt.__init__
    original_close = worker._Attempt._close
    original_tape_close = worker.MaterialTape.close
    original_source_close = fss_source.LoadedFssSource.close
    clear_frames = p.clear_failure_frames
    native_callback_errors = []
    translated = False
    loop_thread = threading.get_ident()
    late = False
    expires = request_id = None
    memory = None
    material_started = material_released = False
    tape_closed = source_closed = False

    def init(attempt, *args, **kwargs):
        nonlocal memory
        original_init(attempt, *args, **kwargs)
        memory = attempt.custody.manager

    class FailingExit:
        def __init__(self, backend):
            self.backend = backend

        def __exit__(self, *exc):
            events.put((role, "backend_exit", snapshot()))
            self.backend.__exit__(*exc)
            raise OSError("injected final memory reservation exit failure")

    class Clock:
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            now = time.monotonic()
            return max(now, expires + 0.001) if late else now

    class LateProofClient(httpx.AsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, **kwargs):
            nonlocal late
            async with super().stream(method, url, **kwargs) as response:
                yield response
            if url == f"{outgoing['worker_b'][0]}/v1/fss/{request_id}/retire-material":
                assert response.status_code == 200
                # Cross only the dealer's original deadline at the point where
                # the genuine response body finishes arriving.
                late = True
                events.put((role, "late_proof", snapshot()))

    def clear(error):
        nonlocal translated
        if threading.get_ident() != loop_thread and str(error) == "FuseFSS peer ACK differs":
            native_callback_errors.append(error)
            if mode == "callback_refuse":
                raise RuntimeError("injected dealer callback frame cleanup refusal")
        if str(error) == "FuseFSS role request rejected":
            assert all(error is not original for original in native_callback_errors)
            assert error.__cause__ is None and error.__context__ is None
            translated = True
        clear_frames(error)

    def snapshot():
        with resources._capacity.lock, resources._disk_capacity.lock:
            return (resources._capacity._owners.get(memory._token, 0),
                    sum(lease._bound for lease in resources._disk_capacity._owners.values()),
                    tape_closed, source_closed, material_released)

    async def close(attempt):
        nonlocal expires, request_id
        expires, request_id = attempt.expires, attempt.request_id
        if role == "dealer" and mode == "backend_exit":
            memory._manager = FailingExit(memory._manager)
        try:
            await original_close(attempt)
        finally:
            events.put((role, "closed", snapshot()))
            if role == "dealer" and mode.startswith("callback_"):
                error, = native_callback_errors
                trace = error.__traceback__
                while trace is not None and trace.tb_frame.f_code.co_name != "deliver_batch":
                    trace = trace.tb_next
                assert trace is not None
                events.put((role, "callback_frames",
                            (translated, bool(trace.tb_frame.f_locals.get("records")))))

    def close_tape(tape):
        nonlocal tape_closed
        file = tape._file
        original_tape_close(tape)
        if file is not None:
            tape_closed = file.closed and tape._file is None and tape._aead is None

    def close_source(source):
        nonlocal source_closed
        original_source_close(source)
        source_closed = source._closed

    app = worker.create_fss_worker_app(Experiment.from_spec(spec), role, api_key,
        peer_connections=outgoing, peer_credentials=incoming, source_pins=pins,
        tape_directory=directory, _confirm_abort_retirement=True)

    async def instrument(scope, receive, send):
        nonlocal material_started, material_released
        if scope["type"] != "http":
            return await app(scope, receive, send)
        action = scope["path"].rsplit("/", 1)[-1]
        status = None
        held = False

        async def observe(message):
            nonlocal material_started, held, status
            if message["type"] == "http.response.start":
                status = message["status"]
                if (role == "worker_a" and action == "material-batch" and status == 200
                        and mode.startswith("callback_")):
                    # Reject an actual native batch delivery after the holder append.
                    message = {**message, "status": 503}
                if role == "worker_b" and action == "retire-material" and mode == "drop" and status == 200:
                    message = {**message, "status": 503, "headers": [(b"content-length", b"0")]}
            elif message["type"] == "http.response.body" and status == 200:
                if role == "worker_a" and action == "material-batch" and not material_started:
                    held = material_started = True
                    events.put((role, "material_send", snapshot()))
                    assert await asyncio.to_thread(release.wait, 25)
                if action == "retire-material":
                    events.put((role, "proof", snapshot()))
                    if role == "worker_a":
                        proof_a[:] = message["body"]
                    elif mode == "substitute":
                        # Replace B's real proof with A's genuine, same-attempt
                        # proof at the wire boundary. Content length stays valid.
                        assert len(proof_a) == len(message["body"])
                        message = {**message, "body": bytes(proof_a)}
                    elif mode == "drop":
                        message = {**message, "body": b""}
                if role == "dealer" and action == "metrics":
                    events.put((role, "metrics", snapshot()))
                if role == "dealer" and action == "cancel":
                    events.put((role, "cancel_reply", snapshot()))
            await send(message)

        try:
            await app(scope, receive, observe)
        finally:
            if held:
                material_released = True

    async def run():
        server = uvicorn.Server(uvicorn.Config(instrument, lifespan="on", log_level="error",
            access_log=False, limit_concurrency=8, proxy_headers=False))

        async def stop_server():
            await asyncio.to_thread(stop.wait)
            server.should_exit = True

        signal = asyncio.create_task(stop_server())
        try:
            events.put((role, "pid", os.getpid()))
            await server.serve(sockets=[sock])
        finally:
            signal.cancel()

    with ExitStack() as stack:
        stack.enter_context(patch.object(worker._Attempt, "__init__", init))
        stack.enter_context(patch.object(worker._Attempt, "_close", close))
        stack.enter_context(patch.object(worker.MaterialTape, "close", close_tape))
        stack.enter_context(patch.object(fss_source.LoadedFssSource, "close", close_source))
        if role == "dealer" and mode.startswith("callback_"):
            stack.enter_context(patch.object(p, "clear_failure_frames", clear))
        if role == "dealer" and mode == "late":
            stack.enter_context(patch.object(worker, "time", Clock()))
            stack.enter_context(patch.object(worker.httpx, "AsyncClient", LateProofClient))
        asyncio.run(run())


@pytest.mark.integration
@pytest.mark.rust
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exact", "substitute", "drop", "late", "backend_exit",
                                  "callback_clear", "callback_refuse"])
async def test_dealer_requires_both_remote_holder_retirements(tmp_path, mode):
    experiment = _experiment(tmp_path, requests=1, dense=True, input_rows=4).with_params(
        pipeline__components__linear__capacity="decoder",
        pipeline__components__linear__numeric_profile="fusefss.dense-rope-checked-ranges-ring50-q12.v1",
        pipeline__components__linear__material_delivery="batch-v1",
        pipeline__components__linear__online_schedule="tensor-v1")
    source = fss_source.resolve_client_source(experiment)
    contract = source.runtime_contract(experiment, 4, 2)
    request = secrets.token_hex(32)
    memberships = {role: secrets.token_hex(32) for role in p.ROLES}
    directed = {(role, peer): secrets.token_hex(32) for role in p.ROLES
                for peer in p.HOLDERS if role != peer}
    ctx = multiprocessing.get_context("spawn")
    events, release, stop = ctx.Queue(), ctx.Event(), ctx.Event()
    proof_a = ctx.Array("B", len(p.pack({"proof": bytes(32)})))
    processes = []
    client = native = prepare = cancel = None
    observations = {}

    async def event(role, name):
        while (role, name) not in observations:
            item_role, item_name, value = await asyncio.to_thread(events.get, True, 20)
            observations[item_role, item_name] = value
        return observations[role, name]

    try:
        with ExitStack() as sockets:
            listeners = {role: sockets.enter_context(socket.socket()) for role in p.ROLES}
            for sock in listeners.values():
                sock.bind(("127.0.0.1", 0))
                sock.listen()
            origins = {role: f"http://127.0.0.1:{sock.getsockname()[1]}" for role, sock in listeners.items()}
            for role in p.ROLES:
                child = ctx.Process(target=_serve, args=(role, experiment.to_spec(), source.snapshot_pins,
                    listeners[role], memberships[role],
                    {peer: (origins[peer], key) for (sender, peer), key in directed.items() if sender == role},
                    {sender: key for (sender, peer), key in directed.items() if peer == role},
                    tmp_path, mode, (events, release, stop, proof_a)))
                child.start()
                processes.append(child)

        client = httpx.AsyncClient(trust_env=False, timeout=40)

        async def rpc(role, path, value=None, *, key=None, method="POST"):
            return await client.request(method, f"{origins[role]}/v1/fss/{path}",
                headers={"authorization": f"Bearer {key or memberships[role]}"},
                content=b"" if value is None else p.pack(value, limit=p.ADMISSION_LIMIT))

        async def checked(role, path, value=None, **options):
            response = await rpc(role, path, value, **options)
            return p.unpack(response.raise_for_status().content)

        pids = [await event(role, "pid") for role in p.ROLES]
        assert len(set([os.getpid(), *pids])) == 4
        epochs = {role: (await checked(role, "manifest", method="GET"))["epoch"] for role in p.ROLES}
        manifests = []
        for role in p.ROLES:
            admitted = await checked(role, "admit", {"request": request, "epoch": epochs[role],
                "epochs": epochs, "rows": 4, "outputs": 2, "contract": contract, "remaining_seconds": 60})
            manifests.append(admitted["manifest"])
        native = _native.FssClientRequest(contract, bytes.fromhex(request), tuple(manifests), [1, 2, 1, 2])
        for role in p.ROLES:
            assert await checked(role, f"{request}/bind", {"request_frame": native.request_bytes()}) == {
                "accepted": True}
        holder = "worker_a"
        retirement = f"{request}/retire-material"
        identity = worker._retirement_identity(request, holder, epochs, secrets.token_hex(32))
        assert (await rpc(holder, retirement, identity)).status_code == 401
        assert (await rpc(holder, retirement, {**identity, "holder_epoch": epochs["worker_b"]},
                          key=directed["dealer", holder])).status_code == 409

        prepare = asyncio.create_task(rpc("dealer", f"{request}/prepare"))
        original_charge = p.ROLE_MEMORY + p.MATERIAL_BATCH_PYTHON_BYTES
        memory, disk, tape, loaded, released = await event(holder, "material_send")
        assert memory == original_charge and disk > 0 and not any((tape, loaded, released))
        if not mode.startswith("callback_"):
            cancel = asyncio.create_task(rpc("dealer", f"{request}/cancel"))
            # Physical owners close before the append reply releases its body.
            # Both original charges must survive that gap.
            assert await event(holder, "closed") == (original_charge, disk, True, True, False)
            metrics = (await rpc(holder, "metrics", method="GET")).raise_for_status().json()
            assert (metrics["active_sessions"], metrics["retired_sessions"]) == (1, 0)
            assert not cancel.done()
        release.set()
        assert await event("worker_a", "proof") == (0, 0, True, True, True)
        assert await event("worker_b", "proof") == (0, 0, True, True, False)
        if mode == "late":
            memory, disk, *_ = await event("dealer", "late_proof")
            assert memory == original_charge and disk > 0
        if mode.startswith("callback_"):
            assert await event("dealer", "callback_frames") == (True, mode == "callback_refuse")
        assert (await prepare).status_code != 200
        response = await (cancel if cancel is not None else rpc("dealer", f"{request}/cancel"))
        assert (await rpc(holder, retirement, identity, key=directed["dealer", holder])).status_code == 409
        settled = mode in {"exact", "callback_clear"}
        if settled:
            assert p.unpack(response.raise_for_status().content) == {"retired": True}
            assert await event("dealer", "cancel_reply") == (0, 0, False, True, False)
        else:
            assert response.status_code == 500
            memory, disk, tape, loaded, released = await event("dealer", "closed")
            assert memory == original_charge and disk > 0 and loaded
            if mode == "backend_exit":
                assert await event("dealer", "backend_exit") == (original_charge, disk, False, True, False)
        duplicate = await rpc("dealer", f"{request}/cancel")
        assert (duplicate.status_code == 200) is settled
        if settled:
            assert p.unpack(duplicate.content) == {"retired": True}
        metrics = (await rpc("dealer", "metrics", method="GET")).raise_for_status().json()
        assert metrics["retired_sessions"] == settled
        assert metrics["active_sessions"] == (not settled)
        dealer = await event("dealer", "metrics")
        assert dealer == ((0, 0, False, True, False) if settled
                          else (original_charge, disk, False, True, False))
    finally:
        release.set()
        for task in (prepare, cancel):
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if native is not None:
            native.close()
        if client is not None:
            await client.aclose()
        stop.set()
        for child in processes:
            await asyncio.to_thread(child.join, 8)
            if child.is_alive():
                child.terminate()
                await asyncio.to_thread(child.join, 5)
        events.close()
        events.join_thread()
        assert all(child.exitcode == 0 for child in processes)
