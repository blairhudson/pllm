"""Generated Qwen-shaped serial material abort over real process/socket boundaries."""

import asyncio
from contextlib import ExitStack
import multiprocessing
import os
import secrets
import socket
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
    memory = None
    material_started = material_released = False
    tape_closed = source_closed = False

    def init(attempt, *args, **kwargs):
        nonlocal memory
        original_init(attempt, *args, **kwargs)
        memory = attempt.custody.manager

    def snapshot():
        with resources._capacity.lock, resources._disk_capacity.lock:
            return (resources._capacity._owners.get(memory._token, 0),
                    sum(lease._bound for lease in resources._disk_capacity._owners.values()),
                    tape_closed, source_closed, material_released)

    async def close(attempt):
        try:
            await original_close(attempt)
        finally:
            events.put((role, "closed", snapshot()))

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

    with (patch.object(worker._Attempt, "__init__", init),
          patch.object(worker._Attempt, "_close", close),
          patch.object(worker.MaterialTape, "close", close_tape),
          patch.object(fss_source.LoadedFssSource, "close", close_source)):
        asyncio.run(run())


@pytest.mark.integration
@pytest.mark.rust
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exact", "substitute", "drop"])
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
        cancel = asyncio.create_task(rpc("dealer", f"{request}/cancel"))
        # The real append reply is still borrowed even after holder close joined
        # tape, source and disk cleanup. Dealer cannot complete cancellation yet.
        assert await event(holder, "closed") == (original_charge, 0, True, True, False)
        assert not cancel.done()
        release.set()
        assert await event("worker_a", "proof") == (0, 0, True, True, True)
        assert await event("worker_b", "proof") == (0, 0, True, True, False)
        response = await cancel
        assert (await prepare).status_code != 200
        assert (await rpc(holder, retirement, identity, key=directed["dealer", holder])).status_code == 409
        if mode == "exact":
            assert p.unpack(response.raise_for_status().content) == {"retired": True}
            assert await event("dealer", "closed") == (original_charge, 0, False, True, False)
        else:
            assert response.status_code == 500
            memory, disk, tape, loaded, released = await event("dealer", "closed")
            assert memory == original_charge and disk > 0 and loaded
        # The dealer's own cancel reply uses the original root. Observe after
        # its send is fully retired, not just after the local close task exits.
        metrics = (await rpc("dealer", "metrics", method="GET")).raise_for_status().json()
        assert metrics["retired_sessions"] == (mode == "exact")
        dealer = await event("dealer", "metrics")
        assert dealer == ((0, 0, False, True, False) if mode == "exact"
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
