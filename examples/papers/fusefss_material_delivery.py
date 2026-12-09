"""Compare holder tape writes with real batch-v1 material delivery on local ASGI.

    PYTHONPATH=python .venv/bin/python -m examples.papers.fusefss_material_delivery

Generated one-layer Qwen2-shaped source, 4 input rows and 2 selections, tensor-v1.
Real native dealer, two authenticated holder apps, and real encrypted tapes.
Measures only offline prepare, including serialization, delivery, ACKs and seal.
In-process and unshaped; no trained Qwen, online generation or RSS claims.
"""

import asyncio
from contextlib import AsyncExitStack, ExitStack
import json
import os
from pathlib import Path
import secrets
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

import httpx

from pllm import _native
from pllm.runtime import fss_protocol as p, fss_worker as worker
from pllm.runtime.fss_source import resolve_client_source
from pllm.runtime.fss_tape import MaterialTape, MaterialTapeError
from pllm.runtime.fss_transport import TRANSPORT_RESERVATION_LIMIT

from .fusefss_smoke import _experiment


def serial_append_batch(tape, records, cancelled):
    """Previous holder append loop; the authenticated HTTP batch stays intact."""
    for metadata, packet in records:
        if cancelled():
            raise MaterialTapeError("material tape batch retired")
        tape.append(metadata, packet)


async def measure(experiment, directory, *, grouped):
    source = resolve_client_source(experiment)
    contract = source.runtime_contract(experiment, 4, 2)
    request_id = secrets.token_hex(32)
    app, client_keys, peer_keys, origins = {}, {}, {}, {}
    for index, role in enumerate(p.ROLES):
        origins[role] = f"http://127.0.0.1:{7300 + index}"
        client_keys[role] = secrets.token_hex(32)
        peer_keys[role] = {peer: secrets.token_hex(32) for peer in p.HOLDERS if peer != role}

    ack_counts = {role: 0 for role in p.HOLDERS}
    setup_body_bytes = 0
    writev_calls = 0
    prices, tapes = [], []

    class Routing(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            nonlocal setup_body_bytes
            role = p.ROLES[request.url.port - 7300]
            response = await httpx.ASGITransport(app=app[role]).handle_async_request(request)
            action = request.url.path.rsplit("/", 1)[-1]
            if action in ("material-batch", "material", "seal"):
                assert response.status_code == 200, (role, action, response.status_code)
                setup_body_bytes += len(request.content) + int(response.headers["content-length"])
                if action != "seal":
                    ack_counts[role] += 1
            return response

    client_type = httpx.AsyncClient
    writev, price_transport, seal = os.writev, worker.price_transport, MaterialTape.seal

    def count_write(fd, parts):
        nonlocal writev_calls
        writev_calls += 1
        return writev(fd, parts)

    def price(admission, runtime_contract):
        resources = price_transport(admission, runtime_contract)
        prices.append(resources)
        return resources

    def seal_tape(tape):
        seal(tape)
        tapes.append(tape.receipt())

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(worker.httpx, "AsyncClient",
            lambda **options: client_type(transport=Routing(), **options)))
        hooks.enter_context(patch.object(os, "writev", count_write))
        hooks.enter_context(patch.object(worker, "price_transport", price))
        hooks.enter_context(patch.object(MaterialTape, "seal", seal_tape))
        if not grouped:
            hooks.enter_context(patch.object(MaterialTape, "append_batch", serial_append_batch))

        async with AsyncExitStack() as lifetime:
            clients = {}
            for role in p.ROLES:
                app[role] = worker.create_fss_worker_app(experiment, role, client_keys[role],
                    peer_connections={peer: (origins[peer], key) for peer, key in peer_keys[role].items()},
                    peer_credentials={peer: keys[role] for peer, keys in peer_keys.items() if role in keys},
                    source_pins=source.snapshot_pins, tape_directory=directory)
                await lifetime.enter_async_context(app[role].router.lifespan_context(app[role]))
                clients[role] = await lifetime.enter_async_context(client_type(
                    transport=httpx.ASGITransport(app=app[role]), base_url=origins[role],
                    headers={"Authorization": f"Bearer {client_keys[role]}"}))

            async def rpc(role, path, value=None):
                response = await clients[role].request("GET" if path == "manifest" else "POST", f"/v1/fss/{path}",
                    content=b"" if value is None else p.pack(value, limit=p.ADMISSION_LIMIT))
                response.raise_for_status()
                return p.unpack(response.content)

            epochs = {role: (await rpc(role, "manifest"))["epoch"] for role in p.ROLES}
            manifests = []
            for role in p.ROLES:
                reply = await rpc(role, "admit", {"request": request_id, "epoch": epochs[role],
                    "epochs": epochs, "rows": 4, "outputs": 2, "contract": contract,
                    "remaining_seconds": 120})
                manifests.append(reply["manifest"])

            client = _native.FssClientRequest(contract, bytes.fromhex(request_id), tuple(manifests), [1, 2, 1, 2])
            try:
                for role in p.ROLES:
                    assert await rpc(role, f"{request_id}/bind", {"request_frame": client.request_bytes()}) == {
                        "accepted": True}
                start = perf_counter()
                # Successful prepare confirms the native dealer validated every ACK.
                assert await rpc("dealer", f"{request_id}/prepare") == {"prepared": True}
                elapsed = perf_counter() - start
                await rpc("dealer", f"{request_id}/finish")
                for role in p.HOLDERS:
                    assert await rpc(role, f"{request_id}/cancel") == {"retired": True}
            finally:
                client.close()

    assert len(prices) == 3 and len(tapes) == 2
    assert all(resource == prices[0] for resource in prices)
    assert all(tape["records_written"] == prices[0].tape.records for tape in tapes)
    return {"records": sum(tape["records_written"] for tape in tapes), "material_acks": sum(ack_counts.values()),
        "packet_bytes": sum(tape["packet_bytes_written"] for tape in tapes),
        "tape_bytes": sum(tape["sealed_file_bytes"] for tape in tapes),
        "setup_body_bytes_including_seals": setup_body_bytes, "tape_writev_calls": writev_calls,
        "transport_reservation_bytes": prices[0].combined_reservation_bytes,
        "transport_limit_bytes": TRANSPORT_RESERVATION_LIMIT, "prepare_seconds": elapsed}


async def compare():
    target = Path("target")
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target, prefix="fusefss-material-delivery-") as root:
        directory = Path(root)
        experiment = _experiment(directory, requests=1, dense=True, input_rows=4).with_params(
            pipeline__components__linear__capacity="decoder",
            pipeline__components__linear__numeric_profile="fusefss.dense-rope-checked-ranges-ring50-q12.v1",
            pipeline__components__linear__material_delivery="batch-v1",
            pipeline__components__linear__online_schedule="tensor-v1")
        arms = {"serial_tape_writes": [], "grouped_tape_writes": []}
        for index in range(5):
            order = list(arms) if index % 2 == 0 else list(reversed(arms))
            for name in order:
                arms[name].append(await measure(experiment, directory, grouped=name == "grouped_tape_writes"))
    report = {}
    for name, runs in arms.items():
        seconds = [run.pop("prepare_seconds") for run in runs]
        assert all(run == runs[0] for run in runs)
        report[name] = {**runs[0], "prepare_seconds_samples": seconds, "prepare_seconds_median": median(seconds)}
    baseline, grouped = (runs[0] for runs in arms.values())
    for key in baseline.keys() - {"tape_writev_calls"}:
        assert baseline[key] == grouped[key], key
    assert grouped["tape_writev_calls"] < baseline["tape_writev_calls"]
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(compare()), indent=2, sort_keys=True))
