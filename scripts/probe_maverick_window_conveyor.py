"""Execute tiny Maverick-style window batches over real loopback TCP.

Run: uv run --no-sync python -m scripts.probe_maverick_window_conveyor
Add --wan for shared 100/40 Mbps per party and 30 ms emulated RTT in both arms.
Dense generated codes and dense challenge framing are algebra controls only.
No model, actual M-X geometry, native capsule, or privacy/soundness claim.

Unlike the plaintext MLP conveyor's two-frame sender and gate/reply write
metric, this conveyor reserves the whole exchange through reply fixation and
measures kernel execution against delivery spans. GKM's descriptor-checked
role exchanges and prepared stage batches can use the same admission/readiness
pattern once their own one-use and finish transitions allow concurrent chunks.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import secrets
import statistics
import struct
from time import perf_counter

import numpy as np

from scripts.conveyor_pipeline import Chunk, Credits, exchange, owned_compute, settle

FIELD = 2_013_265_921
HEADER = struct.Struct("!4s16s32sBBIII")
BATCH = REPETITIONS = 2
RANDOM = secrets.SystemRandom()


@dataclass(frozen=True)
class Window(Chunk):
    phase: int  # 0/1: original layer; 2: auxiliary.
    window: int
    original: int


def schedule(width, windows):
    if (type(width) is not int or type(windows) is not int
            or not (8 <= width <= 128 and 1 <= windows <= 32)):
        raise ValueError("fixture geometry outside tiny experiment limits")
    original = []
    for window in range(windows):
        original.append((0, window))
        if window:
            original.append((1, window - 1))
    original.append((1, windows - 1))
    frame = HEADER.size + 4 * BATCH * width
    originals = tuple(Window(i, frame, frame, layer, window, i)
                      for i, (layer, window) in enumerate(original))
    aux_frame = HEADER.size + 4 * REPETITIONS * 2 * width
    auxiliary = tuple(Window(len(originals) + w.ordinal, aux_frame, aux_frame, 2,
                             w.window, w.ordinal) for w in originals)
    return originals, auxiliary


def multiply(left, right):
    # Split one operand into 16-bit limbs. With inner dimension <=384 each
    # signed i64 accumulation and the final, separately reduced shift fit.
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)
    low = (left @ (right & 0xffff)) % FIELD
    high = (left @ (right >> 16)) % FIELD
    return (low + (high << 16)) % FIELD


def sparse(rows, width):
    result = np.zeros((rows, width), dtype=np.int64)
    for row in result:
        for index in RANDOM.sample(range(width), 4):
            row[index] = 1 + RANDOM.randrange(FIELD - 1)
    return result


def fixture(width, windows):
    rng = np.random.default_rng(2031)

    def field(*shape):
        return rng.integers(0, FIELD, size=shape, dtype=np.int64)

    source = tuple(field(BATCH, width) for _ in range(windows))
    weights = tuple(field(windows, width, width) for _ in range(2))
    gx = field(BATCH, width, 2 * width)
    gy = field(width, 2 * width)
    gp = field(BATCH * width, 3 * width)
    binding = hashlib.sha256()
    for value in (*weights, gx, gy, gp):
        binding.update(value.astype("<u4").tobytes())
    return source, weights, gx, gy, gp, binding.digest()


def oracle(source, weights):
    """Independent clear scalar Python integer arithmetic, outside timing."""
    current = [batch.tolist() for batch in source]
    for layer in weights:
        current = [
            [[sum(w * x for w, x in zip(row, slot)) % FIELD for row in matrix]
             for slot in batch]
            for matrix, batch in zip(layer.tolist(), current)
        ]
    return np.array(current, dtype="<u4").tobytes()


def pack(session, binding, chunk, reply, values):
    body = values.astype("<u4").tobytes()
    return HEADER.pack(b"MWC1", session, binding, int(reply), chunk.phase,
                       chunk.ordinal, chunk.window, len(body)) + body


async def read(reader, session, binding, chunk, reply):
    size = (chunk.reply_bytes if reply else chunk.request_bytes) - HEADER.size
    expected = (b"MWC1", session, binding, int(reply), chunk.phase,
                chunk.ordinal, chunk.window, size)
    raw = await reader.readexactly(HEADER.size)
    if HEADER.unpack(raw) != expected:
        raise ValueError("window frame binding/order/size mismatch")
    return raw + await reader.readexactly(size)


def unpack(frame, width):
    value = np.frombuffer(frame, dtype="<u4", offset=HEADER.size).reshape(BATCH, width)
    if np.any(value >= FIELD):
        raise ValueError("noncanonical window field element")
    return value


def projection(matrix, gy):
    q = multiply(gy.T, matrix)
    # Ordered B=2 body pair: same matrix, independent inputs/noise.
    return np.concatenate((q.T, q.T))


def reply_values(chunk, payload, matrix, gy):
    if chunk.phase < 2:
        return multiply(payload, matrix.T)
    return multiply(payload, projection(matrix, gy).T)


def verify(matrix, gy, gp, masked, raw, primary, aux):
    secondary = sparse(REPETITIONS, gp.shape[1])
    qaux = multiply(projection(matrix, gy).T, gp)
    expected = multiply(multiply(primary, qaux), secondary.T)
    actual = multiply(aux, multiply(gp, secondary.T))
    if not np.array_equal(expected, actual):
        raise ValueError("secondary window verification failed")
    for i, u in enumerate(aux.reshape(REPETITIONS, BATCH, matrix.shape[1])):
        lhs = multiply(masked, u.T).diagonal()
        rhs = multiply(raw, multiply(gy, primary[i, :, None])).ravel()
        if not np.array_equal(lhs, rhs):
            raise ValueError("original window verification failed")


def overlap(compute, transport):
    """Duration and count of computation intervals intersecting other traffic."""
    seconds = count = 0
    # Each compute lane is serial; union overlapping wire spans per computation.
    for ordinal, (start, end) in compute.items():
        right_edge = start
        hit = False
        for left, right in sorted(span for other, span in transport.items() if ordinal != other):
            used = max(0., min(end, right) - max(right_edge, left))
            seconds += used
            hit |= used > 0
            right_edge = max(right_edge, min(end, right))
        count += hit
    return {"seconds": seconds, "compute_chunks_overlapping": count}


async def run_case(*, width=64, windows=12, depth=1, max_bytes=None, wan=False,
                   timeout=10, fault=None, events=None):
    """One attempt. Optional event sink exposes public ordinals/times only."""
    if type(depth) is not int or not 1 <= depth <= 8:
        raise ValueError("fixture depth outside tiny experiment limits")
    if fault not in (None, "original", "aux", "replay", "trailing", "provider_terminal"):
        raise ValueError("unknown fixture fault")
    originals, auxiliary = schedule(width, windows)
    chunks = originals + auxiliary
    largest = chunks[-1].wire_bytes
    cap = depth * largest if max_bytes is None else max_bytes
    if type(cap) is not int or not largest <= cap <= 8 * largest:
        raise ValueError("window byte budget outside fixture limits")
    credits = Credits(depth, cap)
    source, weights, gx, gy, gp, binding = fixture(width, windows)
    clear = oracle(source, weights)
    session = secrets.token_bytes(16)
    events = [] if events is None else events
    ready_flags = [asyncio.Event() for _ in source]
    tentative = [None] * windows
    originals_fixed = {}
    auxiliary_fixed = {}
    intervals = {kind: {} for kind in (
        "prepare", "evaluate", "send", "provider_receive", "reply_write", "receive",
    )}
    wire = dict(client_tx=0, provider_rx=0, provider_tx=0, client_rx=0)
    issued = evaluated = 0  # Independent monotonic one-use cursors; never reset.

    def event(name, ordinal=None):
        events.append({"event": name, "ordinal": ordinal, "time": perf_counter()})

    async def ready(chunk):
        if chunk.phase == 1:
            await ready_flags[chunk.window].wait()

    def original_request(chunk, value):
        noise = sparse(BATCH, gx.shape[2])
        matrix = weights[chunk.phase][chunk.window]
        masked, correction = np.empty_like(value), np.empty_like(value)
        for slot in range(BATCH):
            masked[slot] = (value[slot] + multiply(gx[slot], noise[slot])) % FIELD
            correction[slot] = multiply(multiply(matrix, gx[slot]), noise[slot])
        return pack(session, binding, chunk, False, masked), correction

    async def prepare(chunk):
        nonlocal issued
        if issued != chunk.ordinal:
            raise ValueError("window material replay/order mismatch")
        issued += 1
        event("issued", chunk.ordinal)
        if chunk.phase == 2:
            event("primary_sample", chunk.ordinal)
            frame, interval = await owned_compute(
                lambda: pack(session, binding, chunk, False, sparse(REPETITIONS, 2 * width))
            )
            context = (frame, None)
        else:
            value = source[chunk.window] if chunk.phase == 0 else tentative[chunk.window]
            (frame, correction), interval = await owned_compute(original_request, chunk, value)
            context = (frame, correction)
        intervals["prepare"][chunk.ordinal] = interval
        return frame, context

    def fix(chunk, context, response):
        request, correction = context
        raw = unpack(response, 2 * width if chunk.phase == 2 else width)
        if chunk.phase == 2:
            auxiliary_fixed[chunk.original] = (request, response)
            event("aux_fixed", chunk.ordinal)
        else:
            originals_fixed[chunk.ordinal] = (request, response)
            tentative[chunk.window] = (raw.astype(np.int64) - correction) % FIELD
            event("original_fixed", chunk.ordinal)
            if chunk.phase == 0:
                ready_flags[chunk.window].set()

    async def write(writer, frame, direction):
        start = perf_counter()
        writer.write(frame)
        await writer.drain()
        wire[direction] += len(frame)
        return start, perf_counter()

    async def provider(reader, writer):
        nonlocal evaluated
        prior = None
        try:
            for chunk in chunks:
                request = await read(reader, session, binding, chunk, False)
                intervals["provider_receive"][chunk.ordinal] = perf_counter()
                wire["provider_rx"] += len(request)
                payload = unpack(request, 2 * width if chunk.phase == 2 else width)
                if evaluated != chunk.ordinal:
                    raise ValueError("evaluator replay/order mismatch")
                evaluated += 1
                original = originals[chunk.original]
                matrix = weights[original.phase][original.window]
                output, interval = await owned_compute(reply_values, chunk, payload, matrix, gy)
                intervals["evaluate"][chunk.ordinal] = interval
                if (fault == "original" and chunk == originals[-1]
                        or fault == "aux" and chunk == auxiliary[-1]):
                    output[-1, -1] = (output[-1, -1] + 1) % FIELD
                response = pack(session, binding, chunk, True, output)
                if fault == "replay" and chunk == auxiliary[-1]:
                    response = prior
                prior = response if fault == "replay" else None
                intervals["reply_write"][chunk.ordinal] = await write(writer, response, "provider_tx")
            if await reader.read(1):
                raise ValueError("trailing window request")
            if fault == "trailing":
                await write(writer, b"x", "provider_tx")
            if fault == "provider_terminal":
                raise ValueError("evaluator failed terminal transition")
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def connected(reader, writer, provider_task):
        async def send(chunk, frame):
            intervals["send"][chunk.ordinal] = await write(writer, frame, "client_tx")

        async def receive(chunk):
            response = await read(reader, session, binding, chunk, True)
            intervals["receive"][chunk.ordinal] = perf_counter()
            wire["client_rx"] += len(response)
            return response

        for phase in (originals, auxiliary):
            await exchange(phase, credits, ready=ready, prepare=prepare, send=send,
                           receive=receive, fix=fix)
        writer.write_eof()
        if await reader.read(1):
            raise ValueError("trailing window reply")
        await provider_task
        expected_wire = dict(
            client_tx=sum(c.request_bytes for c in chunks),
            provider_tx=sum(c.reply_bytes for c in chunks),
        )
        if wire != expected_wire | {"provider_rx": expected_wire["client_tx"],
                                    "client_rx": expected_wire["provider_tx"]}:
            raise AssertionError("window wire ledger mismatch")
        for chunk in originals:
            event("secondary_sample", chunk.ordinal)
            request, response = originals_fixed[chunk.ordinal]
            primary, aux = auxiliary_fixed[chunk.ordinal]
            await owned_compute(
                verify, weights[chunk.phase][chunk.window], gy, gp,
                unpack(request, width), unpack(response, width),
                unpack(primary, 2 * width), unpack(aux, 2 * width),
            )
        output = np.array(tentative, dtype="<u4").tobytes()
        if output != clear:
            raise AssertionError("accepted output differs from independent scalar oracle")
        return hashlib.sha256(output).hexdigest()

    accepted = asyncio.get_running_loop().create_future()

    def accept(reader, writer):
        if accepted.done():
            writer.close()
        else:
            accepted.set_result((reader, writer))

    server = await asyncio.start_server(accept, "127.0.0.1", 0, limit=16 << 10)
    port = server.sockets[0].getsockname()[1]
    relay = client = provider_task = None
    started = perf_counter()

    async def close_streams():
        server.close()
        if provider_task is not None:
            provider_task.cancel()
            await settle(provider_task)
        writers = [client]
        if accepted.done() and not accepted.cancelled():
            writers.append(accepted.result()[1])
        for writer in writers:
            if writer is not None:
                writer.close()
                with suppress(ConnectionError):
                    await writer.wait_closed()
        await server.wait_closed()

    try:
        if wan:
            from pllm.deployment import LinkConditions, WanConditions
            from pllm.runtime.native_wan import NativePartyNetwork

            relay = NativePartyNetwork(WanConditions(download_mbps=100., upload_mbps=40.),
                                       ("client", "provider"),
                                       link_conditions=LinkConditions(latency_ms=15.))
            relay.start([("client", "provider", 0, port)])
            port = relay.servers[0].sockets[0].getsockname()[1]
        started = perf_counter()
        async with asyncio.timeout(timeout):
            reader, client = await asyncio.open_connection("127.0.0.1", port, limit=16 << 10)
            provider_task = asyncio.create_task(provider(*await accepted))
            digest = await connected(reader, client, provider_task)
        pacer = relay.snapshot() if relay else None
        if pacer and pacer["directed_stream_bytes"] != {
            "client->provider": wire["client_tx"], "provider->client": wire["provider_tx"],
        }:
            raise AssertionError("window relay bytes did not reconcile")
    finally:
        closing = asyncio.create_task(close_streams())
        try:
            cancelled = await settle(closing)
            closing.result()
        finally:
            elapsed = perf_counter() - started
            if relay is not None:
                relay.close()
            tentative.clear()
            originals_fixed.clear()
            auxiliary_fixed.clear()
            retired = {
                "event": "retired", "ordinal": None, "time": perf_counter(),
                "issued": issued, "evaluated": evaluated,
                "client_unused_burned": len(chunks) - issued,
                "provider_unused_burned": len(chunks) - evaluated,
                "outstanding_credits": credits.chunks,
            }
            events.append(retired)
        if cancelled:
            raise asyncio.CancelledError
    event("committed")
    requests = {i: (start, intervals["provider_receive"][i])
                for i, (start, _) in intervals["send"].items()}
    replies = {i: (start, intervals["receive"][i])
               for i, (start, _) in intervals["reply_write"].items()}
    return {
        "depth": depth, "elapsed_seconds": elapsed, "output_sha256": digest,
        "issued": issued, "evaluated": evaluated, "frame_pairs": len(chunks), "wire": wire,
        "retirement": {key: retired[key] for key in (
            "client_unused_burned", "provider_unused_burned", "outstanding_credits",
        )},
        "peak_chunks": credits.peak_chunks, "peak_inflight_wire_bytes": credits.peak_bytes,
        "inflight_wire_budget_bytes": cap, "retained_transcript_frame_bytes": sum(
            chunk.wire_bytes for chunk in chunks),
        "prepare_seconds": sum(end - start for start, end in intervals["prepare"].values()),
        "provider_evaluate_seconds": sum(end - start for start, end in intervals["evaluate"].values()),
        "prepare_vs_other_request_delivery": overlap(intervals["prepare"], requests),
        "prepare_vs_other_reply_delivery": overlap(intervals["prepare"], replies),
        "evaluate_vs_other_request_socket_write": overlap(intervals["evaluate"], intervals["send"]),
        "pacer": pacer,
    }


async def compare(width, windows, depth, repeats, wan):
    if not 2 <= depth <= 8 or not 1 <= repeats <= 20:
        raise ValueError("compare requires depth 2–8 and repeats 1–20")
    arms = {"serial": [], "overlap": []}
    _, auxiliary = schedule(width, windows)
    max_bytes = depth * auxiliary[-1].wire_bytes
    for repeat in range(repeats):
        for name in (arms if repeat % 2 == 0 else reversed(arms)):
            arms[name].append(await run_case(width=width, windows=windows, wan=wan,
                                             max_bytes=max_bytes, depth=1 if name == "serial" else depth))
    cases = arms["serial"] + arms["overlap"]
    if any((row["output_sha256"], row["wire"]) != (cases[0]["output_sha256"], cases[0]["wire"])
           for row in cases):
        raise AssertionError("conveyor controls differ in accepted output or TCP bytes")
    medians = {name: statistics.median(row["elapsed_seconds"] for row in rows)
               for name, rows in arms.items()}
    return {
        "scope": "executed generated field algebra, framing and verification over real TCP",
        "link": "simulated WAN: shared 100 Mbps down/40 Mbps up per party, 30 ms RTT" if wan
        else "unshaped local loopback",
        "geometry": {"width": width, "windows_per_layer": windows, "layers": 2, "batch": BATCH},
        "measurements": "kernel thread wall intervals and socket events; frame delivery includes "
                        "socket buffering, propagation and receiver scheduling; no scheduled estimates",
        "limitations": "Dense generated codes and challenge frames; no native capsule, model "
                       "numeric path, allocator quote, process isolation or security qualification.",
        "median_seconds": medians, "median_serial_over_overlap": medians["serial"] / medians["overlap"],
        "arms": arms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--wan", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(compare(**vars(args))), indent=2))


if __name__ == "__main__":
    main()
