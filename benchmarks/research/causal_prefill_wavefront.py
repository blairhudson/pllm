"""Generated attention-only prepared prefill over real TCP.

Run with uv run --no-sync python -m benchmarks.research.causal_prefill_wavefront.
Uses installed prepared codecs, mask arithmetic, one-use correction store, KV
cache and WAN relay. Local setup emulates offline provisioning in memory.
No model, compiler binding, authenticated deployment, or security claim.

The MLP conveyor overlaps independent local tiles. Maverick fixes FIFO
replies under byte/slot credits before its final verification barrier. Here a
cell's QKV requires the earlier layer's output for the same chunk; attention
also requires the earlier chunk's KV at this layer. Only paired KV append
unlocks that prefix. The layer-major control uses the same bounded slots but
requires a layer barrier. Publication is after all cells, parity and cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import secrets
import statistics
import struct
from time import perf_counter

import numpy as np
import psutil

from pllm.deployment import LinkConditions, WanConditions
from pllm.runtime.correction_rendezvous import CorrectionRendezvous
from pllm.runtime.native import MaskedGEMM, mask_prepared_input, unmask_prepared_output
from pllm.runtime.native_wan import NativePartyNetwork
from pllm.runtime.preparation_protocol import (
    CorrectionPush,
    PreparationRequest,
    SessionAuthorization,
    derive_online_attempt_id,
    expand_output_mask,
    expand_preparation_mask,
    seeded_ring_profile,
)
from pllm.runtime.quantization import dequantize_matmul, quantize_activation_per_row, signed_dot_bound
from pllm.runtime.semantic_attention import (
    mask_causal_scores,
    semantic_attention_scores,
    semantic_attention_values,
)
from pllm.runtime.stage_protocol import MaskedStageRequest, PreparedStageBatchRequest, PreparedStageBatchResponse
from pllm.runtime.transformer_client import LayerCache
from scripts.conveyor_pipeline import Chunk, Credits, owned_compute, settle

ARMS = ("layer_major", "serial_chunk", "wavefront")
HEADER = struct.Struct("!HHBI")  # public layer, chunk, projection, payload length
SCALE = np.float32(1 / 64)
LAYOUT = "batch_kv_heads_sequence_feature"
MODEL = "generated-causal-prefill"


@dataclass(frozen=True)
class Geometry:
    rows: int = 65
    width: int = 32
    chunk_rows: int = 16
    layers: int = 4
    depth: int = 3

    def __post_init__(self):
        if not (3 <= self.rows <= 129 and 4 <= self.width <= 64
                and 1 <= self.chunk_rows <= 32 and 2 <= self.layers <= 6
                and 2 <= self.depth <= 4 and 2 <= len(self.chunks) <= 16):
            raise ValueError("geometry outside bounded multi-chunk fixture")

    @property
    def chunks(self):
        return tuple(slice(start, min(start + self.chunk_rows, self.rows))
                     for start in range(0, self.rows, self.chunk_rows))


def fixture(geometry):
    rng = np.random.default_rng(2031)
    rows, width = geometry.rows, geometry.width
    source = rng.normal(0, 0.75, (rows, width)).astype(np.float32)
    weights = tuple((rng.integers(-8, 9, (3 * width, width), dtype=np.int8),
                     rng.integers(-8, 9, (width, width), dtype=np.int8))
                    for _ in range(geometry.layers))
    return source, weights


def serial_reference(source, weights):
    """Token-major scalar reference with independent quantization, dot and prefix softmax."""
    width = source.shape[1]
    keys = [[] for _ in weights]
    values = [[] for _ in weights]
    output = []

    def linear(row, matrix):
        peak = max(abs(item) for item in row)
        scale = np.float32(peak / np.float32(127)) if peak else np.float32(1)
        codes = [max(-127, min(127, round(float(item / scale)))) for item in row]
        sums = [sum(x * w for x, w in zip(codes, column, strict=True))
                for column in matrix.tolist()]
        return np.array(sums, dtype=np.float32) * scale * SCALE

    for row in source:
        for layer, (qkv, project) in enumerate(weights):
            query, key, value = np.split(linear(row, qkv), 3)
            keys[layer].append(key)
            values[layer].append(value)
            scores = [math.fsum(float(a) * float(b) for a, b in zip(query, k, strict=True))
                      / math.sqrt(width) for k in keys[layer]]
            probabilities = [math.exp(score - max(scores)) for score in scores]
            total = math.fsum(probabilities)
            mixed = np.array([
                math.fsum(p * float(v[column]) for p, v in zip(probabilities, values[layer], strict=True)) / total
                for column in range(width)
            ], dtype=np.float32)
            row = row + linear(mixed, project)
        output.append(row)
    return np.stack(output), tuple((np.stack(k), np.stack(v)) for k, v in zip(keys, values, strict=True))


def attention(qkv, cache, span, rows):
    if cache.length != span.start:
        raise AssertionError("cache must own exactly the earlier causal prefix")
    query, key, value = np.split(qkv, 3, axis=1)
    keys, values = cache.append(key, value, maximum_sequence=rows)
    scores = semantic_attention_scores(query[None, None], keys[None, None], group=1, layout=LAYOUT)
    scores *= np.float32(qkv.shape[1] // 3) ** np.float32(-0.5)
    masked = mask_causal_scores(scores, np.arange(span.start, span.stop, dtype=np.int64), {})
    probs = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return semantic_attention_values(probs, values[None, None], group=1, layout=LAYOUT)[0, 0]


@dataclass(frozen=True)
class ClientMasks:
    input: np.ndarray
    output: np.ndarray
    tickets: tuple[str, ...]


def prepare(geometry, weights, store, session_id):
    """Issue complete, stage-bound inventory before opening online streams."""
    gemm = MaskedGEMM(threads=1)
    if not gemm.native:
        raise RuntimeError("experiment requires the installed native prepared kernels")
    body = sha256(b"".join(w.tobytes() for pair in weights for w in pair)).hexdigest()
    ids = tuple(f"{layer}.{name}" for layer in range(geometry.layers) for name in ("qkv", "out"))
    count = geometry.rows * len(ids)
    authorization = SessionAuthorization(session_id, MODEL, body, body, 8, 8, count, geometry.rows, ids)
    auth_bytes = len(authorization.pack())
    store.register_session(authorization)
    store.authorize_session(authorization, auth_bytes)
    profile = seeded_ring_profile(signed_dot_bound(geometry.width, 8, 8))
    masks, stages = {}, {}
    offline = {"authorization_body_bytes": auth_bytes, "seed_request_body_bytes": 0,
               "correction_push_body_bytes": 0, "prepared_rows": count}
    for layer, pair in enumerate(weights):
        for projection, weight in enumerate(pair):
            stage_id = ids[2 * layer + projection]
            request = PreparationRequest(
                secrets.token_hex(16), session_id, MODEL, body, stage_id,
                sha256(weight.tobytes()).hexdigest(), geometry.rows, geometry.width, weight.shape[0],
                8, 8, profile.signed_output_bound, profile.ring, profile.modulus,
                profile.wire_bits, secrets.token_bytes(32),
            )
            matrix = gemm.compile(weight)
            r, s = expand_preparation_mask(request), expand_output_mask(request)
            correction = (matrix.modular(r, profile.modulus) - s) & np.uint32(profile.modulus - 1)
            push = CorrectionPush(
                request.attempt_id, session_id, MODEL, body, stage_id, request.weight_digest,
                request.rows, request.in_features, request.out_features, 8, 8,
                profile.signed_output_bound, profile.ring, profile.modulus, profile.wire_bits, correction,
            )
            push_bytes = len(push.pack())
            store.preload_bulk(push, push_bytes)
            offline["seed_request_body_bytes"] += len(request.pack())
            offline["correction_push_body_bytes"] += push_bytes
            tickets = tuple(derive_online_attempt_id(push, row) for row in range(geometry.rows))
            masks[layer, projection] = ClientMasks(r, s, tickets)
            stages[layer, projection] = (matrix, request.context, tickets)
    return profile, masks, stages, offline


async def receive(reader, limit):
    header = await reader.readexactly(HEADER.size)
    layer, chunk, projection, size = HEADER.unpack(header)
    if not 0 < size + HEADER.size <= limit:
        raise ValueError("prefill frame exceeds public byte credit")
    return (layer, chunk, projection), await reader.readexactly(size)


async def send(writer, key, body, limit):
    if HEADER.size + len(body) > limit:
        raise ValueError("prefill frame exceeds public byte credit")
    writer.write(HEADER.pack(*key, len(body)) + body)
    await writer.drain()


async def close_writer(writer):
    writer.close()
    try:
        await writer.wait_closed()
    except ConnectionError:
        pass


async def run_arm(geometry, source, weights, expected, arm, *, wan=False, fault=None, events=None):
    """Return only checked output/KV; events carry public coordinates and counters."""
    if arm not in ARMS or fault not in (None, "first_reply", "final_reply", "missing_inventory", "replay"):
        raise ValueError("unknown prefill arm or fault")
    chunks = geometry.chunks
    cells = [(layer, chunk) for layer in range(geometry.layers) for chunk in range(len(chunks))]
    if arm == "serial_chunk":
        cells.sort(key=lambda cell: cell[::-1])
    elif arm == "wavefront":
        cells.sort(key=lambda cell: (sum(cell), -cell[0]))
    depth = 1 if arm == "serial_chunk" else geometry.depth
    events = [] if events is None else events
    session_id = secrets.token_hex(16)
    count = geometry.rows * 2 * geometry.layers
    store = CorrectionRendezvous(timeout=5, capacity=count, max_bytes=2 << 20, session_capacity=1)
    offline_started = perf_counter()
    profile, masks, stages, offline = prepare(geometry, weights, store, session_id)
    offline["setup_seconds"] = perf_counter() - offline_started
    correction_bytes = sum(geometry.rows * stage.out_features * 4 for _, stage, _ in stages.values())
    mask_bytes = sum(item.input.nbytes + item.output.nbytes for item in masks.values())
    # Body framing is <128 bytes beyond residues and 16-byte row tickets.
    max_rows = geometry.chunk_rows
    res_bytes = profile.wire_bits // 8
    reservation = Chunk(0, HEADER.size + 128 + max_rows * (geometry.width * res_bytes + 16),
                        HEADER.size + 128 + max_rows * 3 * geometry.width * res_bytes)
    credits = Credits(depth, depth * reservation.wire_bytes)
    claimed = set()
    clients = asyncio.Lock()
    provider = asyncio.Lock()
    wire = dict(client_tx=0, server_rx=0, server_tx=0, client_rx=0)
    metrics = dict.fromkeys(("vertical_wait", "layer_barrier_wait", "slot_or_order_wait",
                             "causal_prefix_wait", "client_compute_wait", "provider_compute_wait",
                             "client_compute", "provider_compute", "round_trip"), 0.)
    timing = {}
    caches = [LayerCache() for _ in range(geometry.layers)]
    output = np.empty_like(source)
    retained = {}
    peak_retained_bytes = 0
    prefix = {cell: asyncio.Event() for cell in cells}
    finished = {}
    changed = asyncio.Event()
    accepted = asyncio.Queue(maxsize=geometry.depth)
    accepted_writers = []
    clock = perf_counter()

    def event(name, key=None, **fields):
        events.append({"event": name, "cell": key, "seconds": perf_counter() - clock, **fields})

    async def compute(lock, role, function, *args):
        start = perf_counter()
        async with lock:
            metrics[f"{role}_compute_wait"] += perf_counter() - start
            value, (begin, end) = await owned_compute(function, *args)
            metrics[f"{role}_compute"] += end - begin
            return value

    async def serve(reader, writer):
        while True:
            try:
                key, body = await receive(reader, reservation.request_bytes)
            except asyncio.IncompleteReadError as exc:
                if not exc.partial and finished.keys() == set(cells):
                    return
                raise
            wire["server_rx"] += HEADER.size + len(body)
            layer, chunk, projection = key
            if chunk >= len(chunks) or (layer, projection) not in stages:
                raise ValueError("invalid public projection coordinates")
            span = chunks[chunk]
            rows = span.stop - span.start
            matrix, stage, tickets = stages[layer, projection]
            batch = PreparedStageBatchRequest.unpack(body, max_rows=rows,
                                                     max_tensor_elements=rows * stage.in_features)
            if (batch.masked_input.shape != (rows, stage.in_features)
                    or batch.wire_bits != profile.wire_bits or batch.correlation_ids != tickets[span]):
                raise ValueError("prepared request differs from admitted projection or row span")
            request = MaskedStageRequest(
                model=MODEL, stage_id=stage.stage_id, correlation_id=batch.batch_id,
                masked_input=batch.masked_input, activation_scales=np.ones(rows, dtype=np.float32),
                modulus=profile.modulus, wire_bits=profile.wire_bits, ring=profile.ring,
                body_fingerprint=stage.body_fingerprint, weight_digest=stage.weight_digest,
                weight_bits=8, activation_bits=8, session_id=session_id, out_features=stage.out_features,
                signed_output_bound=profile.signed_output_bound,
            )
            corrections = store.consume_preloaded_batch(request, batch.correlation_ids)
            event("consumed", key, rows=rows)

            def evaluate():
                fixed = np.concatenate([item.correction for item in corrections], axis=0)
                value = (matrix.modular(batch.masked_input, profile.modulus) + fixed) & np.uint32(profile.modulus - 1)
                corrupt = ((fault == "first_reply" and key == (0, 0, 0))
                           or (fault == "final_reply" and key == (*cells[-1], 1)))
                batch_id = secrets.token_hex(16) if corrupt else batch.batch_id
                return PreparedStageBatchResponse(batch_id, value, profile.wire_bits).pack()

            response = await compute(provider, "provider", evaluate)
            await send(writer, key, response, reservation.reply_bytes)
            wire["server_tx"] += HEADER.size + len(response)

    async def project(reader, writer, key, span, value):
        layer, _, projection = key
        material = masks[layer, projection]
        tickets = material.tickets[span]
        if not claimed.isdisjoint(tickets):
            raise ValueError("client attempted to reuse prepared rows")
        claimed.update(tickets)
        batch_id = secrets.token_hex(16)

        def encode():
            codes = quantize_activation_per_row(value, bits=8)
            masked = mask_prepared_input(codes.values, material.input[span], profile.wire_bits)
            return PreparedStageBatchRequest(batch_id, tickets, masked, profile.wire_bits).pack(), codes.scales

        body, scales = await compute(clients, "client", encode)
        start = perf_counter()
        await send(writer, key, body, reservation.request_bytes)
        wire["client_tx"] += HEADER.size + len(body)
        reply_key, response = await receive(reader, reservation.reply_bytes)
        wire["client_rx"] += HEADER.size + len(response)
        metrics["round_trip"] += perf_counter() - start
        rows = span.stop - span.start
        out_mask = material.output[span]

        def decode():
            reply = PreparedStageBatchResponse.unpack(response, max_rows=rows, max_tensor_elements=out_mask.size)
            if (reply_key != key or reply.batch_id != batch_id or reply.wire_bits != profile.wire_bits
                    or reply.masked_output.shape != out_mask.shape):
                raise ValueError("mismatched prepared projection reply")
            fixed = unmask_prepared_output(reply.masked_output, out_mask, profile.wire_bits)
            if np.any(np.abs(fixed) > profile.signed_output_bound):
                raise ValueError("prepared projection exceeds admitted signed bound")
            return dequantize_matmul(fixed, scales, np.full(out_mask.shape[1], SCALE, dtype=np.float32))

        fixed = await compute(clients, "client", decode)
        if fault == "replay" and key == (0, 0, 0):
            await send(writer, key, body, reservation.request_bytes)
            await receive(reader, reservation.reply_bytes)
            raise AssertionError("provider accepted replay")
        return fixed

    async def execute(cell, stream):
        nonlocal peak_retained_bytes
        layer, chunk = cell
        span = chunks[chunk]
        value = source[span] if layer == 0 else retained.pop((layer - 1, chunk))
        timing[cell] = [perf_counter(), None]
        event("start", cell, in_flight=credits.chunks)
        qkv = await project(*stream, (*cell, 0), span, value)
        start = perf_counter()
        if chunk:
            await prefix[layer, chunk - 1].wait()
        metrics["causal_prefix_wait"] += perf_counter() - start
        mixed = await compute(clients, "client", attention, qkv, caches[layer], span, geometry.rows)
        del qkv
        prefix[cell].set()
        event("kv", cell, end=span.stop)
        result = value + await project(*stream, (*cell, 1), span, mixed)
        if layer + 1 == geometry.layers:
            output[span] = result
        else:
            retained[cell] = result
            peak_retained_bytes = max(peak_retained_bytes, sum(x.nbytes for x in retained.values()))
        finished[cell] = timing[cell][1] = perf_counter()
        event("done", cell)

    async def schedule(group, idle, started):
        def release(stream):
            credits.release(reservation)
            idle.append(stream)
            changed.set()

        pending = list(cells)
        while pending or credits.chunks:
            changed.clear()
            for layer, chunk in tuple(pending):
                if not idle or credits.chunks >= credits.max_chunks:
                    break
                cell = (layer, chunk)
                vertical = started if not layer else finished.get((layer - 1, chunk))
                if vertical is None:
                    continue
                barrier = vertical
                if arm == "layer_major" and layer:
                    prior = [finished.get((layer - 1, c)) for c in range(len(chunks))]
                    if None in prior:
                        continue
                    barrier = max(prior)
                now = perf_counter()
                metrics["vertical_wait"] += vertical - started
                metrics["layer_barrier_wait"] += barrier - vertical
                metrics["slot_or_order_wait"] += now - barrier
                pending.remove(cell)
                credits.acquire(reservation)
                stream = idle.pop()
                # Release even if cancelled before the cell coroutine starts.
                task = group.create_task(execute(cell, stream))
                task.add_done_callback(lambda _, stream=stream: release(stream))
            if pending or credits.chunks:
                await changed.wait()

    def accept(reader, writer):
        if len(accepted_writers) == geometry.depth:
            writer.close()
            return
        accepted_writers.append(writer)
        accepted.put_nowait((reader, writer))

    # Same number of persistent flows and one client/provider compute slot in every arm.
    # Only the serial control limits admission to one active cell.
    relay = None
    process = psutil.Process()
    rss = [process.memory_info().rss]

    async def sample_rss():
        while True:
            rss.append(process.memory_info().rss)
            await asyncio.sleep(0.005)

    def retire():
        before = store.stats()
        store.burn_reserved(session_id, frozenset(
            ticket for item in masks.values() for ticket in item.tickets
        ))
        after_burn = store.stats()
        store.terminal(session_id)
        remaining = store.stats()
        masks.clear()
        event("retired", consumed_rows=remaining["consumed"], client_claimed_rows=len(claimed),
              already_burned_without_consumption=before["burned"] - before["consumed"],
              unused_provider_rows_burned=after_burn["burned"] - before["burned"],
              unused_client_rows_burned=count - len(claimed), in_flight=credits.chunks,
              remaining_provider_rows=remaining["entries"], remaining_sessions=remaining["sessions"])
        return remaining

    try:
        if fault == "missing_inventory":
            store.burn_reserved(session_id, frozenset({masks[0, 0].tickets[0]}))
        async with asyncio.timeout(15), AsyncExitStack() as stack:
            server = await asyncio.start_server(accept, "127.0.0.1", 0, limit=16 << 10)
            await stack.enter_async_context(server)
            port = server.sockets[0].getsockname()[1]
            if wan:
                relay = NativePartyNetwork(
                    WanConditions(download_mbps=100., upload_mbps=40.), ("client", "provider"),
                    link_conditions=LinkConditions(latency_ms=15.),
                )
                relay.start([("client", "provider", 0, port)])
                port = relay.servers[0].sockets[0].getsockname()[1]
            idle = []
            for _ in range(geometry.depth):
                stream = await asyncio.open_connection("127.0.0.1", port, limit=16 << 10)
                stack.push_async_callback(close_writer, stream[1])
                idle.append(stream)
            providers = [await accepted.get() for _ in range(geometry.depth)]
            for _, writer in providers:
                stack.push_async_callback(close_writer, writer)
            async with asyncio.TaskGroup() as group:
                for peer in providers:
                    group.create_task(serve(*peer))
                rss_sampler = group.create_task(sample_rss())
                clock = perf_counter()
                event("online_start")
                await schedule(group, idle, clock)
                online_seconds = perf_counter() - clock
                for _, writer in idle:
                    writer.write_eof()
                rss_sampler.cancel()
            pacer = relay.snapshot() if relay else None
        if wire["client_tx"] != wire["server_rx"] or wire["server_tx"] != wire["client_rx"]:
            raise AssertionError("TCP frame ledger did not reconcile")
        if pacer and pacer["directed_stream_bytes"] != {
            "client->provider": wire["client_tx"], "provider->client": wire["server_tx"],
        }:
            raise AssertionError("WAN shared pacing ledger did not reconcile")
        kv = tuple((cache.key, cache.value) for cache in caches)
        if any(cache.length != geometry.rows for cache in caches):
            raise AssertionError("incomplete causal prefix")
        actual_tensors = (output, *(tensor for pair in kv for tensor in pair))
        expected_tensors = (expected[0], *(tensor for pair in expected[1] for tensor in pair))
        for actual, clear in zip(actual_tensors, expected_tensors, strict=True):
            np.testing.assert_allclose(actual, clear, rtol=2e-6, atol=5e-7)
        errors = [float(np.max(np.abs(x - y))) for x, y in zip(actual_tensors, expected_tensors, strict=True)]
    finally:
        if relay is not None:
            relay.close()
        # A startup failure may occur before server streams were registered with the stack.
        cleanup = asyncio.gather(*(close_writer(writer) for writer in accepted_writers))
        late_cancel = await settle(cleanup)
        retirement = retire()
        if late_cancel:
            raise asyncio.CancelledError

    if retirement["consumed"] != count or len(claimed) != count or credits.chunks or retained:
        raise AssertionError("incomplete retirement")
    event("published")
    diagonal_overlaps = []
    for layer, chunk in cells:
        other = (layer - 1, chunk + 1)
        if other not in timing:
            continue
        start, end = timing[layer, chunk]
        other_start, other_end = timing[other]
        overlap = min(end, other_end) - max(start, other_start)
        if overlap > 0:
            diagonal_overlaps.append(overlap)
    return output, kv, {
        "online_seconds": online_seconds, "wire": wire, "pacer": pacer, "offline_local": offline,
        "projection_pairs": len(cells) * 2,
        "wait_and_compute_seconds_summed": metrics, "retirement": events[-2],
        "max_abs_error": {"output": errors[0], "kv": max(errors[1:])},
        "diagonal_overlapping_pairs": len(diagonal_overlaps),
        "diagonal_pair_overlap_seconds_summed": sum(diagonal_overlaps),
        "memory": {
            "peak_live_cells": credits.peak_chunks, "peak_reserved_frame_bytes": credits.peak_bytes,
            "frame_budget_bytes": credits.max_bytes, "peak_intermediate_queue_bytes": peak_retained_bytes,
            "retained_kv_bytes": sum(k.nbytes + v.nbytes for k, v in kv),
            "preloaded_client_mask_array_bytes": mask_bytes, "preloaded_provider_correction_array_bytes": correction_bytes,
            "sampled_process_rss_baseline_bytes": rss[0], "sampled_process_rss_peak_bytes": max(rss),
            "online_rss_samples": len(rss) - 1,
        },
    }


async def compare(geometry, repeats, *, wan):
    source, weights = fixture(geometry)
    expected = serial_reference(source, weights)
    samples = {arm: [] for arm in ARMS}
    baseline = None
    for repeat in range(repeats):
        for arm in ARMS[repeat % len(ARMS):] + ARMS[:repeat % len(ARMS)]:
            output, kv, sample = await run_arm(geometry, source, weights, expected, arm, wan=wan)
            current = (tuple(sha256(t.tobytes()).hexdigest() for t in (output, *(t for pair in kv for t in pair))),
                       sample["wire"])
            if baseline is None:
                baseline = current
            if current != baseline:
                raise AssertionError("arms must have identical output, KV and online bytes")
            samples[arm].append(sample)
    return {
        "profile": "simulated WAN, existing shared TCP pacer, 100/40 Mbps per party, 30ms RTT" if wan else "local TCP unshaped",
        "geometry": vars(geometry), "chunk_lengths": [span.stop - span.start for span in geometry.chunks],
        "scope": "QKV + output projection, single-head causal softmax, residual and client-local KV; no MLP",
        "timing_scope": "online from established streams through last cell; excludes offline setup, teardown and reference",
        "byte_scope": "measured online TCP payload; offline serialized bodies counted locally, not transported",
        "memory_scope": "logical array/frame subsets and sampled whole-process RSS; excludes transport buffers from logical counters",
        "samples": samples, "output_and_kv_sha256": baseline[0],
        "median_online_seconds": {arm: statistics.median(s["online_seconds"] for s in samples[arm]) for arm in ARMS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan", action="store_true")
    parser.add_argument("--samples", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = asyncio.run(compare(Geometry(), args.samples, wan=args.wan))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(payload + "\n")
    print(payload if not args.output else json.dumps(report["median_online_seconds"]))


if __name__ == "__main__":
    main()
