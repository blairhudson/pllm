"""Protected synthetic decode projection study; no model, SDK, or socket server.

Reuse the seeded prepared wire codecs, correction rendezvous, native GEMM,
stage batch scheduler and shared party pacer. Inference sees only x-r and
Wr-s; the client adds s to W(x-r)+(Wr-s). As in seeded preparation, parties
must not collude. In-process roles are an experimental boundary, not isolation.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import math
import secrets
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.correction_rendezvous import CorrectionRendezvous
from pllm.runtime.masked_runtime import StageBatchScheduler
from pllm.runtime.native import MaskedGEMM
from pllm.runtime.native_wan import CHUNK_BYTES, READ_CHUNK_BYTES, SharedPacer
from pllm.runtime.preparation_protocol import (
    CorrectionPush,
    PreparationRequest,
    SessionAuthorization,
    SessionAuthorizationAck,
    derive_online_attempt_id,
    expand_output_mask,
    expand_preparation_mask,
    seeded_ring_profile,
)
from pllm.runtime.protocol import ProtocolError
from pllm.runtime.stage_protocol import MaskedStageRequest, MaskedStageResponse


ARMS = ("request_serial", "independent_concurrent", "bounded_dynamic")
ROLES = ("client", "preparation", "inference")
MODEL = "synthetic-feedback"
STAGE = "decode.projection"
PROPAGATION_SECONDS = 0.015
MAX_REQUESTS = 32
MAX_WIDTH = 1024
MAX_TAIL = 10
WORKERS = 4
ROW, REPLY, CANCEL, FINISH, ACK, REJECT = range(6)
FRAME_DOMAIN = b"pllm/probe/continuous/v1\0"


class Rejected(ProtocolError):
    """Session-local refusal; important for keeping failed rows out of a batch."""


def frame(sid, secret, kind, body=b""):
    data = bytes.fromhex(sid) + bytes([kind]) + body
    return hmac.digest(secret, FRAME_DOMAIN + data, "sha256") + data


def authenticate(wire, sid, secret):
    if len(wire) < 49 or wire[32:48] != bytes.fromhex(sid) or not hmac.compare_digest(
        wire[:32], hmac.digest(secret, FRAME_DOMAIN + wire[32:], "sha256")
    ):
        raise Rejected("session frame authentication failed")
    return wire[48], wire[49:]


class Links:
    """Deliver real serialized bodies after pacing; no TCP/IP/TLS overhead."""

    def __init__(self, wan):
        self.pacer = SharedPacer(BENCHMARK_WAN, ROLES) if wan else None
        self.bytes = Counter()
        self.pending = self.peak_pending = 0

    async def send(self, phase, source, destination, body):
        self.bytes[phase, source, destination] += len(body)
        self.pending += len(body)
        self.peak_pending = max(self.peak_pending, self.pending)
        try:
            if self.pacer is not None:
                for offset in range(0, len(body), READ_CHUNK_BYTES):
                    size = min(READ_CHUNK_BYTES, len(body) - offset)
                    await self.pacer.reserve(source, destination, size)
                # Propagation of earlier chunks overlaps serialization of later ones.
                await asyncio.sleep(PROPAGATION_SECONDS)
            return body
        finally:
            self.pending -= len(body)

    def report(self):
        if self.pacer is not None:
            directed = Counter()
            for (_, src, dst), size in self.bytes.items():
                directed[f"{src}->{dst}"] += size
            if directed != self.pacer.links:
                raise RuntimeError("WAN pacing did not account for every body byte")
        phases = {
            phase: {
                "all_link_bytes": sum(size for (p, _, _), size in self.bytes.items() if p == phase),
                "client_bytes": sum(size for (p, a, b), size in self.bytes.items()
                                    if p == phase and "client" in (a, b)),
                "directed_bytes": {f"{a}->{b}": size for (p, a, b), size in self.bytes.items()
                                   if p == phase},
            }
            for phase in ("setup", "online")
        }
        phases["total"] = {key: sum(phase[key] for phase in phases.values())
                           for key in ("all_link_bytes", "client_bytes")}
        return phases


@dataclass(frozen=True, slots=True)
class Arrival:
    index: int
    seconds: float
    tail: int
    cancel_after: int | None


def workload(count, stagger_ms):
    tails = (2, 7, 4, 10, 3, 6)
    return [
        Arrival(i, (i // 4 + (i % 4) / 32) * stagger_ms / 1000,
                tails[i % len(tails)], 1 + i % 2 if i % 5 == 2 else None)
        for i in range(count)
    ]


def project(matrix, rows, profile):
    if profile.wire_bits == 32:
        return matrix.wrap32(rows)
    return matrix.modular(rows, profile.modulus)


def ring(value, profile):
    return np.bitwise_and(value, np.uint32(profile.modulus - 1))


def row_input(rng, width, previous):
    row = rng.integers(-8, 8, (1, width), dtype=np.int8)
    if previous is not None:
        low = np.resize(previous, row.shape) & 15
        row = ((row.astype(np.int16) + low.astype(np.int16)) % 16 - 8).astype(np.int8)
    return row


def oracle(weights, arrivals, seed, modulus):
    """Exact signed int64 dot products; |dot| <= width*64, no native GEMM."""
    reference = weights.astype(np.int64).T
    results = []
    for item in arrivals:
        rng = np.random.default_rng([seed, item.index])
        previous = None
        rows = []
        for _ in range(item.cancel_after or item.tail):
            value = row_input(rng, weights.shape[1], previous)
            previous = (value.astype(np.int64) @ reference % modulus).astype(np.uint32)
            rows.append(previous)
        results.append(np.concatenate(rows))
    return results


@dataclass(slots=True)
class Peer:
    secret: bytes
    reservation: frozenset[str]
    used: int = 0


@dataclass(slots=True)
class Job:
    request: MaskedStageRequest
    peer: Peer
    enqueued: float


class Inference:
    def __init__(self, matrix, arm, batch, wait_ms, max_requests, profile):
        self.matrix, self.profile = matrix, profile
        self.weight_digest = hashlib.sha256(matrix.weight_view().tobytes()).hexdigest()
        self.limit = max_requests
        self.peers: dict[str, Peer] = {}
        self.jobs: dict[str, Job] = {}
        self.inventory = CorrectionRendezvous(
            timeout=20, capacity=max_requests * (MAX_TAIL + 1), session_capacity=max_requests,
            max_bytes=max_requests * ((MAX_TAIL + 1) * matrix.shape[0] * 4 + 1024),
        )
        self.scheduler = (StageBatchScheduler(self, max_batch_size=batch, max_wait_ms=wait_ms,
                                              adaptive_wait=False)
                          if arm == "bounded_dynamic" else None)
        self.slots = asyncio.Semaphore(WORKERS)
        self.batch_sizes = []
        self.queue_seconds = []
        self.reserved = self.burned_unused = self.rejections = 0
        self.peak_jobs = self.active_launches = self.peak_launches = 0

    def preload(self, secret, expected, authorization_wire, correction_wire):
        push = CorrectionPush.unpack(correction_wire, max_rows=MAX_TAIL + 1,
                                     max_tensor_elements=(MAX_TAIL + 1) * MAX_WIDTH)
        sid = expected.session_id
        if (sid in self.peers or len(self.peers) >= self.limit or push.session_id != sid
                or push.model != MODEL or push.stage_id != STAGE or push.rows != expected.rows
                or push.body_fingerprint != self.weight_digest or push.weight_digest != self.weight_digest
                or (push.out_features, push.in_features) != self.matrix.shape or push.profile != self.profile
                or (push.weight_bits, push.activation_bits) != (8, 8)):
            raise Rejected("setup scope exhausted or substituted")
        reservation = frozenset(derive_online_attempt_id(push, i) for i in range(push.rows))
        self.inventory.register_session(expected)
        try:
            self.inventory.authorize_session(SessionAuthorization.unpack(authorization_wire),
                                             len(authorization_wire))
            self.inventory.preload_bulk(push, len(correction_wire))
        except BaseException:
            self.inventory.terminal(sid)
            raise
        self.peers[sid] = Peer(secret, reservation)
        self.reserved += len(reservation)
        return SessionAuthorizationAck(sid).pack()

    def retire(self, sid):
        peer = self.peers.pop(sid)
        before = self.inventory.stats()
        self.inventory.burn_reserved(sid, peer.reservation)
        after = self.inventory.stats()
        unused = len(peer.reservation) - peer.used
        if before["entries"] - after["entries"] != unused or after["burned"] - before["burned"] != unused:
            raise RuntimeError("reserved suffix was not burned")
        self.burned_unused += unused
        self.inventory.terminal(sid)

    async def receive(self, wire):
        """Authenticate and check reservation before sharing any kernel inputs."""
        sid = wire[32:48].hex()
        peer = self.peers.get(sid)
        if peer is None:
            self.rejections += 1
            return None  # Retired or unknown; no credentials with which to reply.
        try:
            if len(wire) > 49 + 1024 + 4 * self.matrix.shape[1]:
                raise Rejected("online frame exceeds bound")
            kind, body = authenticate(wire, sid, peer.secret)
            if kind in (CANCEL, FINISH) and body == b"":
                self.retire(sid)
                return frame(sid, peer.secret, ACK)
            if kind != ROW or sid in self.jobs:
                raise Rejected("invalid frame or request already pending")
            request = MaskedStageRequest.unpack(body, max_rows=1, max_tensor_elements=self.matrix.shape[1])
            if request.session_id != sid or request.correlation_id not in peer.reservation:
                raise Rejected("row is not reserved for the authenticated session")
            profile = self.profile
            if (request.model != MODEL or request.stage_id != STAGE
                    or request.body_fingerprint != self.weight_digest or request.weight_digest != self.weight_digest
                    or request.masked_input.size != self.matrix.shape[1]
                    or request.out_features != self.matrix.shape[0]
                    or (request.weight_bits, request.activation_bits) != (8, 8)
                    or (request.ring, request.modulus, request.wire_bits, request.signed_output_bound)
                    != (profile.ring, profile.modulus, profile.wire_bits, profile.signed_output_bound)):
                raise Rejected("row projection commitment mismatch")
        except ProtocolError:
            self.rejections += 1
            return frame(sid, peer.secret, REJECT)

        self.jobs[sid] = Job(request, peer, asyncio.get_running_loop().time())
        self.peak_jobs = max(self.peak_jobs, len(self.jobs))
        try:
            if self.scheduler is not None:
                return await self.scheduler.submit(bytes.fromhex(sid))
            async with self.slots:
                return (await self.execute([bytes.fromhex(sid)]))[0]
        finally:
            del self.jobs[sid]

    async def execute(self, payloads):
        """StageBatchScheduler executor. Validate/consume each row independently."""
        accepted = []
        results = [None] * len(payloads)
        now = asyncio.get_running_loop().time()
        for index, token in enumerate(payloads):
            sid = token.hex()
            job = self.jobs[sid]
            if self.peers.get(sid) is not job.peer:
                continue  # Cancelled before dispatch.
            request = job.request
            try:
                correction, = self.inventory.consume_preloaded_batch(request, (request.correlation_id,))
            except ProtocolError:
                self.rejections += 1
                results[index] = frame(sid, job.peer.secret, REJECT)
                continue
            job.peer.used += 1
            self.queue_seconds.append(now - job.enqueued)
            accepted.append((index, sid, job, correction))
        if not accepted:
            return results

        rows = np.stack([job.request.masked_input.reshape(-1) for _, _, job, _ in accepted])
        self.batch_sizes.append(len(accepted))
        self.active_launches += 1
        self.peak_launches = max(self.peak_launches, self.active_launches)
        try:
            outputs = await asyncio.to_thread(project, self.matrix, rows, self.profile)
        finally:
            self.active_launches -= 1
        for (index, sid, job, correction), output in zip(accepted, outputs, strict=True):
            if self.peers.get(sid) is job.peer:
                masked = ring(np.add(output, correction.correction, dtype=np.uint32), self.profile)
                response = MaskedStageResponse(job.request.correlation_id, masked, self.profile.modulus,
                                               self.profile.wire_bits, stage_id=STAGE, ring=self.profile.ring)
                results[index] = frame(sid, job.peer.secret, REPLY, response.pack())
        return results

    async def close(self):
        if self.scheduler is not None:
            await self.scheduler.close()
        self.inventory.close()
        self.peers.clear()


@dataclass(slots=True)
class Client:
    root: PreparationRequest
    secret: bytes
    inputs: np.ndarray
    outputs: np.ndarray
    attempts: tuple[str, ...]

    def row(self, index, value):
        root = self.root
        masked = ring(np.subtract(value.astype(np.uint32), self.inputs[index], dtype=np.uint32), root.profile)
        return MaskedStageRequest(
            root.model, root.stage_id, self.attempts[index], masked, 1.0,
            root.modulus, root.wire_bits, root.ring, root.body_fingerprint, root.weight_digest,
            root.weight_bits, root.activation_bits, root.session_id, root.out_features,
            root.signed_output_bound,
        )

    def encode(self, request):
        return frame(self.root.session_id, self.secret, ROW, request.pack())

    def decode(self, index, wire):
        kind, body = authenticate(wire, self.root.session_id, self.secret)
        if kind != REPLY:
            raise Rejected("expected online projection reply")
        result = MaskedStageResponse.unpack(body)
        root = self.root
        if (result.correlation_id, result.stage_id, result.ring, result.modulus,
            result.wire_bits, result.masked_output.shape) != (
            self.attempts[index], root.stage_id, root.ring, root.modulus,
            root.wire_bits, (1, root.out_features),
        ):
            raise Rejected("reply attribution or projection layout mismatch")
        return ring(np.add(result.masked_output, self.outputs[index], dtype=np.uint32), root.profile)


async def prepare(item, matrix, inference, links, slots):
    sid, attempt = secrets.token_hex(16), secrets.token_hex(16)
    seed, secret = secrets.token_bytes(32), secrets.token_bytes(32)
    out_features, in_features = matrix.shape
    weights_digest, profile = inference.weight_digest, inference.profile
    rows = item.tail + 1  # One unused row even on normal early completion.
    root = PreparationRequest(attempt, sid, MODEL, weights_digest, STAGE, weights_digest, rows,
                              in_features, out_features, 8, 8, profile.signed_output_bound,
                              profile.ring, profile.modulus, profile.wire_bits, seed)
    authorization = SessionAuthorization(sid, MODEL, weights_digest, weights_digest, 8, 8,
                                         rows, rows, (STAGE,))
    seed_body = await links.send("setup", "client", "preparation", root.pack())
    prep_root = PreparationRequest.unpack(seed_body, context=root.context, max_rows=MAX_TAIL + 1,
                                          max_tensor_elements=(MAX_TAIL + 1) * MAX_WIDTH)
    del seed_body
    async with slots:
        transformed = await asyncio.to_thread(project, matrix, expand_preparation_mask(prep_root), profile)
    correction = ring(np.subtract(transformed, expand_output_mask(prep_root), dtype=np.uint32), profile)
    push = CorrectionPush(
        attempt, sid, MODEL, weights_digest, STAGE, weights_digest, rows, in_features, out_features,
        8, 8, profile.signed_output_bound, profile.ring, profile.modulus, profile.wire_bits, correction,
    )
    # Fixture credential provisioning is out of band. Wire messages still carry
    # authorization, seed, correction, and READY bytes across their actual edges.
    auth_wire, correction_wire = await asyncio.gather(
        links.send("setup", "preparation", "inference", authorization.pack()),
        links.send("setup", "preparation", "inference", push.pack()),
    )
    ready = inference.preload(secret, authorization, auth_wire, correction_wire)
    ack = await links.send("setup", "inference", "client", ready)
    if SessionAuthorizationAck.unpack(ack).session_id != sid:
        raise RuntimeError("prepared READY attribution mismatch")
    return Client(replace(root, seed=b""), secret, expand_preparation_mask(root),
                  expand_output_mask(root), tuple(derive_online_attempt_id(root, i) for i in range(rows)))


async def call(inference, links, wire):
    delivered = await links.send("online", "client", "inference", wire)
    response = await inference.receive(delivered)
    if response is not None:
        response = await links.send("online", "inference", "client", response)
    return response


async def run_request(item, client, inference, links, seed, cohort_start, first_request_gate):
    loop = asyncio.get_running_loop()
    arrival = cohort_start + item.seconds
    await asyncio.sleep(max(0, arrival - loop.time()))
    rng = np.random.default_rng([seed, item.index])
    local_rows = []
    sid = client.root.session_id
    async with first_request_gate:
        previous = None
        for index in range(item.cancel_after or item.tail):
            request = client.row(index, row_input(rng, client.root.in_features, previous))
            response = await call(inference, links, client.encode(request))
            if response is None:
                raise RuntimeError("missing online projection reply")
            previous = client.decode(index, response)
            local_rows.append(previous)
        last_row = loop.time() - arrival
        kind = CANCEL if item.cancel_after is not None else FINISH
        ack = await call(inference, links, frame(sid, client.secret, kind))
        if ack is None or authenticate(ack, sid, client.secret) != (ACK, b""):
            raise RuntimeError("request did not retire")
    return np.concatenate(local_rows), last_row, loop.time() - arrival


def quantiles(values):
    return {f"p{q}_ms": float(np.percentile(values, q)) * 1000 for q in (50, 95, 99)}


async def cohort(arm, wan, weights, arrivals, expected, seed, batch, wait_ms):
    loop = asyncio.get_running_loop()
    started = loop.time()
    kernel = MaskedGEMM(threads=1)
    if not kernel.native or kernel.backend != "rust":
        raise RuntimeError("installed native Rust GEMM required")
    matrix = kernel.compile(weights)
    profile = seeded_ring_profile(weights.shape[1] * 8 * 8)
    inference = Inference(matrix, arm, batch, wait_ms, len(arrivals), profile)
    links = Links(wan)
    prep_slots = asyncio.Semaphore(WORKERS)
    try:
        async with asyncio.TaskGroup() as setup:
            tasks = [setup.create_task(prepare(item, matrix, inference, links, prep_slots)) for item in arrivals]
        clients = [task.result() for task in tasks]
        inventory_peak = inference.inventory.stats()
        if inventory_peak["entries"] != inference.reserved:
            raise RuntimeError("missing committed rows before online arrivals")

        gate = asyncio.Semaphore(1 if arm == "request_serial" else len(arrivals))
        online = loop.time()
        async with asyncio.TaskGroup() as requests:
            tasks = [requests.create_task(run_request(item, client, inference, links, seed, online, gate))
                     for item, client in zip(arrivals, clients, strict=True)]
        outputs = [task.result() for task in tasks]
        end = loop.time()
        for (actual, _, _), reference in zip(outputs, expected, strict=True):
            np.testing.assert_array_equal(actual, reference)
        terminal = inference.inventory.stats()
        rows = sum(len(actual) for actual, _, _ in outputs)
        if (any(terminal[key] for key in ("entries", "bytes", "sessions", "failures"))
                or inference.jobs or inference.peers or terminal["consumed"] != rows
                or inference.burned_unused + rows != inference.reserved):
            raise RuntimeError("cohort did not retire exactly its reservation")
        cancelled = sum(item.cancel_after is not None for item in arrivals)
        completed = len(arrivals) - cancelled
        completed_acks = [ack for item, (_, _, ack) in zip(arrivals, outputs, strict=True)
                          if item.cancel_after is None]
        return {
            "arm": arm,
            "link": "simulated_wan" if wan else "local",
            "matrix_bytes": matrix.weight_bytes,
            "ring": profile.to_dict(),
            "completed": completed,
            "cancelled": cancelled,
            "exact_parity_requests": len(outputs),
            "setup_seconds": online - started,
            "online_seconds": end - online,
            "setup_plus_online_seconds": end - started,
            "completed_per_second_online": completed / (end - online),
            "completed_per_second_with_setup": completed / (end - started),
            "verified_rows_per_second_online": rows / (end - online),
            "verified_rows_per_second_with_setup": rows / (end - started),
            "latency_last_row": quantiles([last for item, (_, last, _) in zip(arrivals, outputs, strict=True)
                                          if item.cancel_after is None]),
            "latency_terminal_ack": quantiles(completed_acks),
            "latency_terminal_ack_with_shared_setup": quantiles([online - started + ack for ack in completed_acks]),
            "cancel_latency_to_ack": quantiles([ack for item, (_, _, ack) in zip(arrivals, outputs, strict=True)
                                               if item.cancel_after is not None]) if cancelled else None,
            "inference_queue_wait": quantiles(inference.queue_seconds),
            "kernel_launches": {"setup": len(arrivals), "online": len(inference.batch_sizes)},
            "online_batch_histogram": dict(sorted(Counter(inference.batch_sizes).items())),
            "online_peak_launches_in_flight": inference.peak_launches,
            "rows": {"reserved": inference.reserved, "consumed": rows,
                     "burned_unused": inference.burned_unused},
            "live_state": {
                "session_limit": inference.limit, "peak_reserved_sessions": inventory_peak["sessions"],
                "row_limit": inference.inventory.capacity, "peak_preloaded_rows": inventory_peak["entries"],
                "inventory_wire_byte_limit": inference.inventory.max_bytes,
                "peak_preloaded_wire_bytes": inventory_peak["bytes"],
                "peak_pending_inference_rows": inference.peak_jobs,
                "peak_link_body_bytes_in_flight": links.peak_pending,
                "client_mask_payload_bytes": sum(c.inputs.nbytes + c.outputs.nbytes for c in clients),
                "client_parity_capture_bytes": sum(a.nbytes for a, _, _ in outputs),
            },
            "traffic": links.report(),
        }
    finally:
        await inference.close()


async def benchmark(args):
    weights = np.random.default_rng(args.seed).integers(-8, 8, (args.outputs, args.inputs), dtype=np.int8)
    arrivals = workload(args.requests, args.stagger_ms)
    profile = seeded_ring_profile(args.inputs * 64)
    expected = oracle(weights, arrivals, args.seed, profile.modulus)
    runs = []
    for label in ("local", "wan") if args.link == "both" else (args.link,):
        for repeat in range(args.repeats):
            # Rotate order to limit systematic warmup/host drift bias.
            for arm in ARMS[repeat % len(ARMS):] + ARMS[:repeat % len(ARMS)]:
                run = await cohort(arm, label == "wan", weights, arrivals, expected,
                                   args.seed, args.batch, args.wait_ms)
                runs.append({"repeat": repeat + 1, **run})
    return {
        "configuration": vars(args),
        "scope": {
            "execution": "native exact masked decode projections with synthetic per-request feedback",
            "setup": "matrix compile, authorization, seeded preparation, correction push, reserved READY; no refill",
            "online": "cohort-relative staggered arrivals through authenticated terminal ACK, including wait",
            "network": "in-process serialized body delivery; shared token bucket at source upload and destination download",
            "wan": {"upload_mbps_per_party": BENCHMARK_WAN.upload_mbps,
                    "download_mbps_per_party": BENCHMARK_WAN.download_mbps,
                    "rtt_ms": PROPAGATION_SECONDS * 2000, "party_roles": ROLES,
                    "shared_burst_bytes_per_direction": CHUNK_BYTES, "read_chunk_bytes": READ_CHUNK_BYTES},
            "compute_lanes": {"request_serial": 1, "independent_concurrent": WORKERS, "bounded_dynamic": 1},
            "exclusions": ["SDK/HTTP/WebSocket/TCP/TLS and credential provisioning", "weight distribution",
                           "other model operators, tokenizer and KV cache", "oracle cost and host RSS"],
        },
        "arrivals": [{"index": a.index, "offset_ms": a.seconds * 1000, "tail": a.tail,
                      "cancel_after": a.cancel_after} for a in arrivals],
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=int, default=512)
    parser.add_argument("--outputs", type=int, default=512)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--wait-ms", type=float, default=1)
    parser.add_argument("--stagger-ms", type=float, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--link", choices=["local", "wan", "both"], default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (not 1 <= args.inputs <= MAX_WIDTH or not 1 <= args.outputs <= MAX_WIDTH
            or not 3 <= args.requests <= MAX_REQUESTS or not 2 <= args.batch <= args.requests
            or not 1 <= args.repeats <= 20 or not 0 <= args.seed < 2**32
            or not all(math.isfinite(x) and 0 <= x <= 100 for x in (args.stagger_ms, args.wait_ms))):
        parser.error("geometry, seed, repeat or time budget out of bounds")
    report = asyncio.run(benchmark(args))
    text = json.dumps(report, indent=2, default=str) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
