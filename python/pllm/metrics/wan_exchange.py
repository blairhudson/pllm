"""Compare equal public payloads at dependency barriers using the SDK TCP pacer."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, dataclass
from math import ceil
import socket
from statistics import median
from time import perf_counter

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from .wan import _check_native_sample
from .wan_timeline import WanTimeline


@dataclass(frozen=True, slots=True)
class WanExchangeProbe:
    """One anchor exchanges public frames with a pool over persistent connections.

    Each barrier waits for every worker. In duplex mode both directions are
    independent at entry; in dependent mode the entire outbound wave must arrive
    before replies start. No private computation or protocol admission is implied.
    """

    barriers: int
    rows: int
    bytes_per_row: int
    workers: int = 1
    distribution: str = "shard"
    mode: str = "duplex"
    rtt_ms: int = 30

    def __post_init__(self):
        integer(self.barriers, "barriers", minimum=1, maximum=1024)
        integer(self.rows, "rows", minimum=1, maximum=256)
        integer(self.bytes_per_row, "bytes_per_row", minimum=1, maximum=1 << 24)
        integer(self.workers, "workers", minimum=1, maximum=16)
        integer(self.rtt_ms, "rtt_ms", minimum=1, maximum=200)
        if self.mode not in ("duplex", "dependent") or self.distribution not in ("shard", "replicate"):
            raise ValueError("unknown exchange mode or distribution")
        if self.distribution == "shard" and self.rows * self.bytes_per_row < self.workers:
            raise ValueError("each worker must receive at least one byte")

    def _waves(self):
        size = self.rows * self.bytes_per_row
        shard, extra = divmod(size, self.workers)
        outbound = tuple(("anchor", f"worker-{i}",
                          size if self.distribution == "replicate" else shard + (i < extra))
                         for i in range(self.workers))
        inbound = tuple((b, a, n) for a, b, n in outbound)
        return (outbound, inbound) if self.mode == "dependent" else (outbound + inbound,)

    def run(self, *, commits: int, targets: tuple[int, ...] = (10, 20), repetitions: int = 0) -> dict:
        """Estimate a pass. Positive repetitions also replay it on paced loopback TCP."""
        integer(commits, "assumed commits", minimum=1, maximum=self.rows)
        integer(repetitions, "repetitions", maximum=10)
        if type(targets) is not tuple or not 1 <= len(targets) <= 32:
            raise ValueError("expected a bounded tuple of target token rates")
        for rate in targets:
            integer(rate, "target tokens/s", minimum=1, maximum=10000)
        link = LinkConditions(latency_ms=self.rtt_ms / 2)
        waves = self._waves()
        timeline = WanTimeline(BENCHMARK_WAN, link)
        parents = ()
        streams = {}
        for wave in waves:
            parents = tuple(timeline.add(parents, size=n, path=(a, b)) for a, b, n in wave)
            streams.update({f"{a}->{b}": self.barriers * n for a, b, n in wave})
        # Barriers admit no overlap; each begins with the same fluid capacities.
        seconds = self.barriers * timeline.elapsed()
        report = {
            "schema": "pllm.wan_exchange.v1",
            "scope": "synthetic transport only; no model, preparation, verification or client traffic",
            "parameters": asdict(self), "conditions": BENCHMARK_WAN.to_spec(),
            "dependent_one_way_waves": self.barriers * len(waves),
            "directed_bytes_per_pass": streams, "all_link_bytes_per_pass": sum(streams.values()),
            "assumed_commits": commits, "fluid_estimate_seconds": seconds,
            "estimated_budgets": [_budget(seconds, commits, rate) for rate in targets],
        }
        if repetitions:
            if (max(n for wave in waves for _, _, n in wave) > 1 << 20
                    or sum(streams.values()) * repetitions > 128 << 20
                    or seconds * repetitions > 30):
                raise ValueError("paced replay exceeds frame, traffic or duration budget")
            samples, snapshot = asyncio.run(_replay(waves, self.barriers, repetitions, link))
            expected = {edge: n * repetitions for edge, n in streams.items()}
            if snapshot["directed_stream_bytes"] != expected:
                raise ValueError("paced stream ledger differs from scheduled frames")
            observed = median(samples)
            report["paced_tcp"] = {
                "pass_seconds": samples, "median_seconds": observed,
                "estimate_minus_median_seconds": seconds - observed,
                "budgets_at_median": [_budget(observed, commits, rate) for rate in targets],
                "wan_measurement": snapshot,
            }
        return report


def _budget(seconds, commits, rate):
    required = seconds * rate
    return {"target_tps": rate, "minimum_commits_for_transport": max(1, ceil(round(required, 12))),
            "remaining_seconds_at_assumed_commits": commits / rate - seconds}


class PacedPeerSocket:
    """Length-delimited binary peer over a borrowed, shaped loopback socket."""

    def __init__(self, sock):
        self.sock = sock
        self.uploaded_bytes = 0

    async def send(self, payload: bytes) -> None:
        frame = len(payload).to_bytes(4, "big") + payload
        await asyncio.get_running_loop().sock_sendall(self.sock, frame)
        self.uploaded_bytes += len(frame)

    async def _read(self, size: int) -> bytes:
        loop = asyncio.get_running_loop()
        body = bytearray()
        while len(body) < size:
            chunk = await loop.sock_recv(self.sock, size - len(body))
            if not chunk:
                raise EOFError("paced peer closed within frame")
            body.extend(chunk)
        return bytes(body)

    async def recv(self, maximum_bytes: int) -> bytes:
        size = int.from_bytes(await self._read(4), "big")
        if not 0 < size <= maximum_bytes:
            raise ValueError("paced peer frame exceeds receive limit")
        return await self._read(size)

    async def close(self) -> None:
        self.sock.close()


@asynccontextmanager
async def paced_tcp_pairs(workers, link):
    """Yield full-duplex SDK-shaped loopback sockets and their shared access meter."""
    from pllm.runtime.native_wan import NativePartyNetwork

    roles = ("anchor", *workers)
    network = NativePartyNetwork(BENCHMARK_WAN, roles, link_conditions=link)
    loop = asyncio.get_running_loop()
    with ExitStack() as stack:
        listeners = []
        for _ in workers:
            listener = stack.enter_context(socket.socket())
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.setblocking(False)
            listeners.append(listener)
        stack.callback(network.close)
        network.start([("anchor", worker, 0, listener.getsockname()[1])
                       for worker, listener in zip(workers, listeners, strict=True)])
        endpoints = {}
        async with asyncio.timeout(60):
            for worker, server, listener in zip(workers, network.servers, listeners, strict=True):
                front = stack.enter_context(socket.socket())
                front.setblocking(False)
                await loop.sock_connect(front, server.sockets[0].getsockname())
                back, _ = await loop.sock_accept(listener)
                stack.enter_context(back)
                for sock in (front, back):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                endpoints["anchor", worker] = front, back
                endpoints[worker, "anchor"] = back, front
        yield endpoints, network


async def _replay(waves, barriers, repetitions, link):
    workers = [b for a, b, _ in waves[0] if a == "anchor"]
    roles = ("anchor", *workers)
    loop = asyncio.get_running_loop()
    async with paced_tcp_pairs(workers, link) as (endpoints, network):
        async with asyncio.timeout(60):
            frames = [[(*endpoints[a, b], bytes([i + 1]) * n)
                       for i, (a, b, n) in enumerate(wave)] for wave in waves]
            samples = []
            for _ in range(repetitions):
                started = perf_counter()
                for _ in range(barriers):
                    for wave in frames:
                        async with asyncio.TaskGroup() as group:
                            for sender, receiver, payload in wave:
                                group.create_task(loop.sock_sendall(sender, payload))
                                group.create_task(_check_frame(loop, receiver, payload))
                samples.append(perf_counter() - started)
        snapshot = network.snapshot()
        _check_native_sample(snapshot, BENCHMARK_WAN, {r: r for r in roles}, link_digest=link.digest)
        return samples, snapshot


async def _check_frame(loop, receiver, payload):
    expected = memoryview(payload)
    while expected:
        data = await loop.sock_recv(receiver, len(expected))
        if not data or data != expected[:len(data)]:
            raise ValueError("paced TCP frame truncated or altered")
        expected = expected[len(data):]
