"""Ordered, bounded exchanges for research conveyor experiments.

The caller owns phase barriers, transport, and material. A fix callback means
the reply is immutable and available to dependent work, not accepted output.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    request_bytes: int
    reply_bytes: int

    @property
    def wire_bytes(self):
        return self.request_bytes + self.reply_bytes


@dataclass
class Credits:
    max_chunks: int
    max_bytes: int
    chunks: int = 0
    bytes: int = 0
    peak_chunks: int = 0
    peak_bytes: int = 0

    def acquire(self, chunk):
        self.chunks += 1
        self.bytes += chunk.wire_bytes
        self.peak_chunks = max(self.peak_chunks, self.chunks)
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def release(self, chunk):
        self.chunks -= 1
        self.bytes -= chunk.wire_bytes


async def settle(*tasks):
    """Join cleanup owners even on repeated cancellation; return a late cancel."""
    done = asyncio.gather(*tasks, return_exceptions=True)
    cancelled = False
    while not done.done():
        try:
            await asyncio.shield(done)
        except asyncio.CancelledError:
            cancelled = True
    return cancelled


async def owned_compute(function, *args):
    """Don't release the attempt while an already-started kernel owns inputs."""
    def run():
        start = perf_counter()
        value = function(*args)
        return value, (start, perf_counter())

    job = asyncio.create_task(asyncio.to_thread(run))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        await settle(job)
        raise


async def exchange(chunks: Sequence[Chunk], credits: Credits, *, ready, prepare, send, receive, fix):
    """One producer and one FIFO receiver; reserve before preparing any bytes.

    Byte credits cover logical request + response frames, including headers.
    Caller separately admits retained transcripts, compute scratch and socket
    buffers. Callbacks get one ordered pass; failure never retries a chunk.
    """
    if credits.chunks or credits.bytes:
        raise ValueError("credits already in use")
    if (credits.max_chunks < 1 or credits.max_bytes < 1
            or any(min(c.request_bytes, c.reply_bytes) < 1
                   or c.wire_bytes > credits.max_bytes for c in chunks)):
        raise ValueError("chunk exceeds conveyor credits")
    pending = asyncio.Queue(maxsize=credits.max_chunks)
    released = asyncio.Event()

    async def produce():
        for chunk in chunks:
            await ready(chunk)
            while (credits.chunks == credits.max_chunks
                   or credits.bytes + chunk.wire_bytes > credits.max_bytes):
                released.clear()
                await released.wait()
            credits.acquire(chunk)
            frame, context = await prepare(chunk)
            if len(frame) != chunk.request_bytes:
                raise ValueError("wrong conveyor request length")
            await send(chunk, frame)
            pending.put_nowait((chunk, context))
            del frame, context

    async def consume():
        for _ in chunks:
            chunk, context = await pending.get()
            frame = await receive(chunk)
            if len(frame) != chunk.reply_bytes:
                raise ValueError("wrong conveyor reply length")
            fix(chunk, context, frame)
            del frame, context
            credits.release(chunk)
            released.set()

    tasks = [asyncio.create_task(produce()), asyncio.create_task(consume())]
    done = asyncio.gather(*tasks)
    try:
        await asyncio.shield(done)
    finally:
        for task in tasks:
            task.cancel()
        cancelled = await settle(*tasks, done)
        while not pending.empty():
            pending.get_nowait()
        credits.chunks = credits.bytes = 0
        if cancelled:
            raise asyncio.CancelledError
