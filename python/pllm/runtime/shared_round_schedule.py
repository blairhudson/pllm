"""Schedule-bound batching of independent peer openings."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass

import msgpack

from .shared_session import PeerFrame, SessionStatus, SharedPeerConnection, SharedSessionError


@dataclass(frozen=True, slots=True)
class OpeningBatch:
    """Ordered multiplication IDs whose operands are ready at the same barrier."""

    operation_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            type(self.operation_ids) is not tuple
            or not 2 <= len(self.operation_ids) <= 64
            or any(type(name) is not str or not name or len(name.encode()) > 128
                   for name in self.operation_ids)
            or len(set(self.operation_ids)) != len(self.operation_ids)
        ):
            raise SharedSessionError("invalid independent opening batch")


@dataclass(frozen=True, slots=True)
class SharedOpeningSchedule:
    """Additional graph commitment for physical grouping of logical openings."""

    base_graph: str
    batches: tuple[OpeningBatch, ...]

    def __post_init__(self) -> None:
        if (
            type(self.base_graph) is not str
            or len(self.base_graph) != 64
            or any(char not in "0123456789abcdef" for char in self.base_graph)
            or type(self.batches) is not tuple
            or any(not isinstance(batch, OpeningBatch) for batch in self.batches)
            or len(self.members) != sum(len(batch.operation_ids) for batch in self.batches)
        ):
            raise SharedSessionError("invalid peer opening schedule")

    @property
    def members(self) -> frozenset[str]:
        return frozenset(name for batch in self.batches for name in batch.operation_ids)

    @property
    def graph_digest(self) -> str:
        packed = msgpack.packb(
            ("pllm/shared-opening-schedule/v1", self.base_graph,
             tuple(batch.operation_ids for batch in self.batches)),
            use_bin_type=True,
        )
        return hashlib.sha256(packed).hexdigest()


class ScheduledOpeningPeer(SharedPeerConnection):
    """One physical exchange per batch, with unchanged per-opening replay accounting.

    Each child retains its authenticated peer-frame identity and logical
    sequence. The whole batch fits the existing payload cap. Only the SDK
    graph provides dependencies; this transport verifies its committed order.
    """

    def __init__(self, *args, opening_schedule: SharedOpeningSchedule, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (self.state.commitment.graph_fingerprint != opening_schedule.graph_digest
                or len(opening_schedule.members) > self.state.commitment.maximum_operations):
            raise SharedSessionError("independent openings lack a peer-bound graph")
        self._batches = opening_schedule.batches
        self._members = opening_schedule.members
        self._batch_index = 0
        self._round_lock = asyncio.Lock()
        self._duplex_rounds = 0
        self._completed_batches: list[tuple[str, ...]] = []

    @property
    def duplex_rounds(self) -> int:
        return self._duplex_rounds

    @property
    def completed_batches(self) -> tuple[tuple[str, ...], ...]:
        return tuple(self._completed_batches)

    async def exchange(self, kind: str, operation_id: str, payload: bytes) -> bytes:
        try:
            async with self._round_lock:
                result = await super().exchange(kind, operation_id, payload)
                self._duplex_rounds += 1
                return result
        except BaseException as exc:
            self.state.abort(f"scheduled exchange failed: {type(exc).__name__}")
            raise

    def check_single(self, operation_id: str) -> None:
        if operation_id in self._members:
            self.state.abort("scheduled opening was submitted outside its batch")
            raise SharedSessionError("scheduled opening was submitted outside its batch")

    async def send(self, kind: str, operation_id: str, payload: bytes) -> None:
        self.check_single(operation_id)
        await super().send(kind, operation_id, payload)

    async def receive(self, *, kind: str, operation_id: str) -> bytes:
        self.check_single(operation_id)
        return await super().receive(kind=kind, operation_id=operation_id)

    def check_batch(self, operation_ids: tuple[str, ...]) -> None:
        if (self.state.status is not SessionStatus.ACTIVE
                or self._batch_index >= len(self._batches)
                or self._batches[self._batch_index].operation_ids != operation_ids):
            raise SharedSessionError("independent openings differ from committed batch")

    async def exchange_batch(self, openings: tuple[tuple[str, bytes], ...]) -> tuple[bytes, ...]:
        kind = "multiply.open"
        ids = tuple(name for name, _ in openings)
        try:
            async with asyncio.timeout(self.timeout_seconds), self._round_lock:
                self.check_batch(ids)
                if any(len(payload) > self.max_payload_bytes for _, payload in openings):
                    raise SharedSessionError("batched opening exceeds peer payload limit")
                await self.handshake()
                async with self._send_lock, self._receive_lock:
                    if self._inbox:
                        raise SharedSessionError("batched exchange requires an empty peer inbox")
                    body = msgpack.packb(
                        tuple(self.state.outbound(kind, name, payload).pack() for name, payload in openings),
                        use_bin_type=True,
                    )
                    if len(body) > self.max_payload_bytes:
                        raise SharedSessionError("opening batch exceeds peer payload limit")
                    await self.socket.send(body)
                    self.stats.sent_frames += len(ids)
                    self.stats.uploaded_bytes += len(body)
                    raw = await self.socket.recv(self.max_payload_bytes)
                    if type(raw) is not bytes or not 0 < len(raw) <= self.max_payload_bytes:
                        raise SharedSessionError("opening batch has an invalid payload")
                    try:
                        entries = msgpack.unpackb(raw, raw=False, max_array_len=len(ids))
                    except (ValueError, msgpack.UnpackException) as exc:
                        raise SharedSessionError("opening batch is malformed") from exc
                    if (type(entries) is not list or len(entries) != len(ids)
                            or any(type(entry) is not bytes for entry in entries)):
                        raise SharedSessionError("opening batch has unexpected entries")
                    frames = tuple(PeerFrame.unpack(entry, max_payload_bytes=self.max_payload_bytes)
                                   for entry in entries)
                    for name, frame in zip(ids, frames, strict=True):
                        if frame.operation_id != name:
                            raise SharedSessionError("peer opening batch differs from committed order")
                        self.state.accept(frame, expected_kind=kind)
                    self.stats.received_frames += len(frames)
                    self.stats.downloaded_bytes += len(raw)
                self._batch_index += 1
                self._duplex_rounds += 1
                self._completed_batches.append(ids)
                return tuple(frame.payload for frame in frames)
        except BaseException as exc:
            self.state.abort(f"shared opening batch failed: {type(exc).__name__}")
            if isinstance(exc, TimeoutError):
                await self.socket.close()
                raise SharedSessionError("shared opening batch timed out") from exc
            raise

    def require_complete(self) -> None:
        """Verify depletion when maximum_operations is the exact frame count."""
        expected = self.state.commitment.maximum_operations
        if (self.state.status is not SessionStatus.ACTIVE
                or self._batch_index != len(self._batches) or self._inbox
                or self.stats.sent_frames != expected or self.stats.received_frames != expected):
            self.state.abort("incomplete scheduled openings")
            raise SharedSessionError("incomplete scheduled openings")
