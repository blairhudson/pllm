"""Offline wide refill over two streams sharing the dealer's upload link."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import dataclass
from threading import Event
from time import perf_counter

from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_adaptive import ADAPTIVE_BODY_LIMIT
from pllm.runtime.shared_compact_prep import CompactPrepFormat, ReadyPrepBytes, _Layout, _record, _record_cursor
from pllm.runtime.shared_cycle_wide import (
    _DENSE_PACKED, _SEEDED_PACKED, _decode_wide_body, _encode_seeded_wide_bodies, _encode_wide_body,
)
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_mpc import ExactSessionAdmission, ExactSessionSlot, SharedMPCError
from pllm.runtime.shared_wide import WidePreprocessingInventory

from .wan import _check_native_sample
from .wan_exchange import PacedPeerSocket, paced_tcp_pairs

_ROLES = ("party-0", "party-1")
_MAX_STEPS = 4096  # prepare_wide_steps admission limit
_TCP_FRAME_BYTES = 4
_EMPTY_FOOTPRINT = ReadyPrepBytes(0, 0, 0)


@dataclass(frozen=True, slots=True)
class _Frame:
    step: int
    layout: _Layout
    slots: tuple[ExactSessionSlot, ...]
    capacity: int
    budget: int
    encoding: CompactPrepFormat
    record: bytes
    stock: ExactSessionAdmission | None = None


class _DealerStream:
    """Encode already issued material without retaining a second dense packet."""

    def __init__(self, publish, stopped, lookups, *, seeded=False):
        self.publish = publish
        self.stopped = stopped
        self.lookups = lookups
        self.seeded = seeded
        self.admission = None
        self.step = self.slots = self.triples = self.body_bytes = 0

    def _emit(self, inventories, slots, triples, budget, *, final_bodies=None):
        if self.stopped.is_set():
            raise SharedMPCError("streamed refill was cancelled")
        admission = self.admission
        final = final_bodies is not None
        binding = hashlib.sha256(
            b"pllm/shared-cycle-wide-stream/v1\0" + bytes.fromhex(admission.schedule_digest)
            + admission.session_id.encode() + self.step.to_bytes(4, "little") + bytes((final,)),
        ).digest()
        layout = _Layout(admission, triples, binding)
        compact = _encode_seeded_wide_bodies(inventories, layout, slots) if self.seeded and not final else None
        if compact is None:
            encoding = _DENSE_PACKED
            bodies = final_bodies if final else tuple(
                _encode_wide_body(inventory, slots, triples, consume=False)[0] for inventory in inventories
            )
            logical_bytes = len(bodies[0])
            if logical_bytes != len(bodies[1]):
                raise SharedMPCError("streamed wide parties encoded unequal bodies")
        else:
            encoding = _SEEDED_PACKED
            bodies, logical_bytes = compact
            if any(len(body) > logical_bytes for body in bodies):
                raise SharedMPCError("seeded wide wire body exceeds its logical material size")
        self.body_bytes += logical_bytes
        maximum = admission.per_party_material_body_bytes + (self.lookups.body_bytes if self.lookups else 0)
        if not self.body_bytes <= maximum <= ADAPTIVE_BODY_LIMIT or (final and self.body_bytes != maximum):
            raise SharedMPCError("streamed wide body differs from admission")
        self.publish(tuple(
            _Frame(
                self.step, layout, slots, inventory.capacity, budget, encoding,
                _record(layout, inventory.party, encoding, body),
                inventory.exact_admission if final else None,
            )
            for inventory, body in zip(inventories, bodies, strict=True)
        ))

    def on_step(self, index, admission, inventories, slots, budget):
        if self.stopped.is_set():
            raise SharedMPCError("streamed refill was cancelled")
        if index != self.step or index >= _MAX_STEPS or self.admission not in (None, admission):
            raise SharedMPCError("streamed wide step differs from admission")
        self.admission = admission
        admitted_slots = admission.slots[self.slots:self.slots + len(slots)]
        if tuple(s.operation_id for s in admitted_slots) != tuple(s.operation_id for s in slots):
            raise SharedMPCError("streamed wide slots differ from admission")
        left, right = inventories
        names = tuple(left._triples)[self.triples:]
        if names != tuple(right._triples)[self.triples:]:
            raise SharedMPCError("streamed wide parties have unequal triple schedules")
        triples = tuple((name, left._triples[name].shape) for name in names)
        if any(right._triples[name].shape != shape for name, shape in triples):
            raise SharedMPCError("streamed wide parties have unequal triple shapes")
        self._emit(inventories, admitted_slots, triples, budget)
        self.slots += len(slots)
        self.triples += len(triples)
        self.step += 1

    def finish(self, issued):
        if self.stopped.is_set():
            raise SharedMPCError("streamed refill was cancelled")
        admission = issued.admission
        if (self.admission != admission or self.slots != len(admission.slots)
                or self.step != len(issued.steps)
                or any(len(holder._triples) != self.triples for holder in issued.inventories)):
            raise SharedMPCError("streamed wide material is incomplete")
        bodies = self.lookups.encode(admission) if self.lookups else (bytearray(), bytearray())
        self._emit(issued.inventories, (), (), issued.dealer.opened_element_budget, final_bodies=bodies)


class _HolderStream:
    """Expand one recipient's frames; keep inventory private through the final barrier."""

    def __init__(self, party, lookups):
        self.party = party
        self.lookups = lookups
        self.inventory = None
        self.footprint = _EMPTY_FOOTPRINT
        self.discarded = self.step = 0
        self.expansion_seconds = 0.0

    def accept(self, frame, received):
        began = perf_counter()
        if frame.step != self.step or not hmac.compare_digest(received, frame.record):
            raise SharedMPCError("streamed preparation delivery changed or reordered a record")
        layout = frame.layout
        cursor = _record_cursor(received, layout, self.party, frame.encoding)
        if self.inventory is None:
            self.inventory = WidePreprocessingInventory(layout.admission, self.party, capacity=frame.capacity)
        elif self.inventory.wide_admission != layout.admission:
            raise SharedMPCError("streamed preparation record belongs to another admission")
        current = self.footprint
        if frame.stock is None:
            added, discarded = _decode_wide_body(
                cursor, self.inventory, frame.slots, layout.triples, frame.budget,
                seeded_layout=layout if frame.encoding.seeded else None,
            )
            self.discarded += discarded
            self.footprint = ReadyPrepBytes(
                current.array_bytes + added.array_bytes,
                current.point_key_body_bytes + added.point_key_body_bytes,
                current.comparison_table_bytes + added.comparison_table_bytes,
            )
        else:
            if current.array_bytes + current.point_key_body_bytes + self.discarded != (
                layout.admission.per_party_material_body_bytes
            ):
                raise SharedMPCError("streamed wide record differs from admitted material ledger")
            self.inventory._bind_wide(frame.stock)
            if self.lookups:
                self.lookups.expand(cursor, self.inventory)
                self.footprint = ReadyPrepBytes(
                    current.array_bytes + self.lookups.body_bytes - self.lookups.key_bytes,
                    current.point_key_body_bytes + self.lookups.key_bytes,
                    current.comparison_table_bytes,
                )
        if cursor.remaining:
            raise SharedMPCError("unexpected trailing streamed wide preparation material")
        self.step += 1
        self.expansion_seconds += perf_counter() - began

    def cancel(self):
        if self.inventory is not None:
            self.inventory.cancel()


async def stream_wide_refill(link, issue, *, lookups=None, native_threads=0, seeded=False):
    """Issue, transfer and expand concurrently inside an idle stock refill.

    ``issue(on_delivery_step)`` must call the wide dealer with its delivery
    hook and return ``(issued, steps)``. No holder inventory leaves this helper
    before both exact byte transfers, material and WAN accounting have passed.
    ``seeded=True`` opts trusted local dealer frames into seeded share
    delivery while charging the full expanded logical material as before.
    """
    if type(seeded) is not bool:
        raise SharedMPCError("seeded wide refill flag must be Boolean")
    began = perf_counter()
    loop = asyncio.get_running_loop()
    stopped = Event()
    holders = tuple(_HolderStream(party, lookups) for party in range(2))
    send_queues = tuple(asyncio.Queue() for _ in holders)
    receive_queues = tuple(asyncio.Queue() for _ in holders)
    ready_at = None

    def enqueue(frames):
        nonlocal ready_at
        # Queues share immutable bytes, with a whole-session bound enforced by
        # _emit before any frame is queued (body cap + one envelope per step).
        if not stopped.is_set():
            if ready_at is None:
                ready_at = perf_counter() - began
            for queue, receive, frame in zip(send_queues, receive_queues, frames, strict=True):
                queue.put_nowait(frame)
                receive.put_nowait(frame)

    dealer = _DealerStream(lambda frames: loop.call_soon_threadsafe(enqueue, frames), stopped, lookups, seeded=seeded)

    def issue_frames():
        started = perf_counter()
        issued, steps = issue(dealer.on_step)
        try:
            dealer.finish(issued)
            return issued.admission, steps, perf_counter() - started
        finally:
            for inventory in issued.inventories:
                inventory.cancel()

    async def send(socket, queue):
        while True:
            frame = await queue.get()
            await socket.send(frame.record)
            if frame.stock is not None:
                return socket.uploaded_bytes

    async def receive(socket, queue, holder, role):
        transfers = []
        while True:
            frame = await queue.get()
            encoded = len(frame.record)
            record = await socket.recv(encoded)
            arrived = perf_counter() - began
            holder.accept(frame, record)
            transfers.append(dict(
                step=frame.step, final=frame.stock is not None, encoded_bytes=encoded,
                tcp_stream_bytes=encoded + _TCP_FRAME_BYTES, arrived_seconds=arrived,
            ))
            if seeded:
                transfers[-1]["encoding"] = "seeded" if frame.encoding.seeded else "dense"
            if frame.stock is not None:
                return dict(
                    destination=role, encoded_bytes=sum(item["encoded_bytes"] for item in transfers),
                    tcp_stream_bytes=sum(item["tcp_stream_bytes"] for item in transfers),
                    seconds=arrived, steps=transfers,
                )

    complete = False
    try:
        async with paced_tcp_pairs(_ROLES, link) as (pairs, network):
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="wide-refill-dealer") as pool:
                try:
                    context = copy_context()

                    async def produce():
                        return await loop.run_in_executor(pool, context.run, issue_frames)

                    native = native_point_preparation(threads=native_threads) if native_threads else nullcontext()
                    async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                        producer = group.create_task(produce())
                        senders, receivers = [], []
                        with native:
                            for party, role in enumerate(_ROLES):
                                sender, receiver = map(PacedPeerSocket, pairs["anchor", role])
                                senders.append(group.create_task(send(sender, send_queues[party])))
                                receivers.append(group.create_task(receive(
                                    receiver, receive_queues[party], holders[party], role,
                                )))
                finally:
                    stopped.set()
            admission, steps, issue_seconds = producer.result()
            transfers = [task.result() for task in receivers]
            if ready_at is None:
                raise SharedMPCError("streamed delivery completed without a frame")
            if any(task.result() != row["tcp_stream_bytes"] for task, row in zip(senders, transfers, strict=True)):
                raise SharedMPCError("streamed TCP framing differs from encoded records")
            sample = network.snapshot()
            _check_native_sample(sample, BENCHMARK_WAN, {role: role for role in ("anchor", *_ROLES)},
                                 link_digest=link.digest)
            expected = {f"anchor->{row['destination']}": row["tcp_stream_bytes"] for row in transfers}
            if sample["directed_stream_bytes"] != expected:
                raise SharedMPCError("streamed dealer TCP meter disagrees with both recipients")
        delivery = dict(
            seconds=max(row["seconds"] for row in transfers) - ready_at, first_frame_ready_seconds=ready_at,
            dealer_role="anchor", transfers=transfers, wan=sample, mode="streamed",
        )
        if seeded:
            delivery["encoding"] = "seeded"
        result = (
            admission, tuple(holder.inventory for holder in holders), steps, issue_seconds, delivery,
            tuple(holder.footprint for holder in holders), tuple(holder.expansion_seconds for holder in holders),
        )
        complete = True
        return result
    finally:
        if not complete:
            for holder in holders:
                holder.cancel()
