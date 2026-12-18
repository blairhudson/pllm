"""Local two-party reference measurement for resident KV versus private prefix replay."""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass
from math import prod, sqrt
from uuid import uuid4

import numpy as np

from pllm.runtime.shared_attention import NetworkSharedKVAttention, SharedKVAttentionPlan
from pllm.runtime.shared_mpc import (
    ExactSessionSlot,
    PartyRuntime,
    PublicQuantizedMatrix,
    ReferenceDealer,
    SharedMPCError,
    SharedTensor,
    reconstruct,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import (
    SharedPeerConnection,
    SharedSessionCommitment,
    SharedSessionState,
)

_PREFIX = "layer"
_INPUT_BOUND = 88


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class _LocalSocket:
    """In-process binary transport; counters include the real SDK handshake."""

    def __init__(self, incoming: asyncio.Queue[bytes], outgoing: asyncio.Queue[bytes]) -> None:
        self.incoming = incoming
        self.outgoing = outgoing
        self.uploaded_bytes = 0
        self.closed = False

    async def send(self, payload: bytes) -> None:
        if self.closed:
            raise SharedMPCError("local peer socket is closed")
        await self.outgoing.put(payload)
        self.uploaded_bytes += len(payload)

    async def recv(self, maximum_bytes: int) -> bytes:
        if self.closed:
            raise SharedMPCError("local peer socket is closed")
        payload = await self.incoming.get()
        if len(payload) > maximum_bytes:
            raise SharedMPCError("local peer message exceeds receive limit")
        return payload

    async def close(self) -> None:
        self.closed = True


def _fixture(tokens: int) -> tuple[SharedKVAttentionPlan, np.ndarray]:
    coefficients = np.array([
        [4, 1, -1], [1, -3, 0], [-3, 1, 1], [0, 4, -1],  # Q: two heads
        [3, 0, 2], [1, -4, 0],  # K: one head
        [-2, 1, 3], [2, 3, -1],  # V: one head
    ], dtype=np.int8)
    projection = PublicQuantizedMatrix(coefficients, np.ones(8, dtype=np.int64), 4)
    plan = SharedKVAttentionPlan(projection, 2, 1, 2, 256, 1 << 16, key_tile_size=8)
    hidden = np.random.default_rng(4711).integers(
        -_INPUT_BOUND, _INPUT_BOUND + 1, size=(1, tokens, 3), dtype=np.int64,
    )
    return plan, hidden


def attention_oracle(
    plan: SharedKVAttentionPlan, hidden: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scalar integer oracle over visible positions only, without SDK arithmetic."""
    if plan.kv_heads != 1:
        raise ValueError("scalar probe oracle requires one KV head")
    rows = [
        [
            sum(int(x) * int(w) for x, w in zip(row, weights, strict=True))
            * int(multiplier) // plan.projection.scale
            for weights, multiplier in zip(
                plan.projection.coefficients, plan.projection.row_multipliers, strict=True,
            )
        ]
        for row in hidden[0]
    ]
    heads, width = plan.query_heads, plan.width
    kv_offset = heads * width
    keys = [row[kv_offset:kv_offset + width] for row in rows]
    values = [row[kv_offset + width:] for row in rows]
    output = np.empty((1, heads, len(rows), width), dtype=np.int64)
    uniform = np.empty_like(output)
    scale = plan.scale
    probability_scale = plan.probability_scale
    coefficient = round(scale / sqrt(width))

    def normalized(weights: list[int], prefix: list[list[int]]) -> list[int]:
        denominator = sum(weights)
        inverse = round(probability_scale / len(weights))
        for _ in range(plan.reciprocal_iterations):
            product = denominator * inverse // scale
            inverse = inverse * (2 * probability_scale - product) // probability_scale
        probabilities = [weight * inverse // scale for weight in weights]
        return [
            sum(p * value for p, value in zip(probabilities, column, strict=True)) // probability_scale
            for column in zip(*prefix, strict=True)
        ]

    for pos, row in enumerate(rows):
        visible_values = values[:pos + 1]
        equal_weights = normalized([scale] * (pos + 1), visible_values)
        for head in range(heads):
            query = row[head * width:(head + 1) * width]
            scores = [
                (sum(q * k for q, k in zip(query, key, strict=True)) // scale)
                * coefficient // scale
                for key in keys[:pos + 1]
            ]
            weights = [scale + score + (score * score // scale) // 2 for score in scores]
            output[0, head, pos] = normalized(weights, visible_values)
            uniform[0, head, pos] = equal_weights
    return output, np.array(keys)[None, None], np.array(values)[None, None], uniform


@dataclass(slots=True)
class _PreparedRun:
    parties: tuple[SharedComputeParty, SharedComputeParty]
    sockets: tuple[_LocalSocket, _LocalSocket]
    inputs: tuple[SharedTensor, SharedTensor]
    material: tuple[dict[str, int], ...]
    preparation_seconds: float


def _prepare(
    plan: SharedKVAttentionPlan, hidden: np.ndarray, positions: tuple[tuple[int, int], ...],
) -> _PreparedRun:
    start_time = time.perf_counter()
    session = uuid4().hex
    graph_digest = _digest(repr(positions).encode())
    stages = [
        plan.operations(_PREFIX, batch=hidden.shape[0], query_tokens=stop - start, key_tokens=stop)
        for start, stop in positions
    ]
    masks = tuple(
        ExactSessionSlot(op.operation_id, op.shape, op.shift, "beaver")
        for stage in stages for op in stage if op.shift
    )
    operation_count = sum(max(1, op.shift) for stage in stages for op in stage)
    dealer = ReferenceDealer(session, opened_element_budget=sum(prod(slot.shape) for slot in masks))
    admission = dealer.admit_exact_session(graph_digest, masks)
    inventories = tuple(LocalPreprocessingInventory(session, i, capacity=operation_count) for i in (0, 1))

    def issue_triple(name: str, shape: tuple[int, ...]) -> int:
        shares = dealer.multiplication_triples(shape, name)
        for inventory, share in zip(inventories, shares, strict=True):
            inventory.add_triple(name, share)
        return sum(share.a.nbytes + share.b.nbytes + share.c.nbytes for share in shares)

    material = []
    exact_body = 0
    for stage in stages:
        counts = dict(projection_bytes=0, attention_bytes=0, mask_elements=0, triple_elements=0, slots_per_party=0)
        for op in stage:
            elements = prod(op.shape)
            counts["slots_per_party"] += max(1, op.shift)
            if op.shift:
                shares = dealer.exact_truncation_masks(op.shape, op.operation_id, bits=op.shift)
                size = 0
                for inventory, share in zip(inventories, shares, strict=True):
                    inventory.add_exact_truncation(op.operation_id, share)
                    size += share.value.nbytes + share.shifted.nbytes + share.low_bit_shares.nbytes + share.sign_bit_share.nbytes
                counts["mask_elements"] += elements
                for bit in range(1, op.shift):
                    size += issue_triple(f"{op.operation_id}.carry.{bit}", op.shape)
                    counts["triple_elements"] += elements
                exact_body += size
            else:
                size = issue_triple(op.operation_id, op.shape)
                counts["triple_elements"] += elements
            group = "projection_bytes" if op.operation_id.endswith(".qkv.truncate") else "attention_bytes"
            counts[group] += size
        material.append(counts)
    if exact_body != 2 * admission.per_party_material_body_bytes:
        raise SharedMPCError("issued exact material bytes differ from admission")

    incoming = (asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1))
    sockets = (_LocalSocket(incoming[0], incoming[1]), _LocalSocket(incoming[1], incoming[0]))
    commitment = SharedSessionCommitment(
        session, "generated-shared-kv",
        _digest(plan.projection.coefficients.tobytes() + plan.projection.row_multipliers.tobytes()),
        graph_digest,
        _digest(repr((plan.scale, plan.probability_scale, plan.projection.scale)).encode()),
        (_digest(b"party 0"), _digest(b"party 1")),
        operation_count, admission.schedule_digest,
    )
    parties = []
    for i, inventory in enumerate(inventories):
        inventory.bind_exact_admission(admission)
        peer = SharedPeerConnection(
            SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=1 << 20,
            authenticated_peer_fingerprint=commitment.party_fingerprints[1 - i], timeout_seconds=5,
        )
        parties.append(SharedComputeParty(
            PartyRuntime(session, i), peer, inventory,
            max_opening_elements=max(prod(op.shape) for stage in stages for op in stage),
            truncation="exact",
        ))
    preparation_seconds = time.perf_counter() - start_time
    return _PreparedRun(
        (parties[0], parties[1]), sockets, dealer.split(hidden, "hidden", scale=plan.scale),
        tuple(material), preparation_seconds,
    )


def _slice(tensor: SharedTensor, start: int, stop: int) -> SharedTensor:
    return SharedTensor(
        tensor.session_id, f"hidden.{start}.{stop}", tensor.party,
        np.ascontiguousarray(tensor.values[:, start:stop, :]), tensor.scale,
    )


def _runners(session: _PreparedRun, plan: SharedKVAttentionPlan, tokens: int):
    return tuple(
        NetworkSharedKVAttention(party, plan, prefix=_PREFIX, maximum_tokens=tokens)
        for party in session.parties
    )


async def _run_arm(plan, hidden, clear, *, prefill: int, resident: bool) -> dict:
    tokens = hidden.shape[1]
    stops = range(prefill, tokens + 1)
    positions = tuple((stop - 1 if resident and stop > prefill else 0, stop) for stop in stops)
    prepared = _prepare(plan, hidden, positions)
    runners = _runners(prepared, plan, tokens)
    expected, clear_key, clear_value, _ = clear
    prior_cache = None
    steps = []
    try:
        start_time = time.perf_counter()
        async with asyncio.TaskGroup() as group:
            for party in prepared.parties:
                group.create_task(party.peer.handshake())
        handshake_seconds = time.perf_counter() - start_time
        handshake_bytes = [socket.uploaded_bytes for socket in prepared.sockets]
        for (start, stop), issued in zip(positions, prepared.material, strict=True):
            if not resident and steps:
                runners = _runners(prepared, plan, tokens)
            before = [
                (p.peer.stats.sent_frames, p.peer.stats.uploaded_bytes, p.runtime.stats.opened_elements,
                 p.preprocessing.remaining)
                for p in prepared.parties
            ]
            old_rows = [runner.projected_rows for runner in runners]
            start_time = time.perf_counter()
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(runner.run(_slice(tensor, start, stop), position=start, hidden_bound=_INPUT_BOUND))
                    for runner, tensor in zip(runners, prepared.inputs, strict=True)
                ]
            seconds = time.perf_counter() - start_time
            output = reconstruct(*(task.result() for task in tasks)).view(np.int64)
            np.testing.assert_array_equal(output, expected[:, :, start:stop])
            cache = tuple(runner.cache_tensors() for runner in runners)
            for shares, reference in zip(zip(*cache, strict=True), (clear_key, clear_value), strict=True):
                np.testing.assert_array_equal(reconstruct(*shares).view(np.int64), reference[:, :, :stop])
            if resident and prior_cache is not None:
                for old_pair, new_pair in zip(prior_cache, cache, strict=True):
                    for old, new in zip(old_pair, new_pair, strict=True):
                        np.testing.assert_array_equal(old.values, new.values[:, :, :start])
            prior_cache = cache if resident else None
            frames, upload, openings, consumed, rows = [], [], [], [], []
            for runner, party, (sent, size, opened, remaining), old in zip(
                runners, prepared.parties, before, old_rows, strict=True,
            ):
                frames.append(party.peer.stats.sent_frames - sent)
                upload.append(party.peer.stats.uploaded_bytes - size)
                openings.append(party.runtime.stats.opened_elements - opened)
                consumed.append(remaining - party.preprocessing.remaining)
                rows.append(runner.projected_rows - old)
            if frames != consumed or consumed != [issued["slots_per_party"]] * 2 or rows != [stop - start] * 2:
                raise SharedMPCError("actual exchanges, material consumption or projected rows differ from plan")
            if openings != [2 * issued["triple_elements"] + issued["mask_elements"]] * 2:
                raise SharedMPCError("actual masked opening volume differs from issued material")
            # Each executed operation sends once in each direction before the next
            # operation starts. Both directions count in bytes, once in rounds.
            visible = output if stop == prefill else output[:, :, -1:]
            steps.append(dict(
                position=start, context=stop, projected_rows_per_party=rows[0],
                query_rows=stop - start, dependent_duplex_rounds=frames[0],
                encoded_peer_bytes_0_to_1=upload[0], encoded_peer_bytes_1_to_0=upload[1],
                opened_words_per_party=openings[0], local_seconds=seconds,
                resident_array_bytes_per_party=sum(tensor.values.nbytes for tensor in cache[0]),
                output_digest=_digest(visible.astype("<i8", copy=False).tobytes()),
                fresh_material=issued,
            ))
        if any(p.preprocessing.remaining for p in prepared.parties):
            raise SharedMPCError("shared attention left issued material unconsumed")
        for i, party in enumerate(prepared.parties):
            if party.peer.stats.downloaded_bytes != prepared.parties[1 - i].peer.stats.uploaded_bytes:
                raise SharedMPCError("encoded peer send and receive totals differ")
            if prepared.sockets[i].uploaded_bytes != handshake_bytes[i] + party.peer.stats.uploaded_bytes:
                raise SharedMPCError("encoded peer socket and session totals differ")
    finally:
        for party in prepared.parties:
            party.preprocessing.cancel()
            await party.peer.close()
    return dict(
        arm="resident" if resident else "prefix_replay", steps=steps,
        local_preparation_seconds=prepared.preparation_seconds,
        local_handshake_seconds=handshake_seconds, handshake_bytes_by_sender=handshake_bytes,
    )


async def run_shared_kv_probe(*, prefill: int, decode: int) -> dict:
    """Measure matched bounded reference arms; return aggregates, never raw shares."""
    if type(prefill) is not int or type(decode) is not int or not 2 <= prefill <= 24 or not 1 <= decode <= 8:
        raise ValueError("local shared KV probe requires 2–24 prefill and 1–8 decode rows")
    plan, hidden = _fixture(prefill + decode)
    clear = attention_oracle(plan, hidden)
    output, _, values, uniform = clear
    decode_output = output[:, :, prefill:]
    if np.array_equal(decode_output, uniform[:, :, prefill:]) or np.array_equal(
        decode_output, np.broadcast_to(values[:, :, prefill:], decode_output.shape),
    ):
        raise SharedMPCError("generated fixture does not distinguish attention from uniform or last-only")
    arms = [
        await _run_arm(plan, hidden, clear, prefill=prefill, resident=resident)
        for resident in (True, False)
    ]
    if [step["output_digest"] for step in arms[0]["steps"]] != [
        step["output_digest"] for step in arms[1]["steps"]
    ]:
        raise SharedMPCError("shared KV reference arms returned different committed outputs")
    return dict(
        protocol="arithmetic-sharing reference: ring64 Beaver products and exact truncation",
        transport="local in-process serialized peer frames; no WAN shaping",
        prefill_rows=prefill, incremental_rows=decode, arms=arms,
        checks=dict(integer_oracle=True, causal_kv_state=True, resident_prefix_shares_unchanged=True,
                    distinguishes_uniform_and_last_only=True, issued_material_consumed=True),
    )
