"""Seeded refill with live local streams, no WAN shaping or timing claims."""

import hashlib
import socket
from collections import Counter
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace

import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_layer_probe, shared_wide_refill
from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _execute_row, _prepare_row, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, vocabulary_fixture
from pllm.metrics.wan_exchange import PacedPeerSocket
from pllm.runtime.shared_compact_prep import _DIGEST_BYTES, _HEADER, _SHARE_SEED_BYTES
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

_LINK = LinkConditions(latency_ms=15)


@pytest.fixture
def local_refill(monkeypatch):
    """Use real framed streams and count bytes independently at receivers."""
    incoming = {}

    class MeteredSocket(PacedPeerSocket):
        async def recv(self, maximum_bytes):
            record = await super().recv(maximum_bytes)
            meter, direction = incoming[self.sock]
            meter[direction] += 4 + len(record)
            return record

    @asynccontextmanager
    async def unpaced_pairs(workers, link):
        class Network:
            def snapshot(self):
                return {"enforced": False, "directed_stream_bytes": dict(meter)}

        pairs, meter = {}, Counter()
        with ExitStack() as stack:
            for worker in workers:
                left, right = (stack.enter_context(sock) for sock in socket.socketpair())
                left.setblocking(False)
                right.setblocking(False)
                pairs["anchor", worker] = left, right
                incoming[left] = meter, f"{worker}->anchor"
                incoming[right] = meter, f"anchor->{worker}"
            try:
                yield pairs, Network()
            finally:
                for pair in pairs.values():
                    for sock in pair:
                        del incoming[sock]

    def check_unpaced(sample, *args, **kwargs):
        assert not sample["enforced"]

    for module in shared_wide_refill, shared_layer_probe:
        monkeypatch.setattr(module, "paced_tcp_pairs", unpaced_pairs)
        monkeypatch.setattr(module, "PacedPeerSocket", MeteredSocket)
        monkeypatch.setattr(module, "_check_native_sample", check_unpaced)

    async def fill(stock, plan, prompt, *, seeded):
        digest = hashlib.sha256(plan.graph().encode()).hexdigest()
        schedule = digest, *_wide_schedule(plan, digest)
        return await stock.refill(lambda: _prepare_row(
            _LINK, plan, prompt, schedule, 0, stream_refill=True, seeded_refill=seeded,
        ))

    return fill


@pytest.mark.asyncio
async def test_fast50_seeded_refill_reduces_wire_bytes_and_preserves_exact_response(local_refill):
    baseline, prompt = vocabulary_graph_scale_fixture(width=16, candidates=256, decisions=16, single_opening=True)
    plan = replace(fused_vocabulary_plan(baseline), precompute_embeddings=True)
    plan = interval_vocabulary_plan(width_vocabulary_plan(plan, batch_folded_gates=True))
    plan = mixed_arity_vocabulary_plan(
        plan, (2, 2, 4, 16), split_selector_levels=4, packed_split_two_exchange=True,
    )
    plan = capacity_vocabulary_plan(
        plan, compact_splits=True, indexed_probability=True, norm_tail_sites=("both", "none"),
    )
    expected = tuple(_feedback_oracle(baseline, prompt))
    stock = SharedCycleStock()
    try:
        dense = await local_refill(stock, plan, prompt, seeded=False)
        dense_response = await stock.respond(lambda prepared: _execute_row(_LINK, plan, expected, prepared))
        seeded = await local_refill(stock, plan, prompt, seeded=True)
        seeded_response = await stock.respond(lambda prepared: _execute_row(_LINK, plan, expected, prepared))
        assert stock.phase is CyclePhase.EMPTY
    finally:
        stock.close()
    assert dense["session_id"] != seeded["session_id"]
    for field in ("graph_fingerprint", "material_body_bytes_per_party",
                  "key_bytes_per_party", "floor_elements", "ready_entries_per_party"):
        assert seeded[field] == dense[field]
    assert [step["dependent_duplex_rounds"] for step in seeded_response["steps"]] == [50] * 16
    for field in ("token", "embedding_sha256", "kv_sha256"):
        assert [step[field] for step in seeded_response["steps"]] == [step[field] for step in dense_response["steps"]]
    assert seeded_response["depleted_entries_by_party"] == [0, 0]
    assert seeded_response["peers_closed"]
    dense_meter = dense["dealer_delivery"]["wan"]["directed_stream_bytes"]
    seeded_meter = seeded["dealer_delivery"]["wan"]["directed_stream_bytes"]
    for fill, meter in ((dense, dense_meter), (seeded, seeded_meter)):
        for transfer in fill["dealer_delivery"]["transfers"]:
            direction = "anchor->" + transfer["destination"]
            assert meter[direction] == transfer["tcp_stream_bytes"]
            assert sum(step["tcp_stream_bytes"] for step in transfer["steps"]) == meter[direction]
    assert seeded_meter["anchor->party-0"] < seeded_meter["anchor->party-1"]
    for recipient in seeded["dealer_delivery"]["transfers"]:
        assert [step["encoding"] for step in recipient["steps"]] == ["seeded"] * 16 + ["dense"]
    assert sum(seeded_meter.values()) <= 0.8 * sum(dense_meter.values())


@pytest.mark.asyncio
async def test_seeded_refill_burns_both_holders_on_rechecksummed_tamper(monkeypatch, local_refill):
    plan, prompt = vocabulary_fixture(8, decisions=3, single_opening=True)
    plan = replace(fused_vocabulary_plan(plan), precompute_embeddings=True)
    stock = SharedCycleStock()
    seen, seeds, tampered_sessions = {}, {}, set()
    accept = shared_wide_refill._HolderStream.accept

    def intercept(holder, frame, received):
        if frame.encoding.seeded:
            seed_offset = _HEADER.size
            seeds[frame.layout.admission.session_id, frame.step, holder.party] = received[
                seed_offset:seed_offset + _SHARE_SEED_BYTES
            ]
            if frame.step > 0 and seen.keys() == {0, 1} and not tampered_sessions:
                tampered_sessions.add(frame.layout.admission.session_id)
                corrupt = bytearray(received[:-_DIGEST_BYTES])
                corrupt[seed_offset] ^= 1
                received = bytes(corrupt) + hashlib.sha256(corrupt).digest()
        accept(holder, frame, received)
        seen[holder.party] = holder.inventory

    monkeypatch.setattr(shared_wide_refill._HolderStream, "accept", intercept)
    try:
        with pytest.RaisesGroup(pytest.RaisesExc(SharedMPCError, match="changed or reordered")):
            await local_refill(stock, plan, prompt, seeded=True)
        assert stock.phase is CyclePhase.EMPTY
        assert seen.keys() == {0, 1}
        assert all(inv._cancelled and inv.remaining == 0 for inv in seen.values())
        assert tampered_sessions == {inv.session_id for inv in seen.values()}
        assert len(seeds) >= 3
        assert len(set(seeds.values())) == len(seeds)

        replacement = await local_refill(stock, plan, prompt, seeded=True)
        assert replacement["session_id"] not in tampered_sessions
        assert any(session == replacement["session_id"] for session, _, _ in seeds)
        assert len(set(seeds.values())) == len(seeds)
        assert stock.phase is CyclePhase.READY
    finally:
        stock.close()
