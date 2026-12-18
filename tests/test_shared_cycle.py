import asyncio
import hashlib

import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_cycle_probe as probe
from pllm.metrics.shared_sustained_probe import sustained_fixture, sustained_oracle
from pllm.runtime.shared_compact_prep import CompactPreparationDealer, CompactPrepFormat
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import SessionStatus

_GRAPH = hashlib.sha256(b"cycle tests").hexdigest()


class _Row:
    def __init__(self):
        self.cancelled = 0

    def cancel(self):
        self.cancelled += 1


@pytest.mark.asyncio
async def test_stock_blocks_refill_during_active_response_and_burns_on_cancellation():
    stock = SharedCycleStock()
    row = _Row()
    response_started = asyncio.Event()
    fills = 0

    async def fill():
        nonlocal fills
        fills += 1
        assert stock.phase is CyclePhase.REFILLING
        return row, fills

    async def execute(material):
        assert material is row
        assert stock.phase is CyclePhase.ACTIVE
        response_started.set()
        await asyncio.Future()

    assert await stock.refill(fill) == 1
    task = asyncio.create_task(stock.respond(execute))
    await response_started.wait()
    with pytest.raises(SharedMPCError, match="empty idle"):
        await stock.refill(fill)
    with pytest.raises(SharedMPCError, match="ready slot"):
        await stock.respond(execute)
    assert fills == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert row.cancelled == 1
    assert stock.phase is CyclePhase.EMPTY
    row = _Row()
    assert await stock.refill(fill) == 2
    stock.close()
    stock.close()
    assert row.cancelled == 1
    assert stock.phase is CyclePhase.CLOSED


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["altered", "cancelled"])
async def test_delivery_can_never_make_a_failed_packet_ready(fault):
    slots, _ = exact_probe_schedule([("slot", (1,), 4)], "fss")
    dealer = CompactPreparationDealer(_GRAPH, slots, {})
    packet, other = dealer.issue(CompactPrepFormat(seeded=True, packed_controls=True))
    other.cancel()
    session_id = dealer.admission.session_id

    async def exchange(payload):
        assert packet.retained_body_bytes == 0
        if fault == "cancelled":
            packet.cancel()
            return payload
        return payload[:-1] + bytes([payload[-1] ^ 1])

    with pytest.raises(SharedMPCError, match="changed|cancelled"):
        await packet.deliver(session_id, 0, exchange)
    assert packet.retained_body_bytes == 0
    with pytest.raises(SharedMPCError, match="unavailable"):
        await packet.deliver(session_id, 0, exchange)
    with pytest.raises(SharedMPCError, match="unavailable"):
        packet.prepare_offline()


def _fixture(decisions):
    plan, prompt = sustained_fixture(decisions=decisions, score_method="zero_square")
    stages = []
    for floors, core in plan.schedule():
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))
    return plan, prompt, stages


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["budgeted", "compact"])
async def test_refill_burns_both_records_when_second_delivery_fails(monkeypatch, method):
    plan, prompt, stages = _fixture(2)
    link = LinkConditions(latency_ms=0.5)
    stock = SharedCycleStock()
    issued_packets = []

    async def deliver(_link, session_id, packets):
        issued_packets.extend(packets)

        async def intact(payload):
            return payload

        async def truncated(payload):
            return payload[:-1]

        await packets[0].deliver(session_id, 0, intact)
        await packets[1].deliver(session_id, 1, truncated)

    monkeypatch.setattr(probe, "_deliver_packets", deliver)
    with pytest.raises(SharedMPCError, match="changed"):
        await stock.refill(lambda: probe._prepare_row(link, plan, prompt, _GRAPH, stages, method, 0))
    assert stock.phase is CyclePhase.EMPTY
    assert [packet.retained_body_bytes for packet in issued_packets] == [0, 0]
    for packet in issued_packets:
        with pytest.raises(SharedMPCError, match="not READY"):
            packet.take_inventory()


@pytest.mark.asyncio
async def test_mid_response_failure_burns_remaining_material_and_closes_peer(monkeypatch):
    plan, prompt, stages = _fixture(4)
    expected = sustained_oracle(plan, prompt)
    link = LinkConditions(latency_ms=0.5)
    stock = SharedCycleStock()
    await stock.refill(lambda: probe._prepare_row(link, plan, prompt, _GRAPH, stages, "hybrid_tree", 0))
    run = probe.NetworkSustainedFeedback.run
    failed = []
    rows = []

    async def fail_second_step(self, prompt_share):
        if self.position == 2:
            assert self.party.preprocessing.remaining > 0
            failed.append(self)
            raise SharedMPCError("injected failure after first commit")
        return await run(self, prompt_share)

    async def respond(prepared):
        rows.append(prepared)
        await probe._execute_row(link, plan, expected, prepared)

    monkeypatch.setattr(probe.NetworkSustainedFeedback, "run", fail_second_step)
    with pytest.RaisesGroup(SharedMPCError, SharedMPCError):
        await stock.respond(respond)
    assert len(failed) == 2
    for runner in failed:
        assert runner.party.preprocessing.remaining == 0
        assert runner.party.peer.state.status is SessionStatus.ABORTED
        assert runner.party.peer.socket.sock.fileno() == -1
        with pytest.raises(SharedMPCError, match="inactive"):
            runner.cache_tensors()
    assert stock.phase is CyclePhase.EMPTY
    with pytest.raises(SharedMPCError, match="consumed"):
        await respond(rows[0])


@pytest.mark.asyncio
async def test_repeated_replenishment_moves_real_dealer_and_peer_bytes_with_exact_parity():
    report = await probe.run_shared_cycle_probe(cycles=2, native_threads=0, rtt_ms=1)
    budgeted, hybrid = report["arms"]
    sessions = set()
    for arm in (budgeted, hybrid):
        assert arm["status"] == "measured"
        assert arm["committed_tokens"] == 4
        assert arm["peer_step_seconds"] < arm["pre_stocked_wall_seconds"] < arm["full_wall_seconds"]
        assert arm["full_wall_seconds"] < arm["cold_wall_seconds"]
        fill = arm["initial"]
        for cycle in arm["cycles"]:
            assert cycle["executed_session_id"] == fill["session_id"]
            assert cycle["stock_after_response"] == "empty"
            assert cycle["stock_after_refill"] == "ready"
            assert cycle["execution"]["depleted_entries_by_party"] == [0, 0]
            assert cycle["execution"]["peers_closed"]
            fill = cycle["replacement"]
        assert fill["session_id"] == arm["retired_replacement_session_id"]
        for fill in (arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"])):
            sessions.add(fill["session_id"])
            delivery = fill["dealer_delivery"]
            upload = delivery["wan"]["parties"]["anchor"]["upload"]
            assert upload["bytes_per_second"] == 5_000_000
            assert upload["admitted_bytes"] == sum(
                transfer["tcp_stream_bytes"] for transfer in delivery["transfers"]
            )
            assert all(t["tcp_stream_bytes"] == t["encoded_bytes"] + 4 for t in delivery["transfers"])
    assert len(sessions) == 6
    for wide, stock in zip(budgeted["cycles"], hybrid["cycles"], strict=True):
        left, = wide["execution"]["steps"]
        right, = stock["execution"]["steps"]
        assert left["tokens"] == right["tokens"] == [0, 1]
        assert left["kv_sha256_by_decision"] == right["kv_sha256_by_decision"]
        assert left["direct_floors"] > 0
        assert left["dependent_duplex_rounds"] < right["dependent_duplex_rounds"]


@pytest.mark.asyncio
async def test_compact_dealer_refill_preserves_prefixes_and_charges_all_key_types():
    report = await probe.run_shared_cycle_probe(
        cycles=2, native_threads=0, rtt_ms=1, methods=("compact", "budgeted"), reuse_attention=True,
    )
    compact, control = report["arms"]
    assert report["reuse_attention"]
    assert compact["status"] == control["status"] == "measured"
    fill = compact["initial"]
    sessions = {fill["session_id"]}
    for cycle, baseline in zip(compact["cycles"], control["cycles"], strict=True):
        assert cycle["executed_session_id"] == fill["session_id"]
        assert cycle["execution"]["depleted_entries_by_party"] == [0, 0]
        step, = cycle["execution"]["steps"]
        reference, = baseline["execution"]["steps"]
        assert step["tokens"] == reference["tokens"] == [0, 1]
        assert step["kv_sha256_by_decision"] == reference["kv_sha256_by_decision"]
        assert step["compact_key_bytes_per_party"] > 0
        assert step["packed_point_key_bytes_per_party"] > 0
        assert step["direct_table_bytes_per_party"] > 0
        assert step["material_per_party"]["key_bytes"] == fill["keys_and_direct_tables_per_party"]
        for holder in fill["holders"]:
            assert holder["ready_bytes"] == (
                fill["material_body_bytes_per_party"] - step["packed_point_key_bytes_per_party"]
                + holder["prepared_point_prefix_bytes"]
            )
        fill = cycle["replacement"]
        sessions.add(fill["session_id"])
    assert len(sessions) == 3
    assert fill["session_id"] == compact["retired_replacement_session_id"]
    assert sum(t["tcp_stream_bytes"] for t in fill["dealer_delivery"]["transfers"]) < sum(
        t["tcp_stream_bytes"] for t in control["initial"]["dealer_delivery"]["transfers"]
    )
