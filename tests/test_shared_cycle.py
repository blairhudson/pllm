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
from pllm.runtime.shared_score_fusion import ScoreFloorFusion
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


def _fixture(decisions, *, fused=False):
    plan, prompt = sustained_fixture(
        decisions=decisions, score_method="fusion" if fused else "zero_square",
        reciprocal_method="indexed" if fused else "lookup",
    )
    if fused:
        plan = probe.reuse_prefix_attention(plan)
    stages = []
    lookup_stages = []
    for floors, core in plan.schedule(lookup_stages=lookup_stages):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))
    return plan, prompt, stages, lookup_stages


def test_fused_lookup_admission_checks_parent_operations_and_typed_schedule():
    plan, _, stages, lookup_stages = _fixture(2, fused=True)
    with pytest.raises(SharedMPCError, match="typed lookup"):
        plan.schedule()
    stages[0][1][lookup_stages[0][0].operation_id] = (1,)
    with pytest.raises(SharedMPCError, match="colliding"):
        probe.CycleLookups.bind(_GRAPH, lookup_stages, stages)


def test_packed_score_conversion_reserves_a_frame_but_not_a_second_mask():
    score = ScoreFloorFusion("score", (1, 1, 1, 3), 16, 8, 32, encoding="packed_point")
    stages = [((), {}, {})]
    lookups = probe.CycleLookups.bind(_GRAPH, [(score,)], stages)
    demand = probe._cycle_demand(stages, lookups.stages)
    geometry = probe.GlobalFloorSchedule.from_wide_steps([((), {})], lookups=lookups)
    assert geometry.stages[0].fixed_exchanges == 2
    assert demand["unbatched_min_exchanges_by_step"] == [2]
    assert demand["lookup_conversion_bits"] == 6
    assert demand["floor_elements"] == 3
    stages[0][1]["score.bit"] = (1,)
    with pytest.raises(SharedMPCError, match="colliding"):
        probe.CycleLookups.bind(_GRAPH, [(score,)], stages)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["budgeted", "compact", "adaptive", "fused"])
async def test_refill_burns_both_records_when_second_delivery_fails(monkeypatch, method):
    plan, prompt, stages, lookup_stages = _fixture(2, fused=method == "fused")
    lookups = probe.CycleLookups.bind(_GRAPH, lookup_stages, stages) if any(lookup_stages) else None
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
        await stock.refill(lambda: probe._prepare_row(link, plan, prompt, _GRAPH, stages, method, 0, lookups))
    assert stock.phase is CyclePhase.EMPTY
    assert [packet.retained_body_bytes for packet in issued_packets] == [0, 0]
    for packet in issued_packets:
        with pytest.raises(SharedMPCError, match="not READY"):
            packet.take_inventory()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["hybrid_tree", "fused"])
async def test_mid_response_failure_burns_remaining_material_and_closes_peer(monkeypatch, method):
    plan, prompt, stages, lookup_stages = _fixture(4, fused=method == "fused")
    lookups = probe.CycleLookups.bind(_GRAPH, lookup_stages, stages) if any(lookup_stages) else None
    expected = sustained_oracle(*sustained_fixture(decisions=4, score_method="zero_square"))
    link = LinkConditions(latency_ms=0.5)
    stock = SharedCycleStock()
    await stock.refill(lambda: probe._prepare_row(link, plan, prompt, _GRAPH, stages, method, 0, lookups))
    run = probe.NetworkSustainedFeedback.run
    failed = []
    rows = []

    async def fail_second_step(self, prompt_share):
        if self.position == 2:
            assert self.party.preprocessing.remaining > 0
            if lookups:
                assert self.party.preprocessing.indexed.remaining > 0
                assert self.party.preprocessing.fusion.remaining > 0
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
        if lookups:
            assert runner.party.preprocessing.indexed.remaining == 0
            assert runner.party.preprocessing.fusion.remaining == 0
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
        cycles=2, native_threads=0, rtt_ms=1, methods=("compact", "budgeted", "adaptive"), reuse_attention=True,
    )
    compact, control, adaptive = report["arms"]
    assert report["reuse_attention"]
    assert compact["status"] == control["status"] == adaptive["status"] == "measured"
    fill = compact["initial"]
    sessions = {fill["session_id"]}
    for cycle, baseline, tuned in zip(compact["cycles"], control["cycles"], adaptive["cycles"], strict=True):
        assert cycle["executed_session_id"] == fill["session_id"]
        assert cycle["execution"]["depleted_entries_by_party"] == [0, 0]
        step, = cycle["execution"]["steps"]
        reference, = baseline["execution"]["steps"]
        selected, = tuned["execution"]["steps"]
        assert step["tokens"] == reference["tokens"] == selected["tokens"] == [0, 1]
        assert step["kv_sha256_by_decision"] == reference["kv_sha256_by_decision"] == selected["kv_sha256_by_decision"]
        assert selected["dependent_duplex_rounds"] < step["dependent_duplex_rounds"]
        assert tuned["execution"]["depleted_entries_by_party"] == [0, 0]
        assert tuned["replacement"]["keys_and_direct_tables_per_party"] <= 2 << 20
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


@pytest.mark.asyncio
async def test_over_cap_lookup_schedule_reports_demand_before_issuance(monkeypatch):
    async def unexpected(*args, **kwargs):
        pytest.fail("over-cap response reached issuance")

    monkeypatch.setattr(probe, "_prepare_row", unexpected)
    report = await probe.run_shared_cycle_probe(
        decisions=48, cycles=2, native_threads=0, methods=("indexed", "fused"), reuse_attention=True,
    )
    indexed, fused = report["arms"]
    assert indexed["status"] == fused["status"] == "preparation_refused"
    demand = fused["demand"]
    assert indexed["demand"]["floor_elements"] > demand["floor_elements"] == 28_272
    assert demand["floor_element_limit"] == 16_384
    assert demand["lookup_key_bytes_per_party"] == 2_599_456 > demand["key_limit_per_party"]
    assert demand["unbatched_min_exchanges_by_step"] == [56] * 24
    combined = await probe.run_shared_cycle_probe(
        decisions=48, cycles=2, native_threads=0, methods=("global_wide_fused",),
        reuse_attention=True, compact_lookups=True, fuse_norm_tail=True,
    )
    arm, = combined["arms"]
    assert arm["status"] == "preparation_refused"
    assert arm["demand"]["floor_elements"] == 24_292 > demand["floor_element_limit"]
    assert arm["demand"]["lookup_key_bytes_per_party"] == 1_221_750 < demand["key_limit_per_party"]
    assert "opening budget" in arm["error"]


@pytest.mark.asyncio
async def test_delivered_lookup_records_match_oracle_and_charge_each_consumed_step():
    report = await probe.run_shared_cycle_probe(
        decisions=4, cycles=2, native_threads=0, rtt_ms=1,
        methods=("indexed", "fused", "compact_fused", "wide_fused", "global_fused", "global_wide_fused"),
        reuse_attention=True,
    )
    reference = None
    for arm in report["arms"]:
        assert arm["status"] == "measured"
        fill = arm["initial"]
        assert arm["demand"]["floor_elements"] == fill["floor_elements"]
        for cycle in arm["cycles"]:
            assert cycle["executed_session_id"] == fill["session_id"]
            assert cycle["execution"]["depleted_entries_by_party"] == [0, 0]
            steps = cycle["execution"]["steps"]
            prefixes = [(step["tokens"], step["kv_sha256_by_decision"]) for step in steps]
            if reference is None:
                reference = prefixes
            assert prefixes == reference
            assert all(step["lookup_key_bytes_per_party"] > 0 for step in steps)
            assert sum(s["lookup_key_bytes_per_party"] for s in steps) == arm["demand"]["lookup_key_bytes_per_party"]
            for field, total in (("masks", "floor_elements"), ("key_bytes", "keys_and_direct_tables_per_party"),
                                 ("body_bytes", "material_body_bytes_per_party")):
                assert sum(s["material_per_party"][field] for s in steps) == fill[total]
            fill = cycle["replacement"]
    by_method = {arm["method"]: arm["cycles"][0]["execution"]["steps"] for arm in report["arms"]}
    for baseline, single in (("fused", "wide_fused"), ("global_fused", "global_wide_fused")):
        for split, wide in zip(by_method[baseline], by_method[single], strict=True):
            # Two 16-bit floors per pair; each replaces three exchanges with one.
            assert split["dependent_duplex_rounds"] - wide["dependent_duplex_rounds"] == 4
            assert wide["material_per_party"]["carry_triples"] < split["material_per_party"]["carry_triples"]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["boolean_feedback", "boolean_selectors"])
async def test_boolean_score_cycle_requires_indexed_probability_before_preparation(encoding):
    with pytest.raises(ValueError, match="require indexed probability"):
        await probe.run_shared_cycle_probe(
            methods=("global_wide_floor_pack",), reuse_attention=True, compact_lookups=True,
            score_encoding=encoding,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "options", "rounds"), [
    ("global_wide_fused", {}, (56, 56)),
    ("global_wide_floor_pack", dict(
        precompute_embeddings=True, aggregate_equal_scores=True,
        norm_lookup="square_inverse_interval", gate_fusion="interval",
    ), (50, 44)),
    ("global_wide_floor_pack", dict(
        precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=True,
        norm_lookup="square_inverse_interval", gate_fusion="projection_vector",
        indexed_probability=True, score_encoding="packed_feedback",
    ), (48, 43)),
    ("global_wide_floor_pack", dict(
        precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=True,
        norm_lookup="square_inverse_interval", gate_fusion="projection_vector",
        indexed_probability=True, score_encoding="boolean_feedback",
    ), (48, 47)),
    ("global_floor_target", dict(
        precompute_embeddings=True, aggregate_equal_scores=True, prune_certified_qk=True,
        norm_lookup="square_inverse_interval", gate_fusion="projection_vector",
        indexed_probability=True, score_encoding="packed_feedback", compact_qkv=True,
    ), (48, 48)),
])
async def test_compact_global_cycle_accounts_for_prompt_and_feedback_after_delivery(method, options, rounds):
    report = await probe.run_shared_cycle_probe(
        decisions=4, cycles=2, native_threads=0, rtt_ms=1, methods=(method,),
        reuse_attention=True, compact_lookups=True, fuse_norm_tail=True, **options,
    )
    arm, = report["arms"]
    assert arm["status"] == "measured"
    assert (arm["prompt_step_exchanges"], arm["peak_feedback_step_exchanges"]) == rounds
    assert arm["peak_step_exchanges"] == max(rounds)
    if method == "global_floor_target":
        assert arm["peak_step_exchanges"] <= arm["demand"]["step_exchange_target"] == 48
        assert arm["demand"]["floor_elements"] == 717
    assert arm["peak_key_bytes_per_party"] <= arm["demand"]["global_key_target_per_party"] == 1_600_000
    fill = arm["initial"]
    for cycle in arm["cycles"]:
        execution = cycle["execution"]
        assert execution["peers_closed"] and execution["depleted_entries_by_party"] == [0, 0]
        steps = execution["steps"]
        assert [s["tokens"] for s in steps] == [[0, 1], [0, 1]]
        assert tuple(s["dependent_duplex_rounds"] for s in steps) == rounds
        if options.get("score_encoding") in ("packed_feedback", "boolean_feedback"):
            prompt, feedback = steps
            for field in ("lookup_conversion_bits", "lookup_boolean_opening_bits"):
                assert prompt[field] == 0
                assert feedback[field] == arm["demand"][field]
            if options["score_encoding"] == "packed_feedback":
                assert feedback["lookup_conversion_bits"] == 132
                assert feedback["lookup_boolean_opening_bits"] == 0
            else:
                assert feedback["lookup_conversion_bits"] > 0
                assert feedback["lookup_boolean_opening_bits"] > 0
        assert sum(s["lookup_key_bytes_per_party"] for s in steps) == arm["demand"]["lookup_key_bytes_per_party"]
        assert sum(s["material_per_party"]["key_bytes"] for s in steps) == fill["keys_and_direct_tables_per_party"]
        assert sum(s["material_per_party"]["body_bytes"] for s in steps) == fill["material_body_bytes_per_party"]
        assert sum(s["material_per_party"]["masks"] for s in steps) == arm["demand"]["floor_elements"]
        fill = cycle["replacement"]
    assert fill["session_id"] == arm["retired_replacement_session_id"]
