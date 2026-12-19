import hashlib
from dataclasses import replace

import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics import shared_wide_refill
from pllm.metrics.shared_vocabulary_cycle_probe import (
    _prepare_row, _wide_schedule, run_shared_vocabulary_cycle_probe, run_shared_vocabulary_refill_probe,
)
from pllm.metrics.shared_vocabulary_probe import vocabulary_fixture
from pllm.runtime.shared_cycle import CyclePhase, SharedCycleStock
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_arity import mixed_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan


@pytest.mark.asyncio
async def test_refill_comparison_uses_fresh_stock_with_identical_admitted_material():
    plan, prompt = vocabulary_fixture(8, decisions=3, single_opening=True)
    plan = mixed_arity_vocabulary_plan(
        replace(fused_vocabulary_plan(plan), precompute_embeddings=True),
        (2, 4), split_selector_levels=2, packed_split_two_exchange=True,
    )
    report = await run_shared_vocabulary_refill_probe(plan, prompt, repeats=2, native_threads=0)
    fills = [fill for mode in ("dense", "streamed") for fill in report["arms"][mode]]
    assert len({fill["session_id"] for fill in fills}) == len(fills) == 4
    assert {fill["graph_fingerprint"] for fill in fills} == {plan.graph_fingerprint()}
    assert len({(fill["key_bytes_per_party"], fill["material_body_bytes_per_party"],
                 fill["ready_entries_per_party"]) for fill in fills}) == 1
    assert all(fill["dealer_delivery"]["wan"]["enforced"] for fill in fills)
    assert all(fill["dealer_delivery"].get("mode") == "streamed" for fill in fills[2:])
    assert all(fill["dealer_delivery"].get("mode") != "streamed" for fill in fills[:2])


@pytest.mark.asyncio
async def test_streamed_refill_runs_exact_fused_cycles_with_two_exchange_floors():
    report = await run_shared_vocabulary_cycle_probe(
        width=16, candidates=8, single_opening=True, fused_decoder=True, split_selector_levels=2,
        packed_split_two_exchange=True, fold_gates=True, batch_folded_gates=True,
        stream_refill=True, transformed_only=True, rtt_ms=1,
    )
    assert report["parity_verified"]
    arm, = report["arms"]
    fills = [arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"])]
    assert len({fill["session_id"] for fill in fills}) == 3
    for fill in fills:
        delivery = fill["dealer_delivery"]
        assert delivery["mode"] == "streamed"
        assert delivery["wan"]["enforced"]
        directions = delivery["wan"]["directed_stream_bytes"]
        assert set(directions) == {"anchor->party-0", "anchor->party-1"}
        assert sum(directions.values()) == delivery["wan"]["parties"]["anchor"]["upload"]["admitted_bytes"]
        for transfer in delivery["transfers"]:
            assert directions["anchor->" + transfer["destination"]] == transfer["tcp_stream_bytes"]
            assert sum(frame["tcp_stream_bytes"] for frame in transfer["steps"]) == transfer["tcp_stream_bytes"]
            assert [frame["step"] for frame in transfer["steps"]] == [0, 1, 2, 3]
            assert [frame["final"] for frame in transfer["steps"]] == [False, False, False, True]
    for cycle in arm["cycles"]:
        assert cycle["stock_after_response"] == "empty"
        assert cycle["stock_after_refill"] == "ready"
        assert cycle["execution"]["depleted_entries_by_party"] == [0, 0]
        assert cycle["execution"]["peers_closed"]


@pytest.mark.asyncio
async def test_second_holder_final_expansion_failure_burns_both_inventories(monkeypatch):
    plan, prompt = vocabulary_fixture(8, decisions=3, single_opening=True)
    plan = replace(fused_vocabulary_plan(plan), precompute_embeddings=True)
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = digest, *_wide_schedule(plan, digest)
    stock = SharedCycleStock()
    accept = shared_wide_refill._HolderStream.accept
    seen = {}

    def fail_second_final(holder, frame, received):
        if frame.stock is not None and holder.party == 1:
            raise SharedMPCError("injected final expansion failure")
        accept(holder, frame, received)
        seen[holder.party] = holder.inventory

    monkeypatch.setattr(shared_wide_refill._HolderStream, "accept", fail_second_final)
    with pytest.RaisesGroup(pytest.RaisesExc(SharedMPCError, match="injected final expansion failure")):
        await stock.refill(lambda: _prepare_row(
            LinkConditions(latency_ms=0.5), plan, prompt, schedule, 0, stream_refill=True,
        ))
    assert stock.phase is CyclePhase.EMPTY
    assert seen.keys() == {0, 1}
    assert all(inv._cancelled and inv.remaining == 0 for inv in seen.values())

    monkeypatch.setattr(shared_wide_refill._HolderStream, "accept", accept)
    replacement = await stock.refill(lambda: _prepare_row(
        LinkConditions(latency_ms=0.5), plan, prompt, schedule, 0, stream_refill=True,
    ))
    assert replacement["session_id"] not in {inv.session_id for inv in seen.values()}
    assert stock.phase is CyclePhase.READY
    stock.close()
