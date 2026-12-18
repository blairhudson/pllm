from dataclasses import replace
from math import prod

import pytest

from pllm.metrics.shared_context_probe import ContextArm, reuse_prefix_attention, run_shared_context_sweep
from pllm.metrics.shared_sustained_probe import sustained_fixture
from pllm.runtime.shared_wide import WidePreprocessingInventory


@pytest.mark.asyncio
async def test_large_whole_responses_quote_demand_and_refuse_before_issuance(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("whole-response refusal must precede inventory creation")

    monkeypatch.setattr(WidePreprocessingInventory, "__init__", forbidden)
    report = await run_shared_context_sweep(
        decisions=(32, 64), arms=(ContextArm("pair"), ContextArm("serial", lookahead=False)),
        rtt_ms=1, native_threads=0,
    )
    assert len(report["arms"]) == 4
    for row in report["arms"]:
        assert row["status"] == "failed"
        assert row["error"] == {
            "phase": "whole_response",
            "type": "SharedMPCError",
            "message": "exact session aggregate opening budget exceeded",
        }
        assert "tokens" not in row and "online_decisions_per_second" not in row and "wan" not in row
        plan, _ = sustained_fixture(
            decisions=row["decisions"], lookahead=row["lookahead"], score_method="zero_square",
        )
        schedule = plan.schedule()
        demand = row["schedule_demand"]
        assert demand["steps"] == len(schedule)
        assert demand["floor_elements"] == sum(prod(shape) for slots, _ in schedule for _, shape, _ in slots)
        assert demand["core_triples_per_party"] == sum(
            prod(shape) for _, products in schedule for shape in products.values()
        )
        for bound in row["public_bounds"]["layers"]:
            assert bound["capacity"] == row["decisions"]
            assert bound["score_square_bound"] < 2 * bound["scale"]


@pytest.mark.asyncio
async def test_context_sweep_measures_transformed_plan_and_preserves_prefixes():
    def retile(plan):
        assert plan.decisions == 4
        layers = tuple(
            replace(layer, attention=replace(layer.attention, key_tile_size=1))
            for layer in plan.feedback.layers
        )
        return replace(plan, feedback=replace(plan.feedback, layers=layers))

    report = await run_shared_context_sweep(
        decisions=(4,), arms=(ContextArm("budgeted"), ContextArm("retiled", "hybrid_tree", transform=retile)),
        rtt_ms=1, native_threads=0,
    )
    base, retiled = report["arms"]
    assert base["status"] == retiled["status"] == "measured"
    assert base["tokens"] == retiled["tokens"] == [0, 1, 0, 1]
    assert len(base["kv_sha256_by_decision"]) == 4
    assert base["kv_sha256_by_decision"] == retiled["kv_sha256_by_decision"]
    assert base["truncation"] == "budgeted"
    assert retiled["truncation"] == "hybrid_tree"
    assert retiled["schedule_demand"]["core_product_slots"] > base["schedule_demand"]["core_product_slots"]
    for row in (base, retiled):
        assert row["schedule_demand"]["floor_elements"] == row["floor_elements"]
        assert row["schedule_demand"]["core_triples_per_party"] == sum(
            step["material_per_party"]["core_triples"] for step in row["steps"]
        )
        assert row["kv_words"] == 32


@pytest.mark.asyncio
async def test_compact_reuse_matches_budgeted_history_with_smaller_schedule():
    control = ContextArm("control")
    combined = ContextArm("combined", "compact", transform=reuse_prefix_attention)
    report = await run_shared_context_sweep(
        decisions=(4,), arms=(control, combined), rtt_ms=1, native_threads=0,
    )
    base, reused = report["arms"]
    assert base["status"] == reused["status"] == "measured"
    assert base["kv_sha256_by_decision"] == reused["kv_sha256_by_decision"]
    assert base["tokens"] == reused["tokens"] == [0, 1, 0, 1]
    assert reused["floor_elements"] < base["floor_elements"]
    assert reused["key_bytes_per_party"] < base["key_bytes_per_party"]
    assert reused["schedule_demand"]["core_triples_per_party"] < base["schedule_demand"]["core_triples_per_party"]


@pytest.mark.asyncio
async def test_plan_refusals_preserved_without_reducing_requested_count():
    def shrink(plan):
        return replace(plan, decisions=plan.decisions - plan.step_width)

    report = await run_shared_context_sweep(
        decisions=(3, 4), arms=(ContextArm("shrink", transform=shrink),), rtt_ms=1, native_threads=0,
    )
    incomplete, changed = report["arms"]
    assert [row["decisions"] for row in report["arms"]] == [3, 4]
    assert incomplete["error"]["phase"] == changed["error"]["phase"] == "plan"
    assert "complete steps" in incomplete["error"]["message"]
    assert "changed the requested shape" in changed["error"]["message"]
    assert all("schedule_demand" not in row for row in report["arms"])
