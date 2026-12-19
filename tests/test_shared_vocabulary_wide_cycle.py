import hashlib
from dataclasses import replace

import pytest

from pllm.metrics import shared_vocabulary_cycle_probe as probe
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, vocabulary_fixture
from pllm.runtime import shared_wide
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan


@pytest.mark.asyncio
@pytest.mark.parametrize(("fused", "compact", "candidates"), [
    (False, False, 8),
    (True, False, 8),
    (True, True, 16),
])
async def test_single_opening_cycle_preserves_full_prefix_and_replenishes(fused, compact, candidates):
    plan, prompt = vocabulary_fixture(candidates, decisions=3, single_opening=True)
    expected = [token for token, _, _ in _feedback_oracle(plan, prompt)]

    report = await probe.run_shared_vocabulary_cycle_probe(
        candidates=candidates, single_opening=True, fused_decoder=fused, compact_head=compact, rtt_ms=1,
    )

    if compact:
        assert report["retained_candidates"] < candidates
        assert report["padded_candidates"] == candidates
    arm, = report["arms"]
    assert arm["single_opening"] and arm["precompute_embeddings"]
    assert arm["fused_decoder"] is fused
    assert arm["committed_tokens"] == 6
    assert arm["selector_exchanges_by_decision"] == [2 * (candidates.bit_length() - 1)] * 3
    assert arm["peak_continuation_exchanges"] == max(arm["rounds_by_decision"][1:])
    sessions = {arm["initial"]["session_id"], *(cycle["replacement"]["session_id"] for cycle in arm["cycles"])}
    assert len(sessions) == 3

    previous = arm["initial"]
    for cycle in arm["cycles"]:
        result = cycle["execution"]
        assert cycle["executed_session_id"] == previous["session_id"]
        assert cycle["stock_after_response"] == "empty"
        assert cycle["stock_after_refill"] == "ready"
        assert result["peers_closed"] and result["depleted_entries_by_party"] == [0, 0]
        assert [step["token"] for step in result["steps"]] == expected
        assert [step["decoder_exchanges"] for step in result["steps"]] == arm["decoder_exchanges_by_decision"]
        for step in result["steps"]:
            assert step["selector_exchanges"] + step["decoder_exchanges"] == step["dependent_duplex_rounds"]
            assert step["selector_key_bytes_per_party"] + step["decoder_key_bytes_per_party"] == (
                step["material_per_party"]["key_bytes"]
            )
            assert (step["decoder_lookup_key_bytes_per_party"] > 0) is fused
        assert previous["selector_key_bytes_per_party"] + previous["decoder_key_bytes_per_party"] == (
            previous["key_bytes_per_party"]
        )
        assert previous["floor_elements"] == sum(
            step["material_per_party"]["masks"] for step in result["steps"]
        )
        assert previous["key_bytes_per_party"] <= 2 << 20
        assert previous["material_body_bytes_per_party"] <= 8 << 20
        previous = cycle["replacement"]


def test_fused_vocabulary_derives_the_peer_graph_from_typed_lookup_slots():
    plan, _ = vocabulary_fixture(8, decisions=3, single_opening=True)
    plan = fused_vocabulary_plan(plan)
    base = hashlib.sha256(plan.graph().encode()).hexdigest()
    _, lookups = probe._wide_schedule(plan, base)
    assert lookups.graph_digest == plan.graph_fingerprint() != base
    assert all(lookups.stages)


def test_wide_aggregate_cap_refuses_before_correlated_material_is_issued(monkeypatch):
    plan, _ = vocabulary_fixture(512, decisions=16, single_opening=True)
    plan = replace(fused_vocabulary_plan(plan), precompute_embeddings=True)
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    schedule = probe._wide_schedule(plan, digest)

    def unexpected_issue(*_):
        pytest.fail("an over-budget vocabulary schedule reached material issue")

    monkeypatch.setattr(shared_wide, "_issue_step", unexpected_issue)
    with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
        probe._issue_wide_packets(digest, schedule)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["fused_decoder", "compact_head"])
async def test_optimized_cycle_modes_require_single_opening(mode):
    with pytest.raises(ValueError, match="require single opening"):
        await probe.run_shared_vocabulary_cycle_probe(**{mode: True})
