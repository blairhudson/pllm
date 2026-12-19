from dataclasses import replace

import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import run_shared_vocabulary_cycle_probe
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, _hash_rows
from pllm.runtime import shared_wide
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan


@pytest.mark.asyncio
@pytest.mark.parametrize("transformed_only", [False, True])
async def test_width16_full_head_cycles_verify_against_original(transformed_only):
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=3, candidates=32, single_opening=True)
    expected = [
        (token, _hash_rows([embedding]), _hash_rows(cache), sum(row.size for row in cache))
        for token, embedding, cache in _feedback_oracle(original, prompt)
    ]
    assert len({row[0] for row in expected}) > 1

    def transform(comparison):
        assert comparison.precompute_embeddings and comparison.vocabulary.compressed_moves
        return fused_vocabulary_plan(comparison)

    report = await run_shared_vocabulary_cycle_probe(
        width=16, candidates=32, single_opening=True, compressed_moves=True, transform=transform,
        transformed_only=transformed_only, rtt_ms=1,
    )

    assert report["width"] == 16 and report["parity_verified"]
    arms = report["arms"]
    assert [arm["arm"] for arm in arms] == (["transformed"] if transformed_only else ["baseline", "transformed"])
    transformed = arms[-1]
    assert transformed["precompute_embeddings"] and transformed["compressed_moves"]
    original_graph = original.graph_fingerprint()
    assert transformed["initial"]["graph_fingerprint"] != original_graph
    if not transformed_only:
        baseline = arms[0]
        assert not baseline["precompute_embeddings"] and not baseline["compressed_moves"]
        assert baseline["initial"]["graph_fingerprint"] == original_graph
        assert transformed["peak_continuation_exchanges"] < baseline["peak_continuation_exchanges"]

    sessions = set()
    for arm in arms:
        assert arm["committed_tokens"] == 6
        assert arm["full_tokens_per_second"] == pytest.approx(6 / arm["full_wall_seconds"])
        fills = [arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"])]
        assert arm["retired_replacement_session_id"] == fills[-1]["session_id"]
        for fill in fills:
            assert fill["session_id"] not in sessions
            sessions.add(fill["session_id"])
            assert 0 < fill["key_bytes_per_party"] <= 2 << 20
            assert 0 < fill["material_body_bytes_per_party"] <= 8 << 20
            assert fill["ready_entries_per_party"] > 0
            assert len(fill["dealer_delivery"]["transfers"]) == 2
            wan = fill["dealer_delivery"]["wan"]
            assert wan["enforced"]
            assert all(
                party["upload"]["bytes_per_second"] == 5_000_000
                and party["download"]["bytes_per_second"] == 12_500_000
                for party in wan["parties"].values()
            )
        for cycle, fill in zip(arm["cycles"], fills[:-1], strict=True):
            assert cycle["executed_session_id"] == fill["session_id"]
            assert cycle["stock_after_response"] == "empty" and cycle["stock_after_refill"] == "ready"
            execution = cycle["execution"]
            assert execution["peers_closed"] and execution["depleted_entries_by_party"] == [0, 0]
            steps = execution["steps"]
            assert [(s["token"], s["embedding_sha256"], s["kv_sha256"], s["kv_words"]) for s in steps] == expected
            assert sum(s["inventory_entries"] for s in steps) == fill["ready_entries_per_party"]
            assert all(
                s["selector_exchanges"] + s["decoder_exchanges"] == s["dependent_duplex_rounds"]
                and s["selector_key_bytes_per_party"] + s["decoder_key_bytes_per_party"]
                == s["material_per_party"]["key_bytes"]
                for s in steps
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(("options", "reason"), [
    ({"width": 16}, "requires single opening"),
    ({"width": 16, "single_opening": True, "compact_head": True}, "require a full head"),
    ({"compressed_moves": True}, "require single opening"),
    ({"width": 8}, "width must be 4 or 16"),
])
async def test_cycle_rejects_unsupported_modes(options, reason):
    with pytest.raises(ValueError, match=reason):
        await run_shared_vocabulary_cycle_probe(**options)


@pytest.mark.asyncio
async def test_width16_transform_cannot_change_the_full_head():
    def change_head(plan):
        return replace(plan, head_weight=plan.head_weight[::-1])

    with pytest.raises(ValueError, match="must preserve the full head"):
        await run_shared_vocabulary_cycle_probe(width=16, candidates=8, single_opening=True, transform=change_head)


@pytest.mark.asyncio
async def test_width16_over_budget_cycle_refuses_before_material_issue(monkeypatch):
    def unexpected_issue(*args, **kwargs):
        pytest.fail("over-budget width-16 cycle reached material issue")

    monkeypatch.setattr(shared_wide, "_issue_step", unexpected_issue)
    with pytest.raises(SharedMPCError, match="aggregate opening budget exceeded"):
        await run_shared_vocabulary_cycle_probe(
            width=16, decisions=16, candidates=256, single_opening=True, rtt_ms=1,
        )
