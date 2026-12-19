"""Exercise latency schedules through delivered stock and real peer frames."""

from dataclasses import replace

import pytest

from pllm.deployment.wan import BENCHMARK_WAN
from pllm.metrics import shared_vocabulary_cycle_probe as probe
from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle, _hash_rows
from pllm.runtime import shared_wide
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan
from pllm.runtime.shared_vocabulary_feedback import NetworkVocabularyFeedback
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan

_CYCLE_OPTIONS = dict(
    width=16, single_opening=True, fused_decoder=True, fold_gates=True,
    batch_folded_gates=True, transformed_only=True, packed_split_two_exchange=True,
    cycles=2, rtt_ms=30,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("candidates", "split_levels", "parallel_moves", "stream_refill", "interval_decoder", "selector_exchanges"),
    [(32, 2, False, False, False, 12), (256, 3, True, False, False, 15), (256, 3, True, True, True, 15)],
    ids=["dense", "dense-parallel-moves", "streamed-parallel-interval"],
)
async def test_two_exchange_split_delivered_cycles_match_quote_and_oracle(
    monkeypatch, candidates, split_levels, parallel_moves, stream_refill, interval_decoder, selector_exchanges,
):
    baseline, prompt = vocabulary_graph_scale_fixture(
        width=16, candidates=candidates, decisions=3, single_opening=True,
    )
    head = baseline.head_weight.copy()
    winner, _, _ = next(_feedback_oracle(baseline, prompt))
    tied = winner ^ (1 << split_levels if parallel_moves else 1)
    head[tied] = head[winner]  # Tie in the four-way group on the parallel arm.
    baseline = replace(baseline, head_weight=head)
    expected = [
        (token, _hash_rows([embedding]), _hash_rows(cache), sum(row.size for row in cache))
        for token, embedding, cache in _feedback_oracle(baseline, prompt)
    ]
    assert expected[0][0] == min(winner, tied) and len({row[0] for row in expected}) > 1
    monkeypatch.setattr(probe, "vocabulary_graph_scale_fixture", lambda **_: (baseline, prompt))

    plans = []
    fills = {}
    selector_frames = {}
    response_frames = {}
    prepare_row = probe._prepare_row
    select = PrivateVocabularyPlan.select
    run = NetworkVocabularyFeedback.run

    def capture_plan(plan):
        plans.append(plan)
        return plan

    async def record_fill(*args, **kwargs):
        row, metrics = await prepare_row(*args, **kwargs)
        inventories, _ = row._material
        session = row.commitment.session_id
        assert session not in fills
        assert [(i.session_id, i.party, i.remaining) for i in inventories] == [
            (session, party, metrics["ready_entries_per_party"]) for party in (0, 1)
        ]
        fills[session] = row, inventories
        return row, metrics

    async def record_selector(self, party, logits, operation):
        assert logits.shape == (1, candidates)
        before = party.peer.stats.sent_frames
        result = await select(self, party, logits, operation)
        key = party.runtime.session_id, party.runtime.party, int(operation.rsplit(".", 1)[1]) - 1
        selector_frames[key] = party.peer.stats.sent_frames - before
        return result

    async def record_step(self, prompt=None):
        party = self.party
        key = party.runtime.session_id, party.runtime.party, self.position
        before = party.peer.stats.sent_frames
        remaining = party.preprocessing.remaining
        result = await run(self, prompt)
        response_frames[key] = party.peer.stats.sent_frames - before, remaining - party.preprocessing.remaining
        return result

    monkeypatch.setattr(probe, "_prepare_row", record_fill)
    monkeypatch.setattr(PrivateVocabularyPlan, "select", record_selector)
    monkeypatch.setattr(NetworkVocabularyFeedback, "run", record_step)
    report = await probe.run_shared_vocabulary_cycle_probe(
        **_CYCLE_OPTIONS, candidates=candidates, decisions=3, split_selector_levels=split_levels,
        transform=capture_plan, stream_refill=stream_refill, parallel_winner_moves=parallel_moves,
        interval_decoder=interval_decoder,
    )

    plan, = plans
    quote = quote_vocabulary_graph_scale(plan, continuation_exchange_limit=64)
    legacy_quote = quote_vocabulary_graph_scale(plan, packed_split_two_exchange=False)
    assert quote["status"] == "quoted" and quote["continuation_limit"]["binding"] == []
    assert not quote.get("estimate", False) and legacy_quote["estimate"]
    ledger = quote["allocated"]
    # Ordinary moves use two exchanges per level, plus one per split.
    # Parallel groups replace five binary levels with two three-exchange groups.
    for priced, exchanges in ((ledger, selector_exchanges), (legacy_quote["allocated"], selector_exchanges + split_levels)):
        assert sum(cost["exchanges"] for name, cost in priced["by_operation"].items()
                   if name.startswith("vocabulary.")) == plan.decisions * exchanges
    selector_keys = sum(cost["key_bytes"] for name, cost in ledger["by_operation"].items()
                        if name.startswith("vocabulary."))

    arm, = report["arms"]
    assert report["parity_verified"] and report["rtt_ms"] == 30
    assert report["conditions"] == BENCHMARK_WAN.to_spec()
    assert arm["packed_split_two_exchange"] and arm["precompute_embeddings"]
    assert arm["stream_refill"] is stream_refill
    assert arm["parallel_winner_moves"] is parallel_moves
    assert arm["interval_decoder"] is interval_decoder
    assert arm["selector_key_bytes_per_party"] == selector_keys
    assert arm["decoder_key_bytes_per_party"] == ledger["total"]["key_bytes"] - selector_keys
    assert arm["batched_folded_gate_layers"]
    assert arm["rounds_by_decision"] == ledger["exchanges_by_step"]
    assert arm["selector_exchanges_by_decision"] == [selector_exchanges] * plan.decisions
    assert arm["decoder_exchanges_by_decision"] == [n - selector_exchanges for n in ledger["exchanges_by_step"]]
    if interval_decoder:
        assert arm["decoder_exchanges_by_decision"] == [46, 40, 40]
    assert arm["peak_continuation_exchanges"] == max(ledger["exchanges_by_step"][1:]) <= 64
    cycles = arm["cycles"]
    fill_reports = [arm["initial"], *(cycle["replacement"] for cycle in cycles)]
    sessions = [fill["session_id"] for fill in fill_reports]
    assert sessions == list(fills) and len(sessions) == 3
    assert arm["retired_replacement_session_id"] == sessions[-1]
    for fill in fill_reports:
        row, inventories = fills[fill["session_id"]]
        assert row._material is None and all(i.remaining == 0 for i in inventories)
        assert fill["graph_fingerprint"] == plan.graph_fingerprint() != baseline.graph_fingerprint()
        assert 0 < fill["key_bytes_per_party"] == ledger["total"]["key_bytes"] <= 2 << 20
        assert fill["material_body_bytes_per_party"] == ledger["total"]["body_bytes"]
        assert fill["floor_elements"] == ledger["total"]["floor_elements"]
        delivery = fill["dealer_delivery"]
        assert {t["destination"] for t in delivery["transfers"]} == {"party-0", "party-1"}
        assert delivery["wan"]["enforced"]
        if stream_refill:
            assert delivery["mode"] == "streamed"
            assert all([s["final"] for s in t["steps"]] == [False] * plan.decisions + [True]
                       for t in delivery["transfers"])
        assert sum(t["tcp_stream_bytes"] for t in delivery["transfers"]) == sum(
            delivery["wan"]["directed_stream_bytes"].values()
        )

    for cycle, fill in zip(cycles, fill_reports[:-1], strict=True):
        session = cycle["executed_session_id"]
        assert session == fill["session_id"]
        assert cycle["stock_after_response"] == "empty" and cycle["stock_after_refill"] == "ready"
        execution = cycle["execution"]
        assert execution["peers_closed"] and execution["depleted_entries_by_party"] == [0, 0]
        assert execution["wan"]["enforced"]
        steps = execution["steps"]
        assert [(s["token"], s["embedding_sha256"], s["kv_sha256"], s["kv_words"]) for s in steps] == expected
        assert sum(s["inventory_entries"] for s in steps) == fill["ready_entries_per_party"]
        assert sum(s["selector_key_bytes_per_party"] for s in steps) == selector_keys
        material = [s["material_per_party"] for s in steps]
        assert sum(m["masks"] + 2 * (m["core_triples"] + m["carry_triples"]) for m in material) == (
            ledger["total"]["ring_words"]
        )
        for position, (step, rounds) in enumerate(zip(steps, ledger["exchanges_by_step"], strict=True)):
            assert step["selector_exchanges"] == selector_exchanges
            assert step["decoder_exchanges"] == rounds - selector_exchanges
            assert step["dependent_duplex_rounds"] == rounds
            for party in (0, 1):
                key = session, party, position
                assert selector_frames.pop(key) == selector_exchanges
                assert response_frames.pop(key) == (rounds, step["inventory_entries"])
    assert not selector_frames and not response_frames  # Last fill was retired unused.

    # Both wall time and TCP bytes must charge each replacement, including the last.
    for cycle in cycles:
        assert cycle["full_cycle_seconds"] >= (
            cycle["pre_stocked_response_seconds"] + cycle["replacement"]["seconds"]
        )
    assert arm["full_wall_seconds"] >= sum(c["full_cycle_seconds"] for c in cycles)
    assert arm["cold_wall_seconds"] >= arm["full_wall_seconds"] + arm["initial"]["seconds"]
    assert arm["committed_tokens"] == 6
    assert arm["full_tokens_per_second"] == pytest.approx(6 / arm["full_wall_seconds"])
    assert arm["pre_stocked_tokens_per_second"] == pytest.approx(
        6 / sum(c["pre_stocked_response_seconds"] for c in cycles)
    )
    dealer_bytes = [
        sum(transfer["tcp_stream_bytes"] for transfer in fill["dealer_delivery"]["transfers"])
        for fill in fill_reports
    ]
    assert arm["full_dealer_tcp_bytes"] == sum(dealer_bytes[1:])
    assert arm["cold_dealer_tcp_bytes"] == sum(dealer_bytes)
    assert arm["full_dealer_and_peer_tcp_bytes"] == sum(dealer_bytes[1:]) + sum(
        c["execution"]["peer_tcp_bytes"] for c in cycles
    )


@pytest.mark.asyncio
async def test_capacity_target_prices_every_delivered_step():
    plans = []

    def capture(plan):
        plans.append(plan)
        return plan

    report = await probe.run_shared_vocabulary_cycle_probe(
        **_CYCLE_OPTIONS, candidates=256, decisions=3, selector_arities=(2, 2, 2, 4, 8),
        split_selector_levels=5, compact_splits=True, interval_decoder=True, packed_values=True,
        indexed_probability=True, boolean_layers=(0,), norm_tail_sites=("both", "none"),
        stream_refill=True, step_exchange_target=60, transform=capture,
    )
    plan, = plans
    arm, = report["arms"]
    quote = quote_vocabulary_graph_scale(plan, step_exchange_target=60)
    ledger = quote["allocated"]
    assert report["parity_verified"]
    assert arm["step_exchange_target"] == quote["step_exchange_target"] == 60
    assert arm["rounds_by_decision"] == ledger["exchanges_by_step"] == [60, 60, 60]
    assert arm["score_encodings"] == ["boolean_serial", "interval"]
    assert 0 < arm["split_comparison_bound"] < 1 << 14
    assert arm["packed_attention_values"]
    assert ledger["total"]["key_bytes"] < quote_vocabulary_graph_scale(plan)["allocated"]["total"]["key_bytes"]
    selector = sum(cost["key_bytes"] for name, cost in ledger["by_operation"].items()
                   if name.startswith("vocabulary."))
    for fill in [arm["initial"], *(cycle["replacement"] for cycle in arm["cycles"])]:
        assert fill["selector_key_bytes_per_party"] == selector
        assert fill["key_bytes_per_party"] == ledger["total"]["key_bytes"]
        assert fill["floor_elements"] == ledger["total"]["floor_elements"]
        assert fill["material_body_bytes_per_party"] == ledger["total"]["body_bytes"]
    refused = quote_vocabulary_graph_scale(plan, step_exchange_target=50)
    assert refused["binding"] == ["fixed_exchanges"] and "allocated" not in refused


@pytest.mark.asyncio
async def test_latency_cycle_requires_compatible_options():
    with pytest.raises(ValueError, match="require split selector levels"):
        await probe.run_shared_vocabulary_cycle_probe(**_CYCLE_OPTIONS, split_selector_levels=0)
    with pytest.raises(ValueError, match="requires single opening"):
        await probe.run_shared_vocabulary_cycle_probe(stream_refill=True)


@pytest.mark.asyncio
async def test_two_exchange_split_enforces_key_cap_before_issue(monkeypatch):
    baseline, _ = vocabulary_graph_scale_fixture(width=16, candidates=256, decisions=21, single_opening=True)
    plan = fused_vocabulary_plan(baseline)
    plan = replace(plan, precompute_embeddings=True, vocabulary=replace(plan.vocabulary, split_selector_levels=2))
    plan = width_vocabulary_plan(plan, batch_folded_gates=True)
    quote = quote_vocabulary_graph_scale(plan, packed_split_two_exchange=True)
    assert quote["status"] == "refused" and quote["binding"] == ["key_bytes"]
    assert quote["limits"]["key_bytes"] == 2 << 20
    assert quote["minimum_key"]["total"]["key_bytes"] > quote["limits"]["key_bytes"]

    def unexpected_issue(*args, **kwargs):
        pytest.fail("over-budget two-exchange vocabulary schedule reached material issue")

    monkeypatch.setattr(shared_wide, "_issue_step", unexpected_issue)
    with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
        await probe.run_shared_vocabulary_cycle_probe(
            **_CYCLE_OPTIONS, candidates=256, decisions=21, split_selector_levels=2,
        )
