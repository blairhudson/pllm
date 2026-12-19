import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_vocabulary_scale_probe import measure_vocabulary_scale, vocabulary_scale_plan_refusals
from pllm.runtime import shared_wide
from pllm.runtime.shared_session import SharedPeerConnection


def test_vocabulary_scale_plan_refusals():
    refusals = vocabulary_scale_plan_refusals()
    assert [item["case"] for item in refusals] == [
        "candidate_upper_limit", "non_power_of_two", "legacy_candidate_limit", "signed_difference_limit",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("candidates", "decisions"), [(512, 9), (1024, 4)])
async def test_vocabulary_scale_executes_full_capacity_and_refuses_next_decision(candidates, decisions, monkeypatch):
    exchanges = [[], []]
    exchange = SharedPeerConnection.exchange
    issued_stages = []
    issue_step = shared_wide._issue_step

    async def track(peer, kind, operation, payload):
        exchanges[peer.state.party].append((kind, operation, len(payload)))
        return await exchange(peer, kind, operation, payload)

    def track_issue(dealer, *args, **kwargs):
        issued_stages.append(dealer.session_id)
        return issue_step(dealer, *args, **kwargs)

    monkeypatch.setattr(SharedPeerConnection, "exchange", track)
    monkeypatch.setattr(shared_wide, "_issue_step", track_issue)
    result = await measure_vocabulary_scale(LinkConditions(latency_ms=15), candidates)
    assert len(issued_stages) == decisions and len(set(issued_stages)) == 1
    assert len(result["steps"]) == decisions
    assert [step["token"] for step in result["steps"][:4]] == [0, candidates - 1, candidates // 4 + 1, candidates - 2]

    levels = candidates.bit_length() - 1
    key_bytes = 412 * (candidates - 1)
    assert result["admitted"] == dict(
        decisions=decisions, key_bytes_per_party=decisions * key_bytes,
        floor_elements=decisions * (candidates - 1),
        record_move_products=decisions * (candidates * levels - 2),
        material_body_bytes_per_party=decisions * (key_bytes + 24 * (candidates * (levels + 1) - 3)),
        dependent_duplex_rounds=decisions * 2 * levels,
    )
    refusal = result["next_decision_refusal"]
    assert refusal["decisions"] == decisions + 1
    assert result["admitted"]["key_bytes_per_party"] <= 2 << 20 < refusal["required_key_bytes_per_party"]
    assert refusal["required_key_bytes_per_party"] == (decisions + 1) * key_bytes
    assert all(step["material_per_party"]["carry_triples"] == 0 for step in result["steps"])
    assert exchanges[0] == exchanges[1]
    expected_operations = [
        (kind, f"vocabulary.{decision}.{level}.{operation}")
        for decision in range(1, decisions + 1)
        for level in range(levels)
        for kind, operation in (("truncate.fss.ring", "compare"), ("multiply.open", "move"))
    ]
    assert [(kind, operation) for kind, operation, _ in exchanges[0]] == expected_operations
    assert max(size for kind, _, size in exchanges[0] if kind == "multiply.open") == result["maximum_move_payload_bytes"]
