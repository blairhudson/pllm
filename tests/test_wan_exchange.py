import pytest

from pllm.deployment import LinkConditions, WanConditions
from pllm.deployment.wan import PartyAccess
from pllm.metrics import WanExchangeProbe, WanTimeline


def test_timeline_resolves_colocation_and_shared_party_override():
    conditions = WanConditions(parties=(PartyAccess("host", upload_mbps=8),),
                               role_parties=(("a", "host"), ("b", "host")))
    timeline = WanTimeline(conditions, LinkConditions(latency_ms=25))
    local = timeline.add(size=1_000_000, path=("a", "b"))
    for role in ("a", "b"):
        timeline.add((local,), size=1_000_000, path=(role, "peer"))
    assert timeline.elapsed() == pytest.approx(2.025)
    with pytest.raises(ValueError, match="earlier"):
        timeline.add((3,))
    with pytest.raises(ValueError):
        timeline.add(seconds=float("nan"))
    with pytest.raises(ValueError, match="delay-only"):
        WanTimeline(link=LinkConditions(latency_ms=1, loss_fraction=0.1))


def test_duplex_overlap_preserves_traffic_and_prices_rejected_rows():
    duplex = WanExchangeProbe(10, 5, 4000).run(commits=3)
    dependent = WanExchangeProbe(10, 5, 4000, mode="dependent").run(commits=3)
    assert duplex["all_link_bytes_per_pass"] == dependent["all_link_bytes_per_pass"] == 400_000
    assert duplex["fluid_estimate_seconds"] == pytest.approx(0.19)
    assert dependent["fluid_estimate_seconds"] == pytest.approx(0.38)
    assert duplex["dependent_one_way_waves"] == 10
    assert dependent["dependent_one_way_waves"] == 20
    assert duplex["estimated_budgets"][1]["minimum_commits_for_transport"] == 4
    assert duplex["estimated_budgets"][1]["remaining_seconds_at_assumed_commits"] == pytest.approx(-0.04)
    assert "paced_tcp" not in duplex


def test_shards_conserve_odd_bytes_and_replicas_share_anchor_upload():
    shard = WanExchangeProbe(1, 1, 100_003, workers=4).run(commits=1)
    assert shard["all_link_bytes_per_pass"] == 200_006
    assert shard["directed_bytes_per_pass"]["anchor->worker-3"] == 25_000
    assert shard["fluid_estimate_seconds"] == pytest.approx(0.015 + 100_003 / 5e6)
    replica = WanExchangeProbe(1, 1, 100_003, workers=4, distribution="replicate").run(commits=1)
    assert replica["all_link_bytes_per_pass"] == 800_024
    assert replica["fluid_estimate_seconds"] == pytest.approx(0.015 + 400_012 / 5e6)


@pytest.mark.parametrize("mode,waves", [("duplex", 2), ("dependent", 4)])
def test_paced_replay_checks_every_frame_and_shared_link(mode, waves):
    record = WanExchangeProbe(2, 1, 40_001, workers=2, mode=mode, rtt_ms=10).run(
        commits=1, repetitions=2)
    paced = record["paced_tcp"]
    assert len(paced["pass_seconds"]) == 2
    assert min(paced["pass_seconds"]) >= waves * 0.005
    sample = paced["wan_measurement"]
    assert sample["enforced"] is True
    assert sample["total_stream_bytes"] == 320_008
    assert sample["parties"]["anchor"]["upload"] == {
        "bytes_per_second": 5e6, "admitted_bytes": 160_004}
    assert sample["parties"]["anchor"]["download"]["bytes_per_second"] == 12.5e6


def test_rejects_impossible_inputs_before_replay():
    with pytest.raises(ValueError):
        WanExchangeProbe(1, 1, 1, workers=2)
    with pytest.raises(ValueError):
        WanExchangeProbe(1, 1, 1).run(commits=2)
    with pytest.raises(ValueError):
        WanExchangeProbe(1, True, 4)
    with pytest.raises(ValueError, match="budget"):
        WanExchangeProbe(1024, 1, 1 << 20).run(commits=1, repetitions=1)
