"""Offline placement regression tests using public topology and native metadata."""
from dataclasses import replace

import pytest

from examples.benchmarks import wan_worker_placement as placement
from pllm.deployment.network import LinkObservation, NetworkError


@pytest.fixture(scope="module")
def cases():
    return {args[0].name: (args, options) for args, options in placement.synthetic_cases()}


@pytest.mark.parametrize(("name", "fixed_ms", "selected_ms", "body_bytes"), [
    ("prepared", 9481.6832, 2672.6832, 4_988_416),
    ("seed-first-offset", 8850.3808, 2066.3808, 3_077_632),
])
def test_repeatable_schedule_comparison(cases, name, fixed_ms, selected_ms, body_bytes):
    args, options = cases[name]
    report = placement.compare(*args, **options)
    assert report == placement.compare(*args, **options)
    assert report["origin"] == "estimate"
    assert not report["operator_independence_verified"]
    assert report["wan"]["download_mbps"] == 100
    assert report["wan"]["upload_mbps"] == 40
    for arm, expected_ms in (("fixed", fixed_ms), ("selected", selected_ms)):
        score = report[arm]
        assert score["estimate_ms"] == pytest.approx(expected_ms)
        assert score["wan_arithmetic_bytes"] == body_bytes
        assert score["online_critical_path_rounds"] == 128
        assert all(score["assignment"][role] == party for role, party in options["pinned"].items())


def test_native_trust_rejection_precedes_link_pricing(cases):
    args, options = cases["prepared"]
    # Same operator as preparation, with no correction observation. Admission
    # must reject declared collusion before scoring can report a missing link.
    with pytest.raises(placement.InadmissiblePlacement, match="separate declared operators"):
        placement.compare(*args, **{**options, "fixed": {**options["fixed"], "inference": "near-a"}})
    with pytest.raises(placement.InadmissiblePlacement, match="pinned role"):
        placement.compare(*args, **{**options, "fixed": {**options["fixed"], "preparation": "near-a"}})
    with pytest.raises(NetworkError, match="trusted roles must be pinned"):
        placement.compare(*args, **{**options, "pinned": {"client": "client"}})

    args, options = cases["seed-first-offset"]
    report = placement.compare(*args, **options)
    assert report["rejected_assignments"] == {"inadmissible": 6}
    assert report["selected"]["assignment"] == {
        "client": "client", "worker_a": "near-a", "worker_b": "near-b",
    }


def test_reverse_leg_changes_critical_path_and_selection(cases):
    (experiment, plan, snapshot), options = cases["seed-first-offset"]
    # The forward client->near-b leg stays at 2ms. Slow only the reply, making
    # near-b worse than the far worker even though its request arrives first.
    links = tuple(replace(row, latency_ms=90)
                  if (row.source_party_id, row.target_party_id) == ("near-b", "client") else row
                  for row in snapshot.links)
    report = placement.compare(experiment, plan, replace(snapshot, links=links), **options)
    assert report["selected"]["assignment"] == report["fixed"]["assignment"]
    assert report["selected"]["online_rtt_estimate_ms"] == 128 * (27 + 39)
    assert report["estimated_savings_ms"] == 0


def test_edge_capacity_can_outweigh_rtt_advantage(cases):
    (experiment, plan, snapshot), options = cases["prepared"]
    links = tuple(replace(row, bytes_per_second=100_000)
                  if (row.source_party_id, row.target_party_id) == ("prep", "near-b") else row
                  for row in snapshot.links)
    report = placement.compare(experiment, plan, replace(snapshot, links=links), **options)
    assert report["selected"]["assignment"]["inference"] == "far"
    assert report["scored_assignments"] == 2


@pytest.mark.parametrize("invalid", ["missing", "expired", "future", "too-slow"])
def test_unusable_required_observation_fails_closed(cases, invalid):
    (experiment, plan, snapshot), options = cases["seed-first-offset"]
    changes = {
        "expired": {"observed_at_ms": 99, "expires_at_ms": 100},
        "future": {"observed_at_ms": 101},
        "too-slow": {"latency_ms": 5001},
    }
    links = tuple(replace(row, **changes[invalid])
                  if (row.source_party_id, row.target_party_id) == ("near-b", "client") else row
                  for row in snapshot.links if invalid != "missing"
                  or (row.source_party_id, row.target_party_id) != ("near-b", "client"))
    incomplete = replace(snapshot, links=links)
    report = placement.compare(experiment, plan, incomplete, **options)
    assert report["selected"]["assignment"] == report["fixed"]["assignment"]
    assert report["rejected_assignments"]["unpriced_link"] == 6
    fixed = {**options["fixed"], "worker_b": "near-b"}
    with pytest.raises(placement.MissingLink, match="near-b -> client"):
        placement.compare(experiment, plan, incomplete, **{**options, "fixed": fixed})


def test_search_bound_refuses_partial_result(cases, monkeypatch):
    args, options = cases["seed-first-offset"]
    monkeypatch.setattr(placement, "MAX_ASSIGNMENTS", 15)
    with pytest.raises(NetworkError, match="exceeds its bound"):
        placement.compare(*args, **options)


def test_concurrent_links_share_upload_and_download_independently():
    outgoing = {("client", host): 5_000_000 for host in ("first", "second")}
    incoming = {(host, "client"): 5_000_000 for host in ("first", "second", "third")}
    links = {edge: LinkObservation(*edge, "synthetic", 100, 200, 12_500_000, 0)
             for edge in (outgoing | incoming)}
    assert placement.transfer_ms(outgoing, links) == pytest.approx(2000)
    assert placement.transfer_ms(incoming, links) == pytest.approx(1200)
    # Simultaneous upload/download do not debit the same directional budget.
    assert placement.transfer_ms(outgoing | incoming, links) == pytest.approx(2000)
    edge = ("client", "first")
    slow = {**links, edge: replace(links[edge], bytes_per_second=1_000_000)}
    assert placement.transfer_ms(outgoing | incoming, slow) == pytest.approx(5000)
