from unittest.mock import Mock

import pytest

from examples.benchmarks import openfhe_setup_amortization as benchmark


def test_transfer_shares_party_capacity_and_allows_full_duplex():
    flows = [("client", "evaluator", 5_000_000), ("client", "helper", 5_000_000),
             ("evaluator", "client", 5_000_000)]
    assert benchmark.transfer_floor(flows) == 2
    feeds = [(party, "client", 5_000_000) for party in ("p1", "p2", "p3")]
    assert benchmark.transfer_floor(feeds) == 1.2
    assert benchmark.transfer_floor([("client", "client", 5_000_000)]) == 0


def test_ordered_delivery_keeps_the_reply_and_ready_barriers():
    group = {"request_bytes": 5_000_000, "reply_bytes": 5_000_000}
    estimate = benchmark._transfer(5_000_000, [group] * 2, setup_reply_bytes=5_000_000)
    assert estimate["setup_only_seconds"] == 2
    assert estimate["ordered_online_seconds"] == 4
    assert estimate["ordered_cold_seconds"] == 6
    assert estimate["full_duplex_seconds_if_all_flows_eligible"] == 3
    delayed = benchmark._transfer(5_000_000, [group] * 2, delayed_replies=True)
    assert delayed["ordered_cold_seconds"] == 5
    assert delayed["full_duplex_seconds_if_all_flows_eligible"] == 3


@pytest.mark.parametrize(("arm", "records"), [("cachemir", 117), ("thor", 117), ("nexus", 81)])
def test_counts_real_packed_attention_programs(arm, records):
    prefill, decode = benchmark.attention_plans(arm)["groups"]
    assert (prefill["rows"], prefill["prefix"]) == (4, 4)
    assert (decode["rows"], decode["prefix"]) == (1, 5)
    assert prefill["packed_records"] == decode["packed_records"] == records
    assert prefill["records_by_opcode"] == decode["records_by_opcode"]


@pytest.mark.parametrize(("plan", "epoch"), [(b"wrong-plan", b"epoch"), (b"plan", b"wrong-epoch")])
def test_incompatible_public_setup_retires_before_evaluation(plan, epoch):
    provider = Mock()
    setup = benchmark._PublicEpoch(provider, b"plan", b"epoch")
    with pytest.raises(ValueError, match="incompatible public setup"):
        setup.evaluate(plan, epoch, b"frame", Mock())
    provider.retire.assert_called_once_with()
    provider.evaluate.assert_not_called()


def test_generated_seal_reuses_one_compatible_epoch_and_consumes_two_fresh_frames():
    pytest.importorskip("_sealapi_cpp")
    pytest.importorskip("pllm._native")
    cells = benchmark.seal_control()["cells"]
    assert [(cell["rows_per_group"], cell["layers_per_group"]) for cell in cells] == [(1, 1), (4, 1), (4, 2)]
    for cell in cells:
        warm = cell["single_epoch_resident"]
        cold = cell["fresh_epoch_per_group"]
        assert cell["fresh_public_delivery_bytes"] == 2 * cell["resident_public_delivery_bytes"]
        assert warm["local_reimport_bytes"] == warm["public_delivery_bytes"]
        assert all(epoch["local_reimport_bytes"] is None for epoch in cold)
        assert [group["ordinal"] for group in warm["groups"]] == [0, 1]
        assert [epoch["groups"][0]["group"] for epoch in cold] == [0, 1]
        for group, epoch in zip(warm["groups"], cold, strict=True):
            cold_group = epoch["groups"][0]
            assert group["operations"] == cold_group["operations"]
            assert group["operations"]["ciphertext_multiplications"] == cell["layers_per_group"]
            assert group["max_abs_error"] < 1e-5
    one_row, four_rows, two_layers = [cell["single_epoch_resident"]["groups"][0] for cell in cells]
    assert one_row["operations"] == four_rows["operations"]
    assert one_row["request_bytes"] == four_rows["request_bytes"] == two_layers["request_bytes"]
    assert one_row["reply_bytes"] == four_rows["reply_bytes"] > two_layers["reply_bytes"]
