import pytest

from pllm.metrics.comparison_delivery import ComparisonDelivery


def test_scalar_quote_bounds_include_actual_root_inventory():
    keys = [24 + 26 * width for width in (1, 11, 32, 48, 50)]
    dcf = sum(keys)
    bounds = ComparisonDelivery.compact_scalar_quote_bounds(2 * (dcf + 48), 2 * dcf, 16)
    common = dcf - 16 * len(keys)
    assert bounds["fewer_common_bytes"].common_bytes_per_holder <= common
    assert bounds["more_common_bytes"].common_bytes_per_holder >= common
    assert bounds["fewer_common_bytes"].material_bytes_per_holder == dcf + 48
    for pair_dcf in (2, 96, 102):
        with pytest.raises(ValueError, match="scalar DCF"):
            ComparisonDelivery.compact_scalar_quote_bounds(200, pair_dcf, 16)


def test_delivery_moves_only_common_bytes_and_charges_all_framing():
    quote = ComparisonDelivery(2_000_000, 1_500_000)
    direct = quote.estimate("direct", groups=4)
    fixed = quote.estimate("single_relay", groups=4)
    alternating = quote.estimate("alternating_relay", groups=4)
    overhead = 4 * 6 * 120  # Six 64-KiB-payload frames per group.
    assert direct["dealer_to_holders_bytes"] == [2_000_000, 2_000_000]
    assert fixed["dealer_to_holders_bytes"] == [2_000_000, 500_000]
    assert fixed["relay_upload_bytes"] == [1_500_000 + overhead, 0]
    assert fixed["holder_delivery_download_bytes"] == [2_000_000, 2_000_000 + overhead]
    assert alternating["dealer_to_holders_bytes"] == [1_250_000] * 2
    assert alternating["relay_upload_bytes"] == [750_000 + overhead // 2] * 2
    assert alternating["all_link_delivery_bytes"] == 4_000_000 + overhead
    assert all(result["seed_bytes"] == 0 for result in (direct, fixed, alternating))


def test_shared_holder_uplink_contention_can_dominate_fixed_relay():
    quote = ComparisonDelivery(10_000_000, 9_000_000, 4_000_000)
    baseline = quote.estimate("direct")
    fixed = quote.estimate("single_relay")
    alternating = quote.estimate("alternating_relay")
    assert baseline["offline_delivery_seconds_estimate"] == pytest.approx(4.015)
    assert fixed["serialization_bottleneck_with_peer_overlap"] == "a_upload"
    assert alternating["serialization_bottleneck_with_peer_overlap"] == "dealer_upload"
    assert fixed["delivery_and_contending_peer_seconds_estimate"] > fixed["offline_delivery_seconds_estimate"]
    assert fixed["delivery_and_contending_peer_seconds_estimate"] > alternating["delivery_and_contending_peer_seconds_estimate"]
