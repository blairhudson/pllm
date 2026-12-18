import pytest

from pllm.metrics.seeded_product import benchmark_seeded_products, gross_seed_savings_bytes


@pytest.mark.parametrize("bits", [1, 50, 64])
@pytest.mark.parametrize("lanes", [1, 2, 33, 256])
def test_seeded_product_counts_actual_packets_and_checks_exact_products(bits, lanes):
    result = benchmark_seeded_products(lanes, ring_bits=bits, samples=2)
    unseeded, seeded = result["unseeded"], result["seeded"]
    assert [p["unseeded_triple_bytes"] for p in unseeded["holders"]] == [24 * lanes] * 2
    assert [p["seed_bytes"] for p in seeded["holders"]] == [32, 32]
    assert [p["correction_bytes"] for p in seeded["holders"]] == [0, 8 * lanes]
    assert result["saved_encoded_bytes"] == 40 * lanes - 64
    assert result["saved_encoded_bytes"] + sum(
        p["seed_bytes"] for p in seeded["holders"]
    ) == gross_seed_savings_bytes(lanes)
    for arm in (unseeded, seeded):
        assert arm["exact_products_checked"] == 2 * lanes
        assert sum(p["encoded_bytes"] for p in arm["holders"]) == arm["total_encoded_bytes"]
        for holder in arm["holders"]:
            assert holder["encoded_bytes"] == sum(
                holder[k] for k in ("header_bytes", "seed_bytes", "correction_bytes", "unseeded_triple_bytes")
            )
    if bits > 1:
        assert result["wrapping_products_per_sample"] >= 1


@pytest.mark.parametrize(
    ("lanes", "kwargs"),
    [(0, {}), (4097, {}), (1, {"ring_bits": 0}), (1, {"ring_bits": 65}), (1, {"samples": 0})],
)
def test_seeded_product_rejects_unbounded_geometry(lanes, kwargs):
    with pytest.raises(ValueError):
        benchmark_seeded_products(lanes, **kwargs)
