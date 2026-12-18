"""Local comparison of actual unseeded and dealer-seeded Beaver batch records."""

import json
from statistics import median


def gross_seed_savings_bytes(triple_pairs: int) -> int:
    """Upper bound before batch seeds: six u64 shares become one correction."""
    if type(triple_pairs) is not int or triple_pairs < 0:
        raise ValueError("triple_pairs must be a nonnegative integer")
    return (2 * 3 - 1) * 8 * triple_pairs


def benchmark_seeded_products(lanes: int, *, ring_bits: int = 50, samples: int = 11) -> dict:
    """Return matched batch timings, encoded bytes, and exact parity counts.

    Both arms evaluate the same synthetic inputs under independently issued
    correlations. No seeds, material, product residues, or output shares escape
    the native probe. Timing is in-process local wall time; no transport runs.
    """
    from pllm import _native

    if type(samples) is not int or not 1 <= samples <= 101:
        raise ValueError("samples must be an integer in 1..101")
    runs = [
        json.loads(_native.seeded_product_sample(ring_bits, lanes, bool(index % 2)))
        for index in range(samples)
    ]
    report = {
        "link": "local in-process (no transport)",
        "ring_bits": ring_bits,
        "lanes": lanes,
        "samples_per_arm": samples,
        "wrapping_products_per_sample": runs[0]["wrapping_products"],
    }
    for arm in ("unseeded", "seeded"):
        records = [run[arm] for run in runs]
        holders = records[0]["holders"]
        if any(record["holders"] != holders or record["exact_products"] != lanes for record in records):
            raise RuntimeError(f"{arm}: offline geometry or protected product parity mismatch")
        encoded = sum(holder["encoded_bytes"] for holder in holders)
        report[arm] = {
            "holders": holders,
            "total_encoded_bytes": encoded,
            "dealer_issue_ns_median": median(record["dealer_issue_ns"] for record in records),
            "holder_expand_ns_median": [
                median(record["holder_expand_ns"][holder] for record in records)
                for holder in range(2)
            ],
            "combined_expand_ns_median": median(sum(record["holder_expand_ns"]) for record in records),
            "online_product_ns_median": median(record["online_product_ns"] for record in records),
            "exact_products_checked": lanes * samples,
        }
    unseeded = report["unseeded"]["total_encoded_bytes"]
    seeded = report["seeded"]["total_encoded_bytes"]
    report["saved_encoded_bytes"] = unseeded - seeded
    report["seeded_to_unseeded_byte_ratio"] = seeded / unseeded
    return report
