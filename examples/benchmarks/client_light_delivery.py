"""Estimate DCF comparison delivery on an existing generated FuseFSS layer quote."""

import argparse
import json
from pathlib import Path

from pllm.deployment.wan import BENCHMARK_WAN
from pllm.metrics.comparison_delivery import ComparisonDelivery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quote", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    layer = json.loads(args.quote.read_text())["arms"]["tensor-rms-v1"]
    replay = layer["prefix_replay"]["floor_transport"]
    resident = layer["resident_kv_full_attention_estimate"]
    report = {
        "schema": "pllm.fss.comparison_delivery_estimate.v1",
        "kind": "bandwidth_and_propagation_estimate",
        "quote": str(args.quote),
        "party_access": BENCHMARK_WAN.to_spec(),
        "one_way_ms": 15,
        "delivery_groups": 64,
        "scopes": {},
    }
    for name, quote, material in (
        ("prefix_replay_logical", replay, replay["fresh_material_bytes_both_holders"]),
        ("prefix_replay_native_packet_bound", replay, 2 * replay["packet_bytes_per_holder_bound"]),
        ("resident_kv_logical_estimate", resident, resident["fresh_material_bytes_both_holders"]),
    ):
        bounds = ComparisonDelivery.compact_scalar_quote_bounds(
            material, quote["encoded_dcf_bytes_both_holders"], quote["peer_frame_bytes_both_holders"],
        )
        report["scopes"][name] = {}
        for bound, delivery in bounds.items():
            arms = {
                arm: delivery.estimate(arm, groups=report["delivery_groups"], one_way_ms=report["one_way_ms"])
                for arm in ("direct", "single_relay", "alternating_relay")
            }
            report["scopes"][name][bound] = {
                "common_bytes_per_holder": delivery.common_bytes_per_holder,
                "arms": arms,
            }
            for arm, result in arms.items():
                print(name, bound, arm, f"dealer={result['dealer_upload_bytes']} B",
                      f"total={result['all_link_delivery_bytes']} B",
                      f"delivery={result['offline_delivery_seconds_estimate']:.3f} s estimate",
                      f"with peer={result['delivery_and_contending_peer_seconds_estimate']:.3f} s estimate")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
