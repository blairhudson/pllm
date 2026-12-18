"""Price replay and estimate resident KV on a generated full-width decoder layer."""

import argparse
import json
from pathlib import Path

from examples.benchmarks.client_light_width import SCHEDULES, config, encode
from pllm.deployment.wan import BENCHMARK_WAN, LinkConditions
from pllm.metrics import WanTimeline
from pllm.runtime.fss_public_quote import compare_generated_kv_replay


def serialization_estimates(counters):
    """Independent bandwidth floors for dealer fan-out and duplex peer traffic."""
    dealer = WanTimeline(BENCHMARK_WAN, LinkConditions(latency_ms=0))
    peers = WanTimeline(BENCHMARK_WAN, LinkConditions(latency_ms=0))
    for src, dst in (("a", "b"), ("b", "a")):
        dealer.add(path=("dealer", dst), size=counters["fresh_material_bytes_both_holders"] / 2)
        peers.add(path=(src, dst), size=counters["peer_frame_bytes_both_holders"] / 2)
    return {"dealer_seconds": dealer.elapsed(), "duplex_peer_seconds": peers.elapsed()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = {**config(896, full=True), "num_hidden_layers": 1, "vocab_size": 3}
    report = {
        "schema": "pllm.fss.generated_layer_replay.v1",
        "execution_admitted": False,
        "config": model,
        "input_rows": 4,
        "selections": 2,
        "padded_body_rows": [5, 5],
        "serialization_only": {
            "party_access": BENCHMARK_WAN.to_spec(),
            "latency_ms": 0,
            "estimates": {},
        },
        "arms": {},
    }
    for schedule in SCHEDULES:
        arm = compare_generated_kv_replay(encode(model), input_rows=report["input_rows"], schedule=schedule)
        report["arms"][schedule] = arm
        estimates = report["serialization_only"]["estimates"][schedule] = {}
        for name, quote in arm.items():
            counters = quote.get("floor_transport", quote)
            estimates[name] = serialization_estimates(counters)
            print(schedule, name, f"material={counters['fresh_material_bytes_both_holders']} B",
                  f"DCF={counters['encoded_dcf_bytes_both_holders']} B",
                  f"peer={counters['peer_frame_bytes_both_holders']} B",
                  f"sends/holder={counters['peer_frames_per_holder']}",
                  f"dealer estimate={estimates[name]['dealer_seconds']:.3f} s")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
