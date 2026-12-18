"""Compare native checked-energy FuseFSS quotes without a trained checkpoint."""

import argparse
import json
from pathlib import Path

from pllm.metrics.seeded_product import gross_seed_savings_bytes
from pllm.runtime.fss_public_quote import (
    compare_generated_checked_energy,
    describe_checked_energy_geometry,
)


WIDTHS = (2, 8, 32, 64, 128, 256, 384, 512, 640, 768, 896)
SCHEDULES = ("tensor-v1", "tensor-rms-v1")


def config(width, *, full=False):
    return {
        "model_type": "qwen2",
        "hidden_size": width,
        "intermediate_size": 4864 if full else 2,
        "num_hidden_layers": 24 if full else 1,
        "num_attention_heads": max(1, width // 64),
        "num_key_value_heads": 2 if full else 1,
        "vocab_size": 151936 if full else 3,
        "max_position_embeddings": 32768,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "tie_word_embeddings": True,
    }


def encode(model):
    return json.dumps(model, sort_keys=True).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full = config(896, full=True)
    two_layers = {**config(896), "num_hidden_layers": 2}
    cases = []
    for width in WIDTHS:
        model = config(width)
        for rows, selections in ((1, 1), (4, 2)):
            project = (encode(two_layers), encode(full)) if (width, rows) == (896, 4) else ()
            arms, projections = compare_generated_checked_energy(
                encode(model), input_rows=rows, selections=selections, projection_targets=project,
            )
            if project:
                two_layer_projected, full_projected = projections
            gross_seed_savings = {
                schedule: gross_seed_savings_bytes(arm["floor_transport"]["triple_pairs"])
                for schedule, arm in arms.items()
            }
            cases.append({
                "config": model, "input_rows": rows, "selections": selections, "arms": arms,
                "gross_seed_savings_bytes_bound_on_priced_kernels": gross_seed_savings,
            })
            for schedule, arm in arms.items():
                census = arm["floor_transport"]
                print(width, f"{rows}+{selections}", schedule, arm["extent"],
                      f"sends/holder={census['peer_frames_per_holder']}",
                      f"RMS sends/holder={census['peer_frames_per_holder_by_operator']['norm']}",
                      f"material={census['fresh_material_bytes_both_holders']} B",
                      f"work={arm['resources']['work']}", f"records/holder={census['records_per_holder']}",
                      f"triple pairs={census['triple_pairs']}",
                      f"gross seed savings ≤{gross_seed_savings[schedule]} B")
    two_layer_arms, [two_layer_observed] = compare_generated_checked_energy(
        encode(two_layers), input_rows=4, selections=2, projection_targets=(encode(two_layers),),
    )
    if two_layer_observed != two_layer_projected:
        raise RuntimeError("Two-layer RMS quote does not reproduce the one-layer projected delta")
    geometry = describe_checked_energy_geometry(encode(full), input_rows=4, selections=2)
    shapes = geometry.pop("source_shapes")
    rotary = geometry.pop("rotary_shapes")
    sites = geometry.pop("rms_sites_per_selection")
    report = {
        "schema": "pllm.fss.checked_energy_width_experiment.v1",
        "execution_admitted": False,
        "gross_bytes_saved_per_triple_pair": gross_seed_savings_bytes(1),
        "generated_sweep": cases,
        "generated_two_layer_validation": {
            "config": two_layers,
            "input_rows": 4,
            "selections": 2,
            "arms": two_layer_arms,
            "projected_rms_only_delta_parallel_minus_baseline": two_layer_projected,
            "observed_rms_only_delta_parallel_minus_baseline": two_layer_observed,
        },
        "full_qwen2_5_0_5b_geometry": {
            "config": full,
            "input_rows": 4,
            "selections": 2,
            "active_prefix_rows": [4, 5],
            "padded_body_rows": [5, 5],
            "source_geometry": geometry,
            "tensor_count": len(shapes),
            "rotary_count": len(rotary),
            "rms_sites_per_selection": sites,
            "full_schedule_quotes": dict.fromkeys(SCHEDULES),
            "full_triple_pairs": dict.fromkeys(SCHEDULES),
            "unsupported_reason": "Native complete quote requires source tensors and source-bound proofs.",
            "projected_rms_only_delta_parallel_minus_baseline": full_projected,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Two-layer matched RMS delta:", two_layer_observed)
    print("Full Qwen geometry, RMS-only projected delta:", full_projected)


if __name__ == "__main__":
    main()
