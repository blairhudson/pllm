"""Screen WAN-aware placement against paged and fixed SDK controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.research.sota_combinations import (
    MODEL,
    REVISION,
    native_placement_check,
    placement_pairs,
)
from examples.prepared_sdk import build_experiment
from pllm import ExecutionBudget, Model, Pipeline, lower_model
from pllm.deployment import LinkConditions, WanConditions
from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario, benchmark_suite
from pllm.roles import ClientLinearRoles
from pllm.runtime.hf_hub import resolve_huggingface_source
from pllm.runtime.quantization import minimum_ring_bits
from pllm.runtime.semantic_stages import scheduled_stage_specs, semantic_stage_role
from scripts.probe_all_link_frontier import select_groups


# Same token IDs as the Paper 1 request. Freeze the WAN profile in this experiment.
PROMPT = (785, 3974, 13876, 38835)
WAN = WanConditions(download_mbps=100, upload_mbps=40)


def wan_selection(plan, pipeline, *, input_rows, output_tokens, rtt_ms, public_model_ready=False):
    """Estimate saved serial exchange and transfer time.

    Price packed arithmetic bodies, a 32-bit correction per output, and raw
    public weight delivery unless already staged. Compute, framing, compression
    and overlap are not modeled. The benchmark measures their combined effect.
    """
    schedule = plan.runtime_schedule(pipeline).to_dict()
    operations = {op["id"]: op for op in plan.prefill["operations"]}
    terminal = {(step["layer"], semantic_stage_role(step, operations))
                for step in schedule["prefill"]["steps"] if step.get("terminal_row_only")
                and step["weight_ids"] and step["layer"] is not None}
    edge_rate = min(WAN.download_mbps, WAN.upload_mbps)
    items = []
    scores = []
    prefill_macs = 0
    decode_macs = 0
    for stage in scheduled_stage_specs(plan, pipeline):
        if stage.layer_index is None or stage.op != "linear":
            continue
        group = (stage.layer_index, stage.role)
        rows = 1 if group in terminal else input_rows
        macs = stage.in_features * stage.out_features
        width = minimum_ring_bits(stage.in_features, stage.weight_bits, stage.activation_bits)
        active_rows = rows + output_tokens - 1
        online_bits = (stage.in_features + stage.out_features) * width * active_rows
        correction_bits = stage.out_features * 32 * active_rows
        weight_bits = (0 if public_model_ready else
                       stage.out_features * (stage.in_features * stage.weight_bits + 32))
        scores.append(round(output_tokens * rtt_ms * 1000
                            + (online_bits + correction_bits - weight_bits) / edge_rate))
        items.append({"id": group, "macs": macs})
        decode_macs += macs
        prefill_macs += rows * macs
    # Charge every selected group all input rows, even if pruning would reduce
    # its actual prefill work. This conservatively enforces both phase limits.
    budget = min(decode_macs // 10, prefill_macs // (10 * input_rows))
    chosen, score = select_groups(items, budget=budget, scores=scores)
    return tuple(sorted(item["id"] for item in chosen)), score


def placed_variant(baseline, name, groups, config, *, rows):
    if not groups:
        return baseline.with_params(name=name)
    components = dict(baseline.pipeline.components)
    components["placement"] = ClientLinearRoles(layer_roles=groups)
    pipeline = Pipeline.from_profile(baseline.pipeline.profile, model=baseline.pipeline.model, components=components)
    variant = baseline.with_params(name=name, pipeline=pipeline)
    print(f"{name}: {native_placement_check(variant, config, rows=rows)}", flush=True)
    return variant


def comparison(*, output_tokens, rtt_ms, processes, public_model_ready=False):
    source = resolve_huggingface_source(MODEL, revision=REVISION, local_files_only=True)
    model = Model.path(str(source.path), model_id=MODEL)
    baseline = build_experiment(model).with_params(
        budget=ExecutionBudget(1, len(PROMPT), output_tokens),
        pipeline__cache__fixed_input_tokens=len(PROMPT),
    )
    config = json.loads((source.path / "config.json").read_bytes())
    plan = lower_model(config, batch=1, max_input_tokens=len(PROMPT), max_new_tokens=output_tokens)
    fixed, _ = placement_pairs()
    selected, savings = wan_selection(plan, baseline.pipeline, input_rows=len(PROMPT),
                                     output_tokens=output_tokens, rtt_ms=rtt_ms,
                                     public_model_ready=public_model_ready)
    print(f"Selected {len(selected)} groups; estimated net saving {savings / 1e6:.3f} s", flush=True)
    variants = {"paged": baseline}
    for name, groups in (("fixed", fixed), ("wan-aware", selected)):
        variants[name] = placed_variant(baseline, name, groups, config, rows=len(PROMPT))
    delay = LinkConditions(latency_ms=rtt_ms / 2)
    cases = tuple(BenchmarkCase(name, BenchmarkTarget.response(
        experiment, backend="native", wan=WAN, link_conditions=delay,
        scenario=Scenario.cold(max_output_tokens=output_tokens), local_dispatch=True,
        public_model_ready=public_model_ready,
        expected_input_tokens=len(PROMPT), expected_output_tokens=output_tokens,
    )) for name, experiment in variants.items())
    return BenchmarkSuite(cases, Sampling(processes=processes, order="balanced",
                          memory_bytes=8 << 30, timeout_seconds=300), name="wan-placement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, choices=(2, 8), default=8)
    parser.add_argument("--rtt-ms", type=float, default=30)
    parser.add_argument("--processes", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--public-model-ready", action="store_true",
                        help="Stage authenticated public artifacts outside each fresh private request")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    suite = comparison(output_tokens=args.output_tokens, rtt_ms=args.rtt_ms, processes=args.processes,
                       public_model_ready=args.public_model_ready)
    report = benchmark_suite(suite, output=args.output, inputs={
        case.name: {"prompt": {"kind": "token_ids", "ids": list(PROMPT)}}
        for case in suite.cases
    })
    rows = [item.to_dict() for item in report.results]
    for row in rows:
        print(f"{row['execution']['case']['name']}: {row['status']} ({row['execution']['failure_code']})")
    print(f"Report: {args.output}")
    return int(any(row["status"] != "completed" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
