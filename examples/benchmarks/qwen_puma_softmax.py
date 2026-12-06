"""Measure replicated Q18 causal softmax and value reduction in Qwen generation."""

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np

from examples.benchmarks.qwen_cachemir_gqa import MODEL, REVISION, generate

PROMPT = "The quick brown fox"
Q18 = 1 << 18


def puma_attention_row(probe, scores, values, *, query=None, keys=None, projection=None, residual=None):
    if not np.isfinite(scores).all() or np.max(np.abs(scores)) > 4096:
        raise ValueError("Qwen scores exceed the public Q18 interval")
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 32:
        raise ValueError("Qwen values exceed the public Q18 interval")
    values_q18 = np.rint(values * Q18).astype(np.int64)
    if query is None:
        scores_q18 = np.rint(scores * Q18).astype(np.int64)
        inputs = [scores_q18.tolist(), values_q18.ravel().tolist()]
    else:
        query_q18 = np.rint(query * Q18).astype(np.int64)
        key_t_q18 = np.rint(keys.T * Q18).astype(np.int64)
        # Independent clear score reference from the original operands. The
        # probe never returns reconstructed scores in shared-score mode.
        scores_q18 = np.rint((query_q18 @ key_t_q18) / Q18).astype(np.int64)
        inputs = [query_q18.tolist(), key_t_q18.ravel().tolist(), values_q18.ravel().tolist()]
        if projection is not None:
            inputs = [
                query_q18.tolist(),
                key_t_q18[:, -1].tolist(),
                values_q18[-1].tolist(),
                projection.ravel().tolist() if len(scores) == 1 else [],
            ]
            if residual is not None:
                if not np.isfinite(residual).all() or np.max(np.abs(residual)) > 4096:
                    raise ValueError("Qwen residual exceeds the public Q36 interval")
                residual = np.rint(residual * Q18**2).astype(np.int64)
                inputs.append(residual.tolist())
    probe.stdin.write(json.dumps(inputs) + "\n")
    probe.stdin.flush()
    line = probe.stdout.readline()
    if not line:
        raise RuntimeError("PUMA softmax probe returned no result")
    report = json.loads(line)
    weights_q18 = np.asarray(report.pop("weights_q18"), dtype=np.int64)
    # A complete signed dot product must round once, to either adjacent Q18 word.
    dot_q36 = weights_q18 @ values_q18
    lower, upper = dot_q36 // Q18, -(-dot_q36 // Q18)
    if projection is None:
        context_q18 = np.asarray(report.pop("context_q18"), dtype=np.int64)
        if not np.all((lower <= context_q18) & (context_q18 <= upper)):
            raise RuntimeError("Replicated value reduction differs from the integer dot product")
        result = context_q18.astype(np.float64) / Q18
        report["checked_context_q18_values"] = context_q18.size
    else:
        field = "projected_q36" if residual is None else "updated_hidden_q36"
        projected_q36 = np.asarray(report.pop(field), dtype=np.int64)
        positive, negative = projection.clip(min=0), projection.clip(max=0)
        lower_bound = positive @ lower + negative @ upper
        upper_bound = positive @ upper + negative @ lower
        if residual is not None:
            lower_bound += residual
            upper_bound += residual
        if not np.all((lower_bound <= projected_q36) & (projected_q36 <= upper_bound)):
            raise RuntimeError("Replicated projection differs from the integer rounding interval")
        result = projected_q36.astype(np.float64) / Q18**2
        report[f"checked_{field}_values"] = projected_q36.size
    probabilities = weights_q18.astype(np.float64) / Q18
    # Floating counterpart of the Q18 source recipe: strict cutoff, five
    # squarings, then the source reciprocal with two correction factors.
    shifted = (scores_q18 - scores_q18.max()) / Q18
    exp = (1 + np.where(shifted > -14, shifted, 0) / 32) ** 32
    exp[shifted <= -14] = 0.0
    total = float(exp.sum())
    normalized, exponent = np.frexp(total)
    reciprocal = (763940 / Q18 - 2 * normalized) * (2.0 ** -exponent)
    residual = 1 - total * reciprocal
    reference = exp * reciprocal * (1 + residual) * (1 + residual**2)
    exact = np.exp(scores - scores.max())
    exact /= exact.sum()
    report["causal_width"] = len(scores)
    report["max_abs_q18_error_vs_clear_recipe"] = float(np.max(np.abs(probabilities - reference)))
    report["max_abs_clear_recipe_error_vs_exact_softmax"] = float(np.max(np.abs(reference - exact)))
    if query is not None:
        report["max_abs_score_encoding_error_vs_clear_dot"] = float(
            np.max(np.abs(scores_q18 / Q18 - scores))
        )
    if report["max_abs_q18_error_vs_clear_recipe"] > 0.004:
        raise RuntimeError(f"Replicated Q18 softmax exceeds the recipe error envelope: {report}")
    return result, probabilities, report


def evaluate_rows(
    probe, phases, shared_scores, q, k, v, scaling, head, weights, *, projection_state=None, residual=None,
):
    rows, prefix = len(q), len(k)
    scores = q @ k.T * scaling
    reports = []
    projection = None if projection_state is None else projection_state["weights_q18"]
    projected = []
    for row, width in enumerate(range(prefix - rows + 1, prefix + 1)):
        operands = {"query": q[row] * scaling, "keys": k[:width]} if shared_scores else {}
        addend = None if residual is None else residual[row]
        result, probabilities, report = puma_attention_row(
            probe, scores[row, :width], v[:width], projection=projection, residual=addend, **operands,
        )
        reference = head[row].numpy()
        if projection is None:
            report["max_abs_context_error_vs_fp32"] = float(np.max(np.abs(result - reference)))
            head[row] = head.new_tensor(result)
        else:
            reference = projection_state["weights"] @ reference
            metric = "max_abs_projected_error_vs_fp32"
            if addend is not None:
                reference += addend
                metric = "max_abs_updated_hidden_error_vs_fp32"
            report[metric] = float(np.max(np.abs(result - reference)))
            projected.append(result)
        reports.append(report)
        weights[0, 0, row, :width] = weights.new_tensor(probabilities)
    phases.append({"phase": "prefill" if rows > 1 else "decode", "rows": reports})
    return np.asarray(projected)


def attention(
    probe, eager, phases, shared_scores, projection_state, module, query, key, value, attention_mask, scaling, **kwargs
):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    if (query.shape[2], key.shape[2]) not in ((4, 4), (1, 5)):
        raise ValueError("Qwen attention geometry differs from the benchmark")
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    head = output[0, :, 0]
    if projection_state is None:
        evaluate_rows(probe, phases, shared_scores, q, k, v, scaling, head, weights)
    else:
        projection_state["pending"] = q, k, v, scaling, head.clone(), weights
        head.zero_()
    return output, weights


def benchmark(executable, *, isolated=False, shared_scores=False, resident_cache=False, residual_add=False):
    from contextlib import ExitStack

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2 import modeling_qwen2

    options = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager", **options,
    ).eval()
    tokens = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    control, control_seconds, _ = generate(model, tokens)
    phases = []
    projection_state = None
    if resident_cache:
        layer = model.model.layers[0]
        o_proj = layer.self_attn.o_proj
        public_weights = o_proj.weight.detach().numpy()[:, :64].astype(np.float64)
        projection_state = {"weights": public_weights, "weights_q18": np.rint(public_weights * Q18).astype(np.int64)}

        def add_projection(_module, _inputs, output):
            # The public projection has already handled the other heads.
            addend = None
            if residual_add:
                addend = (projection_state.pop("residual") + output)[0].double().numpy()
            projected = evaluate_rows(
                probe, phases, shared_scores, *projection_state.pop("pending"),
                projection_state=projection_state, residual=addend,
            )
            result = output.new_tensor(projected).unsqueeze(0)
            return result if residual_add else output + result

        def residual_layer(hidden_states, **kwargs):
            projection_state["residual"] = hidden_states
            updated, _ = layer.self_attn(hidden_states=layer.input_layernorm(hidden_states), **kwargs)
            return updated + layer.mlp(layer.post_attention_layernorm(updated))

    started = perf_counter()
    command = [str(executable)]
    if isolated:
        command.append("--processes")
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as probe:
        try:
            eager = modeling_qwen2.eager_attention_forward
            replacement = partial(attention, probe, eager, phases, shared_scores, projection_state)
            with ExitStack() as stack:
                stack.enter_context(patch.object(modeling_qwen2, "eager_attention_forward", replacement))
                if resident_cache:
                    hook = o_proj.register_forward_hook(add_projection)
                    stack.callback(hook.remove)
                if residual_add:
                    stack.enter_context(patch.object(layer, "forward", residual_layer))
                selected, seconds, first_token_seconds = generate(model, tokens)
        finally:
            probe.stdin.close()
    if probe.returncode != 0 or selected != control or len(phases) != 2:
        raise RuntimeError("PUMA probe retirement, coverage, or generated-token parity failed")
    rows = [row for phase in phases for row in phase["rows"]]
    report = {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "query_head": 0,
        "scope": "Three party-local PUMA Q18 executors run max, clipped exponential, reciprocal, and shared "
                 "value reduction in one trusted subprocess. The harness sends clear logits and values to "
                 "that subprocess. The decoder consumes reconstructed context; reconstructed weights are "
                 "available to the oracle and model instrumentation. Byte counts cover encoded native peer "
                 "frames only. This numerical and wire-schedule benchmark has no provider isolation.",
        "native_peer_bytes": sum(sum(sum(line) for line in row["native_peer_bytes"]) for row in rows),
        "native_peer_rounds": sum(row["native_peer_rounds"] for row in rows),
        "first_token_seconds_with_oracle": first_token_seconds,
        "generation_seconds_with_oracle": seconds, "wall_seconds_with_probe_start_and_exit": perf_counter() - started,
        "control_seconds": control_seconds, "selected_ids": selected, "fp32_selected_ids": control, "phases": phases,
    }
    if isolated:
        report["scope"] = (
            "Trusted local harness makes clear attention scores, shares scores and values with three "
            "same-host evaluators, reconstructs the context for Qwen and weights for the oracle. "
            "Evaluators exchange setup and Q18 frames directly over inherited pairwise sockets. "
            "Each evaluator receives only its own adjacent input shares, public schedule and link metadata. "
            "The benchmark assumes non-collusion and honest local roles; it does not qualify production privacy."
        )
        report["evaluator_processes"] = 3
        report["socket_peer_bytes_including_setup_and_barriers"] = sum(
            sum(sum(link) for link in row["socket_peer_bytes_including_setup_and_barriers"]) for row in rows
        )
        for field in ("client_request_bytes", "client_reply_bytes_including_telemetry"):
            report[field] = sum(row[field] for row in rows)
        report["all_role_link_bytes"] = sum(report[field] for field in (
            "socket_peer_bytes_including_setup_and_barriers", "client_request_bytes",
            "client_reply_bytes_including_telemetry",
        ))
    if shared_scores:
        report["scope"] = (
            "Trusted local Qwen harness shares Q18 scaled Q, transposed K and V with three same-host "
            "evaluators. They compute QK, causal softmax and weighted V in one replicated-share session "
            "per row without returning intermediate scores. The harness reconstructs context for Qwen "
            "and probability weights for the oracle. Public norms bound score accumulation; no input "
            "bounds depend on individual rows. QKV projections, KV storage and token selection stay "
            "in the trusted harness. Non-colluding local roles are assumed."
        )
    if resident_cache:
        report["scope"] = (
            "One layer-zero head on Qwen. The trusted harness sends one fresh replicated K/V row per position "
            "and public Q18 output-projection coefficients once per role. Three resident evaluator processes "
            "store only adjacent K/V shares, transpose the local key prefix, and compute QK, causal softmax, "
            "weighted V and public output projection. The harness reconstructs projected output for Qwen "
            "and weights for its integer interval check; unprojected context never crosses the role boundary. "
            "The independent trusted reference retains clear K/V for this comparison. Actual selected token "
            "feeds cached decode; other heads, model operations and token selection are trusted. "
            "Same-host non-colluding reference with fresh per-row PRSS."
        )
        report["public_projection_setup_bytes"] = sum(row["public_projection_setup_bytes"] for row in rows)
        if residual_add:
            report["scope"] = (
                "Three same-host, non-colluding evaluator roles retain adjacent K/V shares for one Qwen layer-zero "
                "head. They evaluate QK, clipped softmax, weighted V and the public output projection. The trusted "
                "harness adds the other heads' projected contribution to the residual and shares this Q36 addend. "
                "Evaluators add it locally and return updated hidden-state shares. Probability shares also go to "
                "the trusted measurement oracle. The updated state enters Qwen's post-attention RMSNorm; actual "
                "selected token feeds cached decode. Other model operations and token selection remain trusted."
            )
            report["checked_updated_hidden_q36_values"] = sum(row["checked_updated_hidden_q36_values"] for row in rows)
        else:
            report["checked_projected_q36_values"] = sum(row["checked_projected_q36_values"] for row in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--processes", action="store_true", help="Run each role in a separate local process.")
    parser.add_argument("--shared-scores", action="store_true", help="Also compute QK on replicated shares.")
    parser.add_argument("--resident-cache", action="store_true", help="Retain role-local K/V and project shared context.")
    parser.add_argument("--residual-add", action="store_true", help="Add shares of the residual to the shared projection.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.shared_scores and not args.processes:
        parser.error("--shared-scores requires --processes")
    if args.resident_cache and not args.shared_scores:
        parser.error("--resident-cache requires --shared-scores")
    if args.residual_add and not args.resident_cache:
        parser.error("--residual-add requires --resident-cache")
    report = benchmark(
        args.probe.resolve(strict=True), isolated=args.processes,
        shared_scores=args.shared_scores, resident_cache=args.resident_cache,
        residual_add=args.residual_add,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
