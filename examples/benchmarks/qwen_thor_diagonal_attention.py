"""Measure diagonal CKKS attention with clear, THOR or NEXUS normalization."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, gettempdir
from time import perf_counter
from unittest.mock import patch

import numpy as np

from examples.benchmarks.qwen_cachemir_gqa import MODEL, REVISION, generate
from pllm import _native
from pllm.runtime import ckks_provider
from pllm.runtime.ckks_diagonal_attention import FEATURES, POSITIONS, QUERIES, SLOTS, DiagonalAttention
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    EXP_COEFFICIENTS,
    NEXUS_RECIPROCAL_ITERATIONS,
    NEXUS_ROW_SCALE,
    RECIPROCAL_ITERATIONS,
    ROW_SCALE,
    SHAPES,
    EncryptedDiagonalAttention,
)
from pllm.runtime.ckks_softmax import NEXUS_DENOMINATOR

PROMPT = "The quick brown fox"
PROMPT_IDS = (785, 3974, 13876, 38835)
EXPECTED_IDS = (34208, 916)


def attention(engine, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    rows, prefix = query.shape[2], key.shape[2]
    if query.shape[-1] != FEATURES or (rows, prefix) not in ((4, 4), (1, 5)):
        raise ValueError("Qwen attention geometry differs from the benchmark")
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    counts = engine.operation_counts
    request_bytes, reply_bytes = engine.provider.request_bytes, engine.provider.reply_bytes
    started = perf_counter()
    scores = engine.scores(q, k, scaling)
    expected_scores = np.zeros((POSITIONS, POSITIONS))
    expected_scores[:rows, :prefix] = q @ k.T * scaling
    score_error = float(np.max(np.abs(scores - expected_scores)))
    # Use the absolute position of each live query, including the cached prefix.
    valid = np.arange(prefix)[None, :] <= np.arange(prefix - rows, prefix)[:, None]
    causal_scores = np.where(valid, scores[:rows, :prefix], -np.inf)
    probabilities = np.exp(causal_scores - causal_scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    context = engine.values(probabilities, v)
    expected_context = np.zeros((POSITIONS, FEATURES))
    expected_context[:rows] = probabilities @ v
    value_error = float(np.max(np.abs(context - expected_context)))
    fp32_error = float(np.max(np.abs(context[:rows] - output[0, :, 0].numpy())))
    if score_error > 0.003 or value_error > 1e-5 or fp32_error > 1e-4:
        raise ValueError(f"CKKS diagonal attention exceeds tolerance: {score_error=}, {value_error=}, {fp32_error=}")
    output[0, :, 0] = output.new_tensor(context[:rows])
    weights = weights.clone()
    weights[0, 0] = weights.new_tensor(probabilities)
    phases.append({
        "phase": "prefill" if rows > 1 else "decode", "query_rows": rows, "key_prefix": prefix,
        "score_lanes_checked": scores.size, "context_lanes_checked": context.size,
        "max_abs_ckks_score_error": score_error, "max_abs_ckks_value_error": value_error,
        "max_abs_context_error_vs_fp32": fp32_error,
        "request_bytes": engine.provider.request_bytes - request_bytes,
        "reply_bytes": engine.provider.reply_bytes - reply_bytes,
        "operation_counts": {name: total - counts.get(name, 0) for name, total in engine.operation_counts.items()},
        "seconds_with_oracle": perf_counter() - started,
    })
    return output, weights


def encrypted_attention(engine, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    counts = engine.operation_counts
    request_bytes, reply_bytes = engine.provider.request_bytes, engine.provider.reply_bytes
    started = perf_counter()
    rows, prefix = len(q), len(k)
    active = np.arange(prefix - rows + 1, prefix + 1)
    valid = np.arange(prefix)[None, :] < active[:, None]
    scores = q @ (k - k[0]).T * scaling
    if not np.all(np.isfinite(scores[valid])) or np.any(np.abs(scores[valid]) > 2):
        raise ValueError("attention exceeds the qualified exponential interval")
    if engine.nexus:
        exponential = (1 + scores / NEXUS_DENOMINATOR) ** NEXUS_DENOMINATOR
        row_scale, iterations = NEXUS_ROW_SCALE, NEXUS_RECIPROCAL_ITERATIONS
    else:
        root = np.polynomial.polynomial.polyval(scores / 2, EXP_COEFFICIENTS)
        exponential = root**2
        row_scale, iterations = ROW_SCALE, RECIPROCAL_ITERATIONS
    scaled = np.where(valid, exponential * (row_scale / active[:, None]), 0)
    denominator = scaled.sum(axis=1)
    if np.any(np.abs(1 - denominator) >= 1):
        raise ValueError("attention exceeds the reciprocal convergence interval")
    residual = (1 - denominator) ** (2**iterations)
    expected = (scaled @ v) * ((1 - residual) / denominator)[:, None]
    fp32 = output[0, :, 0].numpy()
    approximation_error = float(np.max(np.abs(expected - fp32)))
    if not np.isfinite(approximation_error) or approximation_error > 1e-4:
        raise ValueError(f"clear attention recipe exceeds tolerance: {approximation_error=}")
    start = prefix - rows if engine.resident_cache else 0
    context = engine.context(q, k[start:], v[start:], scaling)
    ckks_error = float(np.max(np.abs(context - expected)))
    if not np.isfinite(ckks_error) or ckks_error > CONTEXT_CKKS_ATOL:
        raise ValueError(f"encrypted attention exceeds tolerance: {ckks_error=}")
    output[0, :, 0] = output.new_tensor(context)
    phases.append({
        "phase": "prefill" if rows > 1 else "decode", "query_rows": rows, "key_prefix": prefix,
        "context_lanes_checked": context.size,
        "shifted_score_range": [float(scores[valid].min()), float(scores[valid].max())],
        "scaled_denominator_range": [float(denominator.min()), float(denominator.max())],
        "max_abs_approximation_error_vs_fp32": approximation_error,
        "max_abs_ckks_error_vs_clear_recipe": ckks_error,
        "request_bytes": engine.provider.request_bytes - request_bytes,
        "reply_bytes": engine.provider.reply_bytes - reply_bytes,
        "operation_counts": {name: total - counts.get(name, 0) for name, total in engine.operation_counts.items()},
        "seconds_with_oracle": perf_counter() - started,
    })
    if engine.resident_cache:
        phases[-1]["cache_remaining_levels"] = engine.cache_remaining_levels
    return output, weights


def _load_pinned_model(checkpoint, resources, model_class, config_class, dtype):
    from examples.benchmarks.openfhe_ckks_continuation import _locked_checkpoint_reader

    with _locked_checkpoint_reader(checkpoint, resources, require_launch_headroom=True) as (config, _):
        return model_class.from_pretrained(
            checkpoint, config=config_class.from_dict(config), dtype=dtype,
            attn_implementation="eager", local_files_only=True, use_safetensors=True,
        ).eval()


def benchmark(*, encrypted_softmax=False, nexus=False, resident_cache=False, checkpoint=None, resources=None):
    import _sealapi_cpp as seal
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
    from transformers.models.qwen2 import modeling_qwen2

    if resources is None:
        options = {"revision": REVISION, "local_files_only": True}
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32, attn_implementation="eager", **options,
        ).eval()
        tokens = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    else:
        model = _load_pinned_model(checkpoint, resources, AutoModelForCausalLM, Qwen2Config, torch.float32)
        tokens = torch.tensor([PROMPT_IDS], dtype=torch.long)
    control, control_seconds, _ = generate(model, tokens)
    if resources is not None:
        if tuple(control) != EXPECTED_IDS:
            raise ValueError("independent FP32 oracle differs from the pinned feedback tokens")
        resources.check()
    phases = []
    if encrypted_softmax or nexus or resident_cache:
        if resident_cache:
            operator = ckks_provider.RESIDENT_DIAGONAL_ATTENTION
        else:
            operator = ckks_provider.NEXUS_DIAGONAL_ATTENTION if nexus else ckks_provider.ENCRYPTED_DIAGONAL_ATTENTION
        width, queries = POSITIONS, 2
        engine_type = partial(EncryptedDiagonalAttention, nexus=nexus, resident_cache=resident_cache)
        implementation = encrypted_attention
        exponential = (
            "raises the masked exponential base to the 256th power"
            if nexus else "squares a degree-13 half-exponential polynomial"
        )
        key_input = "raw K" if resident_cache else "relative K"
        scope = (
            f"The client encrypts post-RoPE Q, {key_input} and V. The evaluator computes diagonal scores, "
            f"{exponential}, normalizes with a bounded reciprocal and contracts V "
            "without opening intermediates. The client decrypts only the context for use in Qwen. "
            "The clear harness checks the intermediate range and numerical parity; no bootstrap."
        )
        if resident_cache:
            scope += (
                " The evaluator retains encrypted K/V and applies an encrypted broadcast first-key shift across "
                "prefill and decode; only the newly appended K/V row is supplied during decode."
            )
    else:
        operator = ckks_provider.DIAGONAL_ATTENTION
        width, queries = SLOTS, QUERIES
        engine_type, implementation = DiagonalAttention, attention
        scope = (
            "The client packs post-RoPE Q and K; the evaluator contracts upper-diagonal CKKS slots. "
            "The client decrypts scores, computes exact causal softmax and packs weights with V; "
            "the evaluator contracts those ciphertext slots and the client feeds context into Qwen. "
            "One local evaluator process receives only ciphertexts and public keys. No bootstrap."
        )
    with TemporaryDirectory(prefix="pllm-ckks-diagonal-") as directory:
        started = perf_counter()
        client, provider = ckks_provider.open_session(
            seal, _native, Path(directory), operator=operator, width=width, queries=queries,
            binding=hashlib.sha256(f"{operator}|{MODEL}|{REVISION}|0|0".encode()).digest(),
            resources=resources,
        )
        setup_seconds = perf_counter() - started
        try:
            engine = engine_type(client, provider)
            eager = modeling_qwen2.eager_attention_forward
            with patch.object(
                modeling_qwen2, "eager_attention_forward", partial(implementation, engine, eager, phases),
            ):
                selected, seconds, first_token_seconds = generate(model, tokens)
            if client.next_ordinal != queries:
                raise RuntimeError("incomplete encrypted diagonal attention schedule")
        finally:
            try:
                client.retire()
            finally:
                provider.close()
        if resources is not None:
            resources.communicate(provider.process, timeout=1)
    if provider.process.returncode != 0 or selected != control:
        raise RuntimeError("CKKS evaluator retirement or generated-token parity failed")
    if resources is not None and [(p["query_rows"], p["key_prefix"], p["context_lanes_checked"])
                                  for p in phases] != [(4, 4, 256), (1, 5, 64)]:
        raise RuntimeError("incomplete NEXUS feedback oracle coverage")
    return {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "query_head": 0, "kv_head": 0,
        "scope": scope, "operator": operator, "physical_slots": client.parameters["degree"] // 2,
        "positions": POSITIONS, "head_width": FEATURES,
        "setup_bytes": provider.setup_bytes, "setup_seconds": setup_seconds,
        "all_link_bytes": provider.setup_bytes + provider.request_bytes + provider.reply_bytes,
        "first_token_seconds_with_setup_and_oracle": setup_seconds + first_token_seconds,
        "generation_seconds_with_oracle": seconds, "control_seconds": control_seconds,
        "selected_ids": selected, "fp32_selected_ids": control, "phases": phases,
        "evaluator_exit_code": provider.process.returncode,
    } | ({"prompt_ids": list(PROMPT_IDS)} if resources is not None else {})


def nexus_resource_quote():
    from examples.benchmarks.openfhe_ckks_continuation import CHECKPOINT_BYTES, CHECKPOINT_CONFIG_LIMIT
    from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote
    from pllm.runtime.ckks_reference import public_frame_sizes

    metadata = json.loads(_native.ckks_attention_parameters())["parameters"]
    fields = ("degree", "depth", "scale_bits", "rotation_keys", "relinearization",
              "live_ciphertexts", "ciphertext_frame_bytes", "public_key_frame_bytes", "switching_key_frame_bytes")
    if (tuple(metadata[f] for f in fields) != (32768, 14, 40, 3, True, 32, 7868416, 8392704, 125894656)
            or metadata["coefficient_bits"] != [50, *([40] * 14), 50]
            or (FEATURES, POSITIONS, SHAPES, NEXUS_DENOMINATOR, NEXUS_RECIPROCAL_ITERATIONS, PROMPT_IDS)
            != (64, 8, ((4, 4), (1, 5)), 256, 3, (785, 3974, 13876, 38835))):
        raise ValueError("NEXUS SEAL profile has no trained memory quote")
    frames = public_frame_sizes(metadata)
    largest = max(frames.values())
    # Use the higher matched /usr/bin/time -l RSS as the controller basis.
    # Do not treat that measurement as a simultaneous process-tree peak.
    # Add one evaluator key set and the larger of ingress or cipher workspace.
    measured_rss = 5_194_514_432
    evaluator_key_bytes = sum(frames.values())
    evaluator_workspace = max(2 * largest, metadata["live_ciphertexts"] * metadata["ciphertext_frame_bytes"])
    # The native layout charges a 32 MiB baseline and 64 degree×limb
    # arrays for runtime, context, RNS scratch and pool slack.
    evaluator_runtime_and_context = (32 << 20) + 64 * metadata["degree"] * len(metadata["coefficient_bits"]) * 8
    quote = refresh_memory_quote(measured_rss, evaluator_key_bytes + evaluator_workspace + evaluator_runtime_and_context)
    quote.update({
        "evaluator_key_bytes": evaluator_key_bytes,
        "evaluator_workspace_bytes": evaluator_workspace,
        "evaluator_runtime_and_context_bytes": evaluator_runtime_and_context,
        "checkpoint_cache_bytes": CHECKPOINT_BYTES + CHECKPOINT_CONFIG_LIMIT,
        "temporary_frame_cache_and_disk_bytes": 2 * largest,
    })
    quote["launch_available_bytes"] += quote["checkpoint_cache_bytes"] + quote["temporary_frame_cache_and_disk_bytes"]
    return quote


def supervised_nexus(checkpoint, output):
    from examples.benchmarks.openfhe_ckks_continuation import ckks_resource_policy
    from pllm.metrics.benchmark_runner import _ReportStage
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    quote = nexus_resource_quote()
    resources = ExecutionResourceScope(ckks_resource_policy(quote))
    entry = resources._scopefull
    try:
        resources.start()
        if shutil.disk_usage(gettempdir()).free < quote["temporary_frame_cache_and_disk_bytes"]:
            raise ValueError("insufficient temporary disk space for NEXUS SEAL frames")
        report = benchmark(nexus=True, checkpoint=checkpoint, resources=resources)
        resources.begin_terminal()
        entry.run(entry.records["retire"])
        report["resource_quote"] = quote
        report["resource_policy"] = resources.freeze_diagnostics()
        report["complete"] = True
        resources._action(entry.records["result"], lambda: json.dumps(report, allow_nan=False))
        entry.output = output
        deadline = resources.operation_deadline()
        stage = _ReportStage(output, report, resources, exclusive=True).prepare(resources, deadline)
        resources.publication_eligible(publication=stage)
        resources.finish(publication=stage)
        resources.remaining(deadline)
        stage.publish()
        resources._success_handoff()
    except BaseException as exc:
        entry.fail(exc)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--encrypted-softmax", action="store_true", help="use THOR-inspired encrypted softmax")
    method.add_argument("--nexus-softmax", action="store_true", help="use NEXUS-inspired encrypted softmax")
    method.add_argument("--resident-cache", action="store_true", help="keep one encrypted K/V pair across decode")
    parser.add_argument("--checkpoint", type=Path, help="require trained supervision for the NEXUS feedback arm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.nexus_softmax:
        if args.checkpoint is None or args.checkpoint.name != REVISION:
            parser.error("--nexus-softmax requires --checkpoint pointing to the pinned snapshot directory")
        supervised_nexus(args.checkpoint, args.output)
        print(args.output)
        return
    if args.checkpoint is not None:
        parser.error("--checkpoint requires --nexus-softmax")
    report = benchmark(
        encrypted_softmax=args.encrypted_softmax, nexus=args.nexus_softmax, resident_cache=args.resident_cache,
    )
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
