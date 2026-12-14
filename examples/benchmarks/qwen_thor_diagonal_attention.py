"""Measure diagonal CKKS attention with clear, THOR or NEXUS normalization."""

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir, mkdtemp
from time import perf_counter
from unittest.mock import patch

import numpy as np

from examples.benchmarks import nexus_seal_serial_heads as serial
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
NEXUS_TIMEOUT = 180
NEXUS_RESULT_BYTES = 16 << 10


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


def _clear_encrypted_context(q, k, v, scaling, fp32, *, nexus):
    rows, prefix = len(q), len(k)
    active = np.arange(prefix - rows + 1, prefix + 1)
    valid = np.arange(prefix)[None, :] < active[:, None]
    scores = q @ (k - k[0]).T * scaling
    if not np.all(np.isfinite(scores[valid])) or np.any(np.abs(scores[valid]) > 2):
        raise ValueError("attention exceeds the qualified exponential interval")
    if nexus:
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
    approximation_error = float(np.max(np.abs(expected - fp32)))
    if not np.isfinite(approximation_error) or approximation_error > 1e-4:
        raise ValueError(f"clear attention recipe exceeds tolerance: {approximation_error=}")
    return expected, {
        "shifted_score_range": [float(scores[valid].min()), float(scores[valid].max())],
        "scaled_denominator_range": [float(denominator.min()), float(denominator.max())],
        "max_abs_approximation_error_vs_fp32": approximation_error,
    }


def _checked_ckks_error(context, expected):
    ckks_error = float(np.max(np.abs(context - expected)))
    if not np.isfinite(ckks_error) or ckks_error > CONTEXT_CKKS_ATOL:
        raise ValueError(f"encrypted attention exceeds tolerance: {ckks_error=}")
    return ckks_error


def encrypted_attention(engine, eager, phases, module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != 0:
        return output, weights
    q, k, v = (tensor[0, 0].numpy().astype(np.float64) for tensor in (query, key, value))
    counts = engine.operation_counts
    request_bytes, reply_bytes = engine.provider.request_bytes, engine.provider.reply_bytes
    started = perf_counter()
    rows, prefix = len(q), len(k)
    expected, oracle = _clear_encrypted_context(q, k, v, scaling, output[0, :, 0].numpy(), nexus=engine.nexus)
    start = prefix - rows if engine.resident_cache else 0
    context = engine.context(q, k[start:], v[start:], scaling)
    ckks_error = _checked_ckks_error(context, expected)
    output[0, :, 0] = output.new_tensor(context)
    phases.append({
        "phase": "prefill" if rows > 1 else "decode", "query_rows": rows, "key_prefix": prefix,
        "context_lanes_checked": context.size,
        **oracle,
        "max_abs_ckks_error_vs_clear_recipe": ckks_error,
        "request_bytes": engine.provider.request_bytes - request_bytes,
        "reply_bytes": engine.provider.reply_bytes - reply_bytes,
        "operation_counts": {name: total - counts.get(name, 0) for name, total in engine.operation_counts.items()},
        "seconds_with_oracle": perf_counter() - started,
    })
    if engine.resident_cache:
        phases[-1]["cache_remaining_levels"] = engine.cache_remaining_levels
    return output, weights


def _serial_profile(config, config_digest):
    query_count = config.get("num_attention_heads")
    kv_count = config.get("num_key_value_heads")
    if (type(query_count) is not int or type(kv_count) is not int
            or (query_count, kv_count, config.get("head_dim", FEATURES)) != (14, 2, FEATURES)):
        raise ValueError("serial NEXUS requires the locked Qwen GQA topology")
    group = query_count // kv_count
    kv_head = 0
    if any(head // group != kv_head for head in serial.QUERY_HEADS):
        raise ValueError("serial NEXUS query heads must share KV head 0")
    return {
        "config_sha256": config_digest, "layer": 0, "query_heads": serial.QUERY_HEADS, "kv_head": kv_head,
        "num_attention_heads": query_count, "num_key_value_heads": kv_count, "query_heads_per_kv": group,
        "head_width": FEATURES, "shapes": SHAPES,
    }


def _serial_binding(profile):
    commitment = (ckks_provider.SERIAL_NEXUS_ATTENTION, MODEL, REVISION, profile)
    return hashlib.sha256(json.dumps(commitment, sort_keys=True, separators=(",", ":")).encode()).digest()


def serial_encrypted_attention(client, provider, correction, profile, counts, eager, phases,
                               module, query, key, value, attention_mask, scaling, **kwargs):
    output, weights = eager(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if module.layer_idx != profile["layer"]:
        return output, weights
    phase = len(phases) // len(serial.QUERY_HEADS)
    rows, prefix = query.shape[2], key.shape[2]
    if (phase >= len(SHAPES) or (rows, prefix) != SHAPES[phase]
            or query.shape != (1, profile["num_attention_heads"], rows, FEATURES)
            or key.shape != (1, profile["num_key_value_heads"], prefix, FEATURES) or value.shape != key.shape
            or module.num_key_value_groups != profile["query_heads_per_kv"] or scaling != FEATURES**-0.5):
        raise ValueError("serial NEXUS runtime differs from the locked GQA schedule")
    kv_head = profile["kv_head"]
    k, v = (tensor[0, kv_head].numpy().astype(np.float64) for tensor in (key, value))
    q = tuple(query[0, head].numpy().astype(np.float64) for head in serial.QUERY_HEADS)
    references = [
        _clear_encrypted_context(item, k, v, scaling, output[0, :, head].numpy(), nexus=True)
        for head, item in zip(serial.QUERY_HEADS, q, strict=True)
    ]
    contexts, metrics, total_counts = serial.serial_phase(
        client, provider, phase, q, k, v, scaling, base_correction=correction, counts=counts,
    )
    records = []
    for head, context, (expected, oracle), metric in zip(serial.QUERY_HEADS, contexts, references, metrics, strict=True):
        records.append({
            "phase": "prefill" if phase == 0 else "decode", "query_head": head, "kv_head": kv_head,
            "query_rows": rows, "key_prefix": prefix, "context_lanes_checked": context.size,
            **oracle, **metric, "max_abs_ckks_error_vs_clear_recipe": _checked_ckks_error(context, expected),
        })
    # Publish neither head until both responses pass independent oracle checks.
    output[0, :, :len(serial.QUERY_HEADS)] = output.new_tensor(np.stack(contexts, axis=1))
    counts.update(total_counts)
    phases.extend(records)
    return output, weights


def _load_pinned_model(checkpoint, resources, model_class, config_class, dtype, *, serial_heads=False):
    from examples.benchmarks.openfhe_ckks_continuation import CONFIG_SHA256, _locked_checkpoint_reader

    with _locked_checkpoint_reader(checkpoint, resources, require_launch_headroom=True) as (config, _):
        profile = _serial_profile(config, CONFIG_SHA256) if serial_heads else None
        model = model_class.from_pretrained(
            checkpoint, config=config_class.from_dict(config), dtype=dtype,
            attn_implementation="eager", local_files_only=True, use_safetensors=True,
        ).eval()
        return model, profile


def benchmark(*, encrypted_softmax=False, nexus=False, resident_cache=False, checkpoint=None,
              resources=None, connect=None, serial_heads=False):
    if serial_heads and (not nexus or encrypted_softmax or resident_cache or resources is None or connect is None):
        raise ValueError("serial NEXUS requires supervised NEXUS feedback")
    import _sealapi_cpp as seal
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
    from transformers.models.qwen2 import modeling_qwen2

    profile = None
    if resources is None:
        options = {"revision": REVISION, "local_files_only": True}
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float32, attn_implementation="eager", **options,
        ).eval()
        tokens = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
    else:
        model, profile = _load_pinned_model(
            checkpoint, resources, AutoModelForCausalLM, Qwen2Config, torch.float32, serial_heads=serial_heads,
        )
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
    if serial_heads:
        operator, queries = ckks_provider.SERIAL_NEXUS_ATTENTION, serial.EXCHANGES
        scope += " Two query heads run in order per phase and share one phase-local encrypted K/V pair."
    binding = _serial_binding(profile) if serial_heads else hashlib.sha256(
        f"{operator}|{MODEL}|{REVISION}|0|0".encode(),
    ).digest()
    with TemporaryDirectory(prefix="pllm-ckks-diagonal-") as directory:
        started = perf_counter()
        client, provider = ckks_provider.open_session(
            seal, _native, Path(directory), operator=operator, width=width, queries=queries,
            binding=binding,
            resources=resources, connect=connect,
        )
        setup_seconds = perf_counter() - started
        try:
            eager = modeling_qwen2.eager_attention_forward
            if serial_heads:
                from pllm.runtime.ckks_diagonal_chain import seal_nexus_base_correction

                hook = partial(serial_encrypted_attention, client, provider,
                               seal_nexus_base_correction(client.context), profile, {}, eager, phases)
            else:
                hook = partial(implementation, engine_type(client, provider), eager, phases)
            with patch.object(modeling_qwen2, "eager_attention_forward", hook):
                selected, seconds, first_token_seconds = generate(model, tokens)
            if client.next_ordinal != queries:
                raise RuntimeError("incomplete encrypted diagonal attention schedule")
        finally:
            try:
                client.retire()
            finally:
                provider.close()
        if resources is not None and provider.process is not None:
            resources.communicate(provider.process, timeout=1)
    if selected != control or (provider.process is not None and provider.process.returncode != 0):
        raise RuntimeError("CKKS evaluator retirement or generated-token parity failed")
    expected_coverage = [(rows, prefix, rows * FEATURES) for rows, prefix in SHAPES
                         for _ in range(len(serial.QUERY_HEADS) if serial_heads else 1)]
    if resources is not None and [(p["query_rows"], p["key_prefix"], p["context_lanes_checked"])
                                   for p in phases] != expected_coverage:
        raise RuntimeError("incomplete NEXUS feedback oracle coverage")
    head_report = ({"serial_profile": profile, "session_binding": client.binding.hex(),
                    "query_heads": list(serial.QUERY_HEADS)} if serial_heads else {"query_head": 0})
    return head_report | {
        "model": MODEL, "revision": REVISION, "prompt": PROMPT, "layer": 0, "kv_head": 0,
        "scope": scope, "operator": operator, "physical_slots": client.parameters["degree"] // 2,
        "positions": POSITIONS, "head_width": FEATURES,
        "setup_bytes": provider.setup_bytes, "setup_seconds": setup_seconds,
        "all_link_bytes": provider.setup_bytes + provider.request_bytes + provider.reply_bytes,
        "first_token_seconds_with_setup_and_oracle": setup_seconds + first_token_seconds,
        "generation_seconds_with_oracle": seconds, "control_seconds": control_seconds,
        "selected_ids": selected, "fp32_selected_ids": control, "phases": phases,
        "evaluator_exit_code": None if provider.process is None else provider.process.returncode,
    } | ({"prompt_ids": list(PROMPT_IDS)} if resources is not None else {})


def nexus_resource_quote(*, serial_heads=False):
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
    # Charge a whole extra pair for the extended lifetime across client open
    # and next-Q encryption; existing ingress/workspace and margin stay intact.
    retained_pair = 2 * metadata["ciphertext_frame_bytes"] if serial_heads else 0
    quote = refresh_memory_quote(
        measured_rss, evaluator_key_bytes + evaluator_workspace + evaluator_runtime_and_context + retained_pair,
    )
    if serial_heads:
        quote.update(
            serial_retained_pair_bytes=retained_pair,
            sampled_rss_cap_slack_bytes=(8 << 30) - quote["estimated_peak_bytes"],
        )
    quote.update({
        "evaluator_key_bytes": evaluator_key_bytes,
        "evaluator_workspace_bytes": evaluator_workspace,
        "evaluator_runtime_and_context_bytes": evaluator_runtime_and_context,
        "checkpoint_cache_bytes": CHECKPOINT_BYTES + CHECKPOINT_CONFIG_LIMIT,
        "temporary_frame_cache_and_disk_bytes": 2 * largest,
    })
    quote["launch_available_bytes"] += quote["checkpoint_cache_bytes"] + quote["temporary_frame_cache_and_disk_bytes"]
    return quote


class _NexusWorkerControl:
    """Ask the supervising process for live checks across native SEAL calls."""

    def __init__(self, channel, evaluator):
        self.channel = channel
        self.evaluator = evaluator
        self.channel.settimeout(NEXUS_TIMEOUT)

    def _request(self, operation):
        self.channel.sendall(operation)
        if self.channel.recv(1) != operation:
            raise RuntimeError("NEXUS supervisor did not acknowledge the resource gate")

    def check(self):
        self._request(b"C")

    def observe(self, *, launch):
        if launch is not True:
            raise ValueError("NEXUS worker may only request a launch observation")
        self._request(b"L")

    def connect(self):
        self._request(b"E")
        return self.evaluator

    def phase(self, marker):
        self._request(marker)


def _nexus_worker(checkpoint, control_fd, evaluator_fd, *, serial_heads=False, generated_fault=False):
    with socket.socket(fileno=control_fd) as channel, socket.socket(fileno=evaluator_fd) as evaluator:
        resources = _NexusWorkerControl(channel, evaluator)
        try:
            if serial_heads:
                from sysconfig import get_path

                from examples.benchmarks import nexus_seal_role_check

                nexus_seal_role_check.check("controller", Path(get_path("purelib")), serial_heads=True)
            resources.check()
            if checkpoint is None:
                import _sealapi_cpp as seal

                with TemporaryDirectory(prefix="pllm-ckks-diagonal-") as directory:
                    report = serial.generated_control(seal, _native, Path(directory), resources, fault=generated_fault)
            else:
                report = benchmark(nexus=True, checkpoint=checkpoint, resources=resources,
                                   connect=resources.connect, serial_heads=serial_heads)
            result = json.dumps({"report": report}, allow_nan=False)
        except Exception as exc:
            result = json.dumps({"error": f"{type(exc).__name__}: {exc}"[:4096]})
        print(result, flush=True)


def _run_nexus_worker(checkpoint, resources, scratch, *, serial_heads=False, generated_fault=False):
    deadline = resources.operation_deadline(NEXUS_TIMEOUT)
    environment = dict(os.environ, TMPDIR=str(scratch))
    module = "examples.benchmarks.qwen_thor_diagonal_attention"
    with ExitStack() as sockets:
        control, worker_control = map(sockets.enter_context, socket.socketpair())
        client, evaluator = map(sockets.enter_context, socket.socketpair())
        # Both children are direct scope-owned processes. The benchmark worker
        # receives only the client endpoint; the evaluator receives its peer.
        fds = (worker_control.fileno(), client.fileno())
        worker_args = (["--nexus-generated-worker", "fault" if generated_fault else "success"] if checkpoint is None
                       else ["--nexus-serial-worker" if serial_heads else "--nexus-worker", str(checkpoint)])
        worker = resources.launch(
            subprocess.Popen, [sys.executable, "-B", "-X", "pycache_prefix=/dev/null", "-m", module,
                               *worker_args, *(str(fd) for fd in fds)],
            pass_fds=fds, env=environment, result_limit=NEXUS_RESULT_BYTES,
        )
        worker_control.close()
        client.close()
        evaluator_process = None
        worker_admitted = False
        generated_phase = None
        while True:
            resources.check()
            control.settimeout(min(resources.policy.interval_seconds, resources.remaining(deadline)))
            try:
                operation = control.recv(1)
            except TimeoutError:
                continue
            if not operation:
                break
            if operation == b"L" and not worker_admitted:
                resources.observe(launch=True)
                worker_admitted = True
            elif (operation == b"E" and worker_admitted and evaluator_process is None
                  and (checkpoint is not None or generated_phase == b"S")):
                fd = evaluator.fileno()
                command = ckks_provider.evaluator_command(fd, pinned=True)
                if serial_heads:
                    role_check = Path(__file__).resolve().with_name("nexus_seal_role_check.py")
                    command[-3:] = [str(role_check), "--serial-evaluator", str(fd)]
                evaluator_process = resources.launch(
                    subprocess.Popen, command,
                    pass_fds=(fd,), env=environment, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                evaluator.close()
            elif checkpoint is None and (
                (operation == b"S" and worker_admitted and generated_phase is None)
                or (operation == b"P" and evaluator_process is not None and generated_phase == b"S")
                or (operation == b"D" and not generated_fault and generated_phase == b"P")
                or (operation == b"R" and generated_phase in (b"S", b"P", b"D"))
            ):
                generated_phase = operation
                resources.mark_phase({b"S": "setup", b"P": "prefill", b"D": "decode", b"R": "retirement"}[operation])
            elif operation != b"C":
                raise ValueError("invalid NEXUS worker resource gate sequence")
            control.sendall(operation)

        if evaluator_process is not None:
            remaining = resources.remaining(deadline)
            resources.communicate(evaluator_process, timeout=remaining if checkpoint is None else min(1, remaining))
        result = json.loads(resources.collect_bounded_result(worker, timeout=resources.remaining(deadline)))
        if isinstance(result, dict) and result.keys() == {"error"} and isinstance(result["error"], str):
            if generated_fault and result["error"] == f"ValueError: {serial.GENERATED_FAULT_REFUSAL}":
                if generated_phase != b"R" or evaluator_process is None or evaluator_process.returncode != 1:
                    raise RuntimeError("generated NEXUS fault did not retire the refusing evaluator")
            raise ValueError(f"NEXUS benchmark worker failed: {result['error']}")
        if evaluator_process is None or evaluator_process.returncode != 0:
            raise RuntimeError("CKKS evaluator retirement failed")
        if not isinstance(result, dict) or result.keys() != {"report"} or not isinstance(result["report"], dict):
            raise ValueError("invalid NEXUS benchmark worker result")
        if checkpoint is None and (generated_fault or generated_phase != b"R"):
            raise RuntimeError("incomplete generated NEXUS resource gate sequence")
        report = result["report"]
        report["evaluator_exit_code"] = evaluator_process.returncode
        return report


def _generated_resource_scope(base, policy):
    """Label the supervisor's own checked aggregate samples, with no second sampler."""

    class GeneratedResourceScope(base):
        def __init__(self):
            super().__init__(policy)
            self.phase = "startup"
            self.phase_rss = {}

        def mark_phase(self, phase):
            with self._owned(self.operation_deadline()):
                self.phase = phase
            self.observe()

        def _process_sample(self, started, *, enforce=True, failure_record=None, deadline=None):
            aggregate = super()._process_sample(
                started, enforce=enforce, failure_record=failure_record, deadline=deadline,
            )
            row = self.phase_rss.setdefault(self.phase, {"samples": 0, "sampled_peak_aggregate_rss_bytes": 0})
            row["samples"] += 1
            row["sampled_peak_aggregate_rss_bytes"] = max(row["sampled_peak_aggregate_rss_bytes"], aggregate)
            return aggregate

    return GeneratedResourceScope()


def supervised_nexus(checkpoint, output, *, serial_heads=False, generated_fault=False):
    from examples.benchmarks.openfhe_ckks_continuation import ckks_resource_policy
    from pllm.metrics.benchmark_runner import _ReportStage
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    if (checkpoint is None and not serial_heads) or (generated_fault and checkpoint is not None):
        raise ValueError("generated NEXUS requires the checkpoint-free serial schedule")
    quote = nexus_resource_quote(serial_heads=serial_heads)
    policy = ckks_resource_policy(quote)
    resources = (_generated_resource_scope(ExecutionResourceScope, policy) if checkpoint is None
                 else ExecutionResourceScope(policy))
    entry = resources._scopefull
    scratch = None
    try:
        resources.start()
        if shutil.disk_usage(gettempdir()).free < quote["temporary_frame_cache_and_disk_bytes"]:
            raise ValueError("insufficient temporary disk space for NEXUS SEAL frames")
        scratch = Path(mkdtemp(prefix="pllm-nexus-"))
        report = _run_nexus_worker(checkpoint, resources, scratch, serial_heads=serial_heads,
                                   generated_fault=generated_fault)
        resources.begin_terminal()
        entry.run(entry.records["retire"])
        retired_scratch, scratch = scratch, None
        shutil.rmtree(retired_scratch)
        if checkpoint is None:
            resources.mark_phase("retired")
            with resources._owned(resources.operation_deadline()):
                report["phase_rss"] = {phase: row.copy() for phase, row in resources.phase_rss.items()}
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
        try:
            entry.fail(exc)
        finally:
            if checkpoint is None and resources.monitor_exited and resources.phase_rss:
                exc.add_note(f"NEXUS generated phase RSS before refusal: {json.dumps(resources.phase_rss)}")
            if scratch is not None and entry.records["retire"].action_ack:
                try:
                    shutil.rmtree(scratch)
                except OSError as cleanup_error:
                    exc.add_note(f"NEXUS scratch cleanup failed: {cleanup_error}")
        raise


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--nexus-generated-worker" and sys.argv[2] in ("success", "fault"):
        _nexus_worker(None, int(sys.argv[3]), int(sys.argv[4]), serial_heads=True, generated_fault=sys.argv[2] == "fault")
        return
    if len(sys.argv) == 5 and sys.argv[1] in ("--nexus-worker", "--nexus-serial-worker"):
        _nexus_worker(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]),
                      serial_heads=sys.argv[1] == "--nexus-serial-worker")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--encrypted-softmax", action="store_true", help="use THOR-inspired encrypted softmax")
    method.add_argument("--nexus-softmax", action="store_true", help="use NEXUS-inspired encrypted softmax")
    method.add_argument("--resident-cache", action="store_true", help="keep one encrypted K/V pair across decode")
    method.add_argument("--generated-serial", choices=("success", "fault"), help="run supervised checkpoint-free NEXUS")
    parser.add_argument("--checkpoint", type=Path, help="require trained supervision for the NEXUS feedback arm")
    parser.add_argument("--serial-heads", action="store_true", help="evaluate NEXUS query heads 0 and 1 serially")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.serial_heads and not args.nexus_softmax:
        parser.error("--serial-heads requires trained --nexus-softmax")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.generated_serial:
        if args.checkpoint is not None:
            parser.error("--generated-serial forbids --checkpoint")
        supervised_nexus(None, args.output, serial_heads=True, generated_fault=args.generated_serial == "fault")
        return
    if args.nexus_softmax:
        if args.checkpoint is None or args.checkpoint.name != REVISION:
            parser.error("--nexus-softmax requires --checkpoint pointing to the pinned snapshot directory")
        supervised_nexus(args.checkpoint, args.output, serial_heads=args.serial_heads)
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
