"""Checkpoint-backed layer-0 K: coefficient BFV, bias and share-local RoPE."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from fractions import Fraction
from hashlib import file_digest, sha256
from hmac import compare_digest
import json
import math
import os
from pathlib import Path
import select
import socket
import stat
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

import numpy as np

from examples.benchmarks import qwen_bumblebee_coefficient_pair as coefficient
from examples.benchmarks import qwen_bumblebee_linear as linear
from pllm._benchmark_contract import BenchmarkResourcePolicy
from pllm.metrics.benchmark_runner import _ReportStage
from pllm.runtime.benchmark_resources import ExecutionResourceScope
from pllm.runtime.framing import PREFIX, decode_frame, encode_frame
from pllm.runtime.hf_hub import resolve_huggingface_source
from pllm.runtime.host_swap import AVAILABLE_SOURCE
from pllm.runtime.quantization import (
    centered_residues,
    quantize_activation_per_row,
    quantize_weight_per_row,
    QuantizedWeight,
    signed_dot_bound,
)
from pllm.runtime.safetensors_store import SafeTensorStore
from pllm.runtime.semantic_tensors import attention_layout


WIDTH, CHANNELS = linear.QWEN_HIDDEN_WIDTH, linear.QWEN_K_WIDTH
HEADS, DIM = linear.QWEN_KV_HEADS, linear.QWEN_HEAD_DIM
MODULUS = linear.MODULUS
TOKENS = (9707, 11, 1495, 0, 198)
SCHEDULE = tuple((phase, position) for phase, positions in linear.GENERATED_PHASES.items()
                 for position in positions)
_, GALOIS_ELEMENTS, AUTOMORPHISMS = coefficient.packing.geometry(coefficient.DEGREE, CHANNELS)
SHARE_BYTES = CHANNELS * linear.SHARE_DTYPE.itemsize
KEY_SHAPE = (1, HEADS, 1, DIM)
# Build the permutation through the semantic layout owner. Only channel indices
# pass through its float32 API; actual residues remain full-width integers.
KEY_CHANNELS = attention_layout(
    np.arange(CHANNELS, dtype=np.float32)[None, :],
    input_layout="batch_sequence_hidden", output_layout="batch_heads_sequence_feature",
    output_shape=KEY_SHAPE,
).astype(np.intp)
KEY_CHANNELS.flags.writeable = False
WEIGHT_BYTES = CHANNELS * (WIDTH + 4)
RADIX_WEIGHT_BYTES = CHANNELS * (4 * WIDTH + 4)
# Synthetic qualification envelope only. No independently qualified trained
# activation-scale floor or error budget is available.
GENERATED_ROPE_PROFILE = b"pllm.bumblebee.generated-bias-rope.v1\0"
GENERATED_SCALE_FLOOR = 1 / 64
GENERATED_ERROR_BUDGET = 16.0
PUBLIC_ROPE_BYTES = len(GENERATED_ROPE_PROFILE) + 4 * CHANNELS + sha256().digest_size
CHECKPOINT_BYTES = 988_097_824
MIB = 1 << 20
STAGED_HEADER_LIMIT = 64 << 10
STAGED_WEIGHT_ROWS = 16
PUBLISHER_CONFIG_SHA256 = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
PUBLISHER_SHARD_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
STAGED_EMBEDDING = "model.embed_tokens.weight"
STAGED_NORM = "model.layers.0.input_layernorm.weight"
STAGED_WEIGHT = "model.layers.0.self_attn.k_proj.weight"
STAGED_BIAS = "model.layers.0.self_attn.k_proj.bias"
STAGED_QUERY_WEIGHT = "model.layers.0.self_attn.q_proj.weight"
STAGED_QUERY_BIAS = "model.layers.0.self_attn.q_proj.bias"
STAGED_VALUE_WEIGHT = "model.layers.0.self_attn.v_proj.weight"
STAGED_VALUE_BIAS = "model.layers.0.self_attn.v_proj.bias"
STAGED_TENSORS = {
    STAGED_EMBEDDING: (151936, WIDTH),
    STAGED_NORM: (WIDTH,),
    STAGED_WEIGHT: (CHANNELS, WIDTH),
    STAGED_BIAS: (CHANNELS,),
}
MAPPED_POLICY = BenchmarkResourcePolicy(
    launch_available_bytes=24 << 30, ongoing_available_bytes=16 << 30,
    aggregate_rss_bytes=8 << 30, allowed_swap_growth_bytes=0,
    interval_seconds=0.05, availability_identity=AVAILABLE_SOURCE,
)


def resource_quote():
    """Price the fixed bounded K/RoPE source and its single provider."""
    cipher = coefficient.CIPHERTEXT_BYTES
    # Per-role Python/NumPy/SEAL baseline allowance. Charge both native key
    # material and serialized/staged copies using the padded setup-frame size.
    runtime = 256 * MIB
    setup = 3 * (coefficient.GALOIS_BYTES + coefficient.PARAMS_BYTES)
    staged_fp32 = 4 * ((len(TOKENS) + 1 + CHANNELS) * WIDTH + CHANNELS)
    # Include normalization/oracle scratch, config/header and a BF16 read chunk.
    source_work = 4 * staged_fp32 + 2 * STAGED_HEADER_LIMIT + 2 * STAGED_WEIGHT_ROWS * WIDTH
    client = runtime + setup + 8 * cipher + source_work
    # Retain the larger pre-owned projection allowance for temporary ciphertexts
    # and serialization, rather than subtracting symbolic ownership savings.
    provider = runtime + setup + (3 * CHANNELS + 16) * cipher + 3 * WEIGHT_BYTES
    launcher = 32 * MIB  # Child launch and controller transport/report scratch.
    # Opening follows provider retirement, but the client projection frame
    # still owns its SEAL context, keys, padded frames and final ciphertext.
    terminal_work = len(SCHEDULE) * (8 * SHARE_BYTES)
    # File cache can overlap later phases even after all source descriptors close.
    phases = {
        "checkpoint_slice": CHECKPOINT_BYTES + runtime + source_work,
        "key_setup_and_provider_launch": CHECKPOINT_BYTES + client + runtime + setup + launcher,
        "projection_and_retirement": CHECKPOINT_BYTES + client + provider + launcher,
        "terminal_open_and_publication": CHECKPOINT_BYTES + client + launcher + terminal_work,
    }
    subtotal = max(phases.values())
    # Round up 25% for unmeasured pools, allocator overhead, and native overlap.
    margin = (subtotal + 3) // 4
    # Preserve a separate host cushion for concurrent host churn between samples.
    reserve = 2 << 30
    return {
        "phase_live_bytes_estimate": phases,
        "process_peak_bytes_estimate": {"client": client, "provider": provider},
        "source_backing_bytes": CHECKPOINT_BYTES,
        "source_work_bytes_estimate": source_work,
        "key_staging_bytes_per_role_estimate": setup,
        "launcher_and_report_bytes_estimate": launcher,
        "terminal_oracle_bytes_estimate": terminal_work,
        "margin_bytes": margin,
        "aggregate_peak_with_25_percent_margin_bytes": subtotal + margin,
        "host_reserve_bytes": reserve,
        "launch_available_bytes": subtotal + margin + reserve,
    }


def _priced_policy(peak, reserve):
    if peak > MAPPED_POLICY.aggregate_rss_bytes:
        raise ValueError("bounded K/RoPE estimate exceeds sampled RSS cap")
    return BenchmarkResourcePolicy(
        launch_available_bytes=peak + reserve,
        ongoing_available_bytes=reserve,
        aggregate_rss_bytes=MAPPED_POLICY.aggregate_rss_bytes,
        allowed_swap_growth_bytes=MAPPED_POLICY.allowed_swap_growth_bytes,
        interval_seconds=MAPPED_POLICY.interval_seconds, availability_identity=AVAILABLE_SOURCE,
    )


def bounded_resource_policy():
    quote = resource_quote()
    return _priced_policy(quote["aggregate_peak_with_25_percent_margin_bytes"], quote["host_reserve_bytes"])


def _checkpoint_files():
    path = resolve_huggingface_source(linear.MODEL, revision=linear.REVISION, local_files_only=True).path
    shards = list(path.glob("*.safetensors"))
    if (len(shards) != 1 or shards[0].name != "model.safetensors"
            or shards[0].stat().st_size != CHECKPOINT_BYTES
            or any(path.glob("*.safetensors.index.json"))):
        raise ValueError("checkpoint backing files differ from the bounded source quote")
    return path, shards[0]


def _pinned_qk_files(cache_root):
    """Identify only the two exact cache entries; never enumerate or parse cache metadata."""
    from pllm.runtime.source_io import _stat_identity

    if not cache_root.is_absolute() or ".." in cache_root.parts:
        raise ValueError("Q+K audit requires an explicit absolute cache root")
    cache = cache_root.resolve(strict=True)
    repo = cache / ("models--" + linear.MODEL.replace("/", "--"))
    snapshots = repo / "snapshots"
    snapshot = snapshots / linear.REVISION
    for directory in (cache, repo, snapshots, snapshot):
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise ValueError("Q+K cache snapshot requires real directories")

    def member_identity(name):
        entry = snapshot / name
        record = entry.lstat()
        target_path, target = entry, record
        if stat.S_ISLNK(record.st_mode):
            link = os.readlink(entry)
            blobs = repo / "blobs"
            prefix = "../../blobs/"
            blob = link.removeprefix(prefix)
            if (not link.startswith(prefix) or len(blob) not in (40, 64)
                    or any(char not in "0123456789abcdef" for char in blob)
                    or not stat.S_ISDIR(blobs.lstat().st_mode)):
                raise ValueError("Q+K snapshot link must target a regular repository blob")
            target_path = blobs / blob
            target = target_path.lstat()
        if not stat.S_ISREG(target.st_mode):
            raise ValueError("Q+K snapshot member must be a regular file")
        return target_path, _stat_identity(record) + _stat_identity(target)

    config, config_identity = member_identity("config.json")
    _, shard_identity = member_identity("model.safetensors")
    return snapshot, config, config_identity, shard_identity


def _read_pinned_qk_config(path, identity, check_membership):
    from pllm.runtime.checked_file import _open_checked_regular, _stat_identity

    size = identity[9]
    if not 0 < size <= STAGED_HEADER_LIMIT:
        raise ValueError("Q+K config exceeds bounded read size")
    check_membership()
    fd = _open_checked_regular(path, identity[6:], follow_symlinks=False,
                               changed=ValueError("Q+K config changed before reading"))
    try:
        raw = os.read(fd, size)
        if len(raw) != size or _stat_identity(os.fstat(fd)) != identity[6:]:
            raise ValueError("Q+K config changed while reading")
        check_membership()
        return raw
    finally:
        os.close(fd)


def _validate_checkpoint_config(config):
    fields = ("model_type", "hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size", "rope_theta")
    expected = ("qwen2", WIDTH, 14, HEADS, 151936, linear.QWEN_THETA)
    if (tuple(config.get(key) for key in fields) != expected or config.get("rope_scaling")
            or config.get("head_dim", DIM) != DIM or config.get("rms_norm_eps") != 1e-6):
        raise ValueError("checkpoint differs from the pinned Qwen K and RMSNorm profile")


def _normalize(inputs, gamma, epsilon):
    return inputs / np.sqrt(np.mean(inputs ** 2, axis=1, keepdims=True) + epsilon) * gamma


def _checkpoint():
    path, _ = _checkpoint_files()
    config = json.loads((path / "config.json").read_text())
    _validate_checkpoint_config(config)
    store = SafeTensorStore(path)

    def read(key, shape, selection=slice(None)):
        if store.tensor_shape(key) != shape or store.tensor_dtype(key) != "BF16":
            raise ValueError(f"{key} does not match the pinned checkpoint tensor contract")
        return store.get_slice(key, selection)

    # Slice only the public diagnostic fixture's rows; no full model or tokenizer load.
    inputs = np.concatenate([
        read("model.embed_tokens.weight", (151936, WIDTH), slice(token, token + 1))
        for token in TOKENS
    ])
    layer = "model.layers.0"
    gamma = read(f"{layer}.input_layernorm.weight", (WIDTH,))
    normalized = _normalize(inputs, gamma, config["rms_norm_eps"])
    key = f"{layer}.self_attn.k_proj"
    return normalized, read(f"{key}.weight", (CHANNELS, WIDTH)), read(f"{key}.bias", (CHANNELS,))


def _pinned_tensor_shapes():
    shapes = {STAGED_EMBEDDING: STAGED_TENSORS[STAGED_EMBEDDING], "model.norm.weight": (WIDTH,)}
    for layer in range(24):
        prefix = f"model.layers.{layer}"
        for projection, channels in (("q", WIDTH), ("k", CHANNELS), ("v", CHANNELS)):
            shapes[f"{prefix}.self_attn.{projection}_proj.weight"] = (channels, WIDTH)
            shapes[f"{prefix}.self_attn.{projection}_proj.bias"] = (channels,)
        shapes[f"{prefix}.self_attn.o_proj.weight"] = (WIDTH, WIDTH)
        shapes[f"{prefix}.mlp.gate_proj.weight"] = (4864, WIDTH)
        shapes[f"{prefix}.mlp.up_proj.weight"] = (4864, WIDTH)
        shapes[f"{prefix}.mlp.down_proj.weight"] = (WIDTH, 4864)
        shapes[f"{prefix}.input_layernorm.weight"] = (WIDTH,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (WIDTH,)
    return shapes


def _source_digest(value):
    if type(value) is not str or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError("expected a lowercase SHA-256 hex digest")
    return value


def _bounded_checkpoint(*, expected_source_digest=None, whole_file_pins=None,
                        expected_config_digest=None, include_norm=False, include_query=False,
                        include_value=False, cache_root=None):
    if include_value and (include_query or expected_source_digest is None):
        raise ValueError("K+V staging requires its own independently supplied selection pin")
    return _read_bounded_checkpoint(
        expected_source_digest=expected_source_digest, whole_file_pins=whole_file_pins,
        expected_config_digest=expected_config_digest, include_norm=include_norm, include_query=include_query,
        include_value=include_value, cache_root=cache_root,
    )


def derive_kv_diagnostic_source(cache_root):
    """Derive a candidate K+V commitment from publisher-authenticated bytes only."""
    return _read_bounded_checkpoint(
        include_value=True, cache_root=cache_root,
        whole_file_pins=(PUBLISHER_CONFIG_SHA256, PUBLISHER_SHARD_SHA256),
    )


def _read_bounded_checkpoint(*, expected_source_digest=None, whole_file_pins=None,
                             expected_config_digest=None, include_norm=False, include_query=False,
                             include_value=False, cache_root=None, attest_ranges=None,
                             expected_kv_digest=None):
    from pllm.runtime import source_io

    if expected_source_digest is not None:
        _source_digest(expected_source_digest)
    composed = include_query and include_value
    if composed:
        _source_digest(expected_source_digest)
        _source_digest(expected_kv_digest)
        if expected_source_digest == expected_kv_digest:
            raise ValueError("composed source requires distinct Q+K and K+V selection pins")
    elif expected_kv_digest is not None:
        raise ValueError("second selection pin requires composed Q/K/V staging")
    extended = include_query or include_value
    if attest_ranges is not None and (not include_value or include_query or expected_source_digest is not None):
        raise ValueError("range attestation requires the publisher-only K+V source")
    selection = "qk" if include_query else "kv" if include_value else "k"
    label = "Q+K" if include_query else "K+V"
    if extended:
        if whole_file_pins is None or cache_root is None:
            raise ValueError(f"{label} staging requires a cache root and publisher config and shard pins")
        bound = _pinned_qk_files(cache_root)
        root, config_path, config_identity, shard_identity = bound
        shard = root / "model.safetensors"
    else:
        root, shard = _checkpoint_files()
        config_path = root / "config.json"
        config_identity = source_io._checkpoint_identity(config_path)
        shard_identity = source_io._checkpoint_identity(shard)
    if shard_identity[9] != CHECKPOINT_BYTES:
        raise ValueError("checkpoint shard size changed before staging")

    def check_inventory():
        if extended:
            if _pinned_qk_files(cache_root) != bound:
                raise ValueError(f"{label} cache snapshot identity changed")
            return
        # The pinned shard is unindexed. Check this independently of its inode.
        if (list(root.glob("*.safetensors")) != [shard]
                or any(root.glob("*.safetensors.index.json"))
                or source_io._checkpoint_identity(config_path) != config_identity):
            raise ValueError("checkpoint inventory or config identity changed")

    if extended:
        config_bytes = _read_pinned_qk_config(config_path, config_identity, check_inventory)
    else:
        config_bytes = source_io._read_range(config_path, config_identity, 0, config_identity[9],
                                             limit=STAGED_HEADER_LIMIT)
    config_pin = whole_file_pins[0] if whole_file_pins is not None else expected_config_digest
    if config_pin is not None and not compare_digest(sha256(config_bytes).hexdigest(), config_pin):
        raise ValueError("checkpoint config differs from publisher SHA-256")
    config = source_io._checkpoint_json(config_bytes, "checkpoint config")
    _validate_checkpoint_config(config)
    if (config.get("num_hidden_layers"), config.get("intermediate_size"),
            config.get("tie_word_embeddings")) != (24, 4864, True):
        raise ValueError("checkpoint differs from the pinned tensor inventory")
    def selection_digest(kind):
        domain = f"pllm.bumblebee.layer0-{kind}.source.v1\0{linear.MODEL}\0{linear.REVISION}\0"
        return sha256(domain.encode() + struct.pack("<QQ", CHECKPOINT_BYTES, len(config_bytes)) + config_bytes)

    digest = (selection_digest(selection)
              if attest_ranges is None and (expected_source_digest is not None or whole_file_pins is not None)
              else None)
    kv_digest = selection_digest("kv") if composed else None

    if attest_ranges is not None:
        def attest(specs, metadata, read_tensor):
            return attest_ranges(shard_identity[9], config_bytes, specs, metadata, read_tensor)

        selected, accounting = _stage_source(
            shard, _pinned_tensor_shapes(), identity=shard_identity, check_inventory=check_inventory,
            expected_shard_digest=whole_file_pins[1], attest_ranges=attest,
        )
        return selected, {**accounting, "config_read_bytes": len(config_bytes),
                          "authenticated_shard_bytes": shard_identity[9], "source_retired": True}

    arrays, accounting = _stage_source(
        shard, _pinned_tensor_shapes(), identity=shard_identity, check_inventory=check_inventory,
        digest=digest, expected_shard_digest=None if whole_file_pins is None else whole_file_pins[1],
        include_query=include_query, include_value=include_value, kv_digest=kv_digest,
    )
    inputs, gamma, weights, bias, *second_projection = arrays
    if extended:
        selected = digest.hexdigest()
        if expected_source_digest is not None and not compare_digest(selected, expected_source_digest):
            raise ValueError(f"bounded {label} source digest differs from independently supplied pin")
        if composed:
            selected_kv = kv_digest.hexdigest()
            if not compare_digest(selected_kv, expected_kv_digest):
                raise ValueError("bounded K+V source digest differs from independently supplied pin")
            accounting["verified_kv_sha256"] = selected_kv
        accounting.update(verified_source_sha256=selected, config_read_bytes=len(config_bytes),
                          authenticated_shard_bytes=shard_identity[9])
        normalized = _normalize(inputs, gamma, config["rms_norm_eps"])
        for array in (normalized, gamma, weights, bias, *second_projection):
            array.flags.writeable = False
        return normalized, gamma, (weights, bias), tuple(second_projection), accounting
    if whole_file_pins is not None:
        return {
            "model": linear.MODEL, "revision": linear.REVISION,
            "expected_source_sha256": digest.hexdigest(),
            "config_bytes": config_identity[9], "authenticated_shard_bytes": shard_identity[9],
            **accounting,
        }
    if digest is not None:
        if not compare_digest(digest.hexdigest(), expected_source_digest):
            raise ValueError("bounded K source digest differs from independently supplied pin")
        accounting["verified_source_sha256"] = expected_source_digest
    accounting["config_read_bytes"] = config_identity[9]
    staged = _normalize(inputs, gamma, config["rms_norm_eps"]), weights, bias, accounting
    return (*staged, gamma) if include_norm else staged


def _stage_source(path, expected_shapes, *, identity=None, check_inventory=None, digest=None,
                  expected_shard_digest=None, include_query=False, include_value=False, attest_ranges=None,
                  kv_digest=None):
    """Validate all physical ranges, stage only selected tensors with one descriptor."""
    import os

    from pllm.runtime import checkpoint_shards, source_io

    if identity is None:
        identity = source_io._checkpoint_identity(path)
    size = identity[9]
    bf16 = checkpoint_shards.FLOAT_DTYPES["BF16"]
    metadata_bytes = tensor_bytes = largest_tensor_read = 0
    metadata = [] if attest_ranges is not None else None
    if (kv_digest is not None or include_query and include_value) and (
            kv_digest is None or digest is None or not (include_query and include_value)
            or expected_shard_digest is None):
        raise ValueError("joint staging requires two selections on an authenticated shard")
    if attest_ranges is not None and (digest is not None or expected_shard_digest is None):
        raise ValueError("independent ranges require publisher authentication without a production digest")

    # HF snapshots may point to a blob. Bind both the snapshot entry and the
    # opened target, and refuse a final symlink at the resolved target path.
    fd = os.open(path.resolve(strict=True), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        def check_identity():
            if check_inventory is not None:
                check_inventory()
            if (source_io._stat_identity(os.fstat(fd)) != identity[6:]
                    or source_io._checkpoint_identity(path) != identity):
                raise ValueError("staged source identity changed")

        def read_exact(offset, count, limit, selection=None):
            if not 0 <= offset <= size or not 0 < count <= min(limit, size - offset):
                raise ValueError("staged source read exceeds bounded range")
            check_identity()
            raw = os.pread(fd, count, offset)
            if len(raw) != count:
                raise ValueError("staged source short read")
            check_identity()
            for transcript in (digest if selection != "value" else None,
                               kv_digest if selection != "query" else None):
                if transcript is not None:
                    transcript.update(struct.pack("<QQ", offset, count))
                    transcript.update(raw)
            return raw

        def read_metadata(_name, _entry, offset, count):
            nonlocal metadata_bytes
            raw = read_exact(offset, count, STAGED_HEADER_LIMIT)
            metadata_bytes += count
            if metadata is not None:
                metadata.append((offset, raw))
            return raw

        if expected_shard_digest is not None:
            check_identity()
            # Borrow the same descriptor; subsequent bounded reads use pread.
            with os.fdopen(fd, "rb", buffering=0, closefd=False) as stream:
                verified = file_digest(stream, "sha256").hexdigest()
            check_identity()
            if not compare_digest(verified, expected_shard_digest):
                raise ValueError("checkpoint shard differs from publisher SHA-256")

        specs = checkpoint_shards.parse_shards(
            [(path.name, size)], file_size=lambda size: size,
            read_range=read_metadata, read_index=None,
            parse_json=lambda raw, label, _limit: source_io._checkpoint_json(raw, label),
            validate_shape=lambda key, shape: tuple(shape) == expected_shapes.get(key),
            tensor_count=len(expected_shapes), max_rank=2,
            header_limit=STAGED_HEADER_LIMIT, metadata_limit=STAGED_HEADER_LIMIT, fail=ValueError,
        )
        if any(spec[2] != "BF16" for spec in specs.values()):
            raise ValueError("staged source requires BF16 tensors")

        def read_tensor(offset, count, selection=None):
            nonlocal tensor_bytes, largest_tensor_read
            raw = read_exact(offset, count, STAGED_WEIGHT_ROWS * WIDTH * bf16.itemsize, selection)
            tensor_bytes += count
            largest_tensor_read = max(largest_tensor_read, count)
            return raw

        if attest_ranges is not None:
            selected = attest_ranges(specs, tuple(metadata), read_tensor)
            check_identity()
            return selected, {
                "metadata_read_bytes": metadata_bytes, "tensor_read_bytes": tensor_bytes,
                "largest_tensor_read_bytes": largest_tensor_read, "retained_fp32_array_bytes": 0,
                "file_cache_measured": False,
            }

        def stage_rows(key, output, first, stop, selection=None):
            _, shape, _, offset, extent = specs[key]
            row_bytes = (shape[1] if len(shape) == 2 else shape[0]) * bf16.itemsize
            count = (stop - first) * row_bytes
            if first < 0 or first * row_bytes + count > extent:
                raise ValueError("staged slice exceeds tensor range")
            raw = read_tensor(offset + first * row_bytes, count, selection)
            output[...] = np.frombuffer(raw, dtype=bf16).reshape(output.shape)

        inputs = np.empty((len(TOKENS), WIDTH), dtype=np.float32)
        norm = np.empty(WIDTH, dtype=np.float32)
        for index, token in enumerate(TOKENS):
            stage_rows(STAGED_EMBEDDING, inputs[index], token, token + 1)
        stage_rows(STAGED_NORM, norm, 0, 1)
        def projection(weight_name, bias_name, channels, selection=None):
            weights = np.empty((channels, WIDTH), dtype=np.float32)
            biases = np.empty(channels, dtype=np.float32)
            for first in range(0, channels, STAGED_WEIGHT_ROWS):
                stop = min(first + STAGED_WEIGHT_ROWS, channels)
                stage_rows(weight_name, weights[first:stop], first, stop, selection)
            stage_rows(bias_name, biases, 0, 1, selection)
            return weights, biases

        arrays = (inputs, norm, *projection(STAGED_WEIGHT, STAGED_BIAS, CHANNELS))
        if include_query:
            arrays += projection(STAGED_QUERY_WEIGHT, STAGED_QUERY_BIAS, WIDTH, "query" if kv_digest else None)
        if include_value:
            arrays += projection(STAGED_VALUE_WEIGHT, STAGED_VALUE_BIAS, CHANNELS, "value" if kv_digest else None)
        check_identity()
    finally:
        os.close(fd)

    return arrays, {
        "metadata_read_bytes": metadata_bytes,
        "tensor_read_bytes": tensor_bytes,
        "largest_tensor_read_bytes": largest_tensor_read,
        "retained_fp32_array_bytes": sum(value.nbytes for value in arrays),
        "file_cache_measured": False,
    }


def _header(kind, phase, position, limb=None):
    header = {
        "kind": kind, "phase": phase, "positions": [position],
        "input_shape": [1, WIDTH], "key_shape": list(KEY_SHAPE),
        "layout": "head_major_contiguous_coefficients", "first_coefficient": 0, "channels": CHANNELS,
    }
    if limb is not None:
        header["limb"] = limb.operation()
    return header


def _payload(frame_bytes, kind, phase, position, size, limb=None):
    frame = decode_frame(frame_bytes, max_header=linear.SHARE_HEADER_LIMIT, max_payload=size)
    if (not linear._matches_generated_header(frame.header, _header(kind, phase, position, limb))
            or len(frame.payload) != size):
        raise ValueError("coefficient K frame disagrees with the expected phase, position or layout")
    return frame.payload


def _transfer(sock, data, *, reading, resources, deadline):
    view = memoryview(data)
    interval = linear.TIMEOUT if resources is None else resources.policy.interval_seconds
    while view:
        if resources is not None:
            resources.check()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("coefficient share transport timed out")
        readers, writers, _ = select.select([sock] if reading else [], [] if reading else [sock],
                                             [], min(interval, remaining))
        if readers or writers:
            try:
                count = sock.recv_into(view) if reading else sock.send(view)
            except BlockingIOError:
                continue
            if not count:
                raise EOFError("coefficient share transport closed mid-frame")
            view = view[count:]


def _send(sock, payload, resources=None):
    deadline = monotonic() + linear.TIMEOUT
    _transfer(sock, struct.pack("!I", len(payload)), reading=False, resources=resources, deadline=deadline)
    _transfer(sock, payload, reading=False, resources=resources, deadline=deadline)


def _receive(sock, limit, resources=None):
    deadline = monotonic() + linear.TIMEOUT
    header = bytearray(4)
    _transfer(sock, header, reading=True, resources=resources, deadline=deadline)
    size, = struct.unpack("!I", header)
    if not 0 < size <= limit:
        raise ValueError("coefficient share transport exceeds its frame limit")
    data = bytearray(size)
    _transfer(sock, data, reading=True, resources=resources, deadline=deadline)
    return bytes(data)


def _require_transport_end(sock, resources):
    """Check EOF after the frozen radix schedule, before releasing the final product."""
    deadline = monotonic() + linear.TIMEOUT
    while True:
        if resources is not None:
            resources.check()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("radix coefficient transport did not retire")
        interval = linear.TIMEOUT if resources is None else resources.policy.interval_seconds
        readable, _, _ = select.select([sock], [], [], min(interval, remaining))
        if readable:
            try:
                extra = sock.recv(1)
            except BlockingIOError:
                continue
            if extra:
                raise ValueError("late radix coefficient frame")
            return


def _key_layout(residues):
    if residues.shape != (1, CHANNELS) or residues.dtype != linear.SHARE_DTYPE:
        raise ValueError("invalid coefficient share geometry")
    return residues[0, KEY_CHANNELS]


def _radix_k_weights(raw):
    from examples.benchmarks.qwen_bumblebee_wide_rope import RadixWeights

    count = 4 * CHANNELS * WIDTH
    if len(raw) != RADIX_WEIGHT_BYTES:
        raise ValueError("wrong public radix K weight frame length")
    return RadixWeights(np.frombuffer(raw[:count], "<i4").reshape(CHANNELS, WIDTH),
                        np.frombuffer(raw[count:], "<f4"))


def _radix_k_planes(bindings, weights):
    planes = bindings[0].bfv_weight_planes(weights)
    for binding in bindings[1:]:
        binding.validate_weights(weights)
        if binding.weight_limb_bounds != bindings[0].weight_limb_bounds:
            raise ValueError("radix K rows disagree on weight plane bounds")
    return planes


def _radix_k_schedule(weights, rows):
    return _radix_projection_schedule(weights, rows, rotate=True)


def _radix_projection_schedule(weights, rows, *, rotate):
    from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection, validate_radix_activation_planes

    bindings = tuple(binding for binding, _ in rows)
    if (any(type(b) is not RadixProjection or b.shape != KEY_SHAPE or b.rotate is not rotate
            for b in bindings)
            or tuple((b.phase, b.position) for b in bindings) != SCHEDULE
            or any((b.plan, b.session, b.request, b.codebook) !=
                   (bindings[0].plan, bindings[0].session, bindings[0].request, bindings[0].codebook)
                   for b in bindings)):
        raise ValueError(f"invalid supervised radix {'K' if rotate else 'V'} schedule")
    _radix_k_planes(bindings, weights)
    products, input_rows, schedule = [], [], []
    for binding, digits in rows:
        validate_radix_activation_planes(digits)
        for product in binding.bfv_products():
            products.append(product)
            input_rows.append(digits[product.digits[0]])
            schedule.append((binding.phase, binding.position))
    return bindings, tuple(products), tuple(input_rows), tuple(schedule)


def _radix_kv_schedule(keys, values):
    from examples.benchmarks.qwen_bumblebee_share_handoff import RadixKVPlan
    from examples.benchmarks.qwen_bumblebee_wide_rope import RADIX_PRODUCTS

    k, kp, ki, _ = _radix_k_schedule(*keys)
    v, vp, vi, _ = _radix_projection_schedule(*values, rotate=False)
    contract = RadixKVPlan(k, v)
    if any(not np.array_equal(a, b) for a, b in zip(ki, vi, strict=True)):
        raise ValueError("radix K/V must derive from the same activation planes")
    cohort = len(RADIX_PRODUCTS)
    order = range(0, len(kp), cohort)
    products = tuple(product for i in order for product in (*kp[i:i + cohort], *vp[i:i + cohort]))
    inputs = tuple(row for i in order for row in (*ki[i:i + cohort], *vi[i:i + cohort]))
    return contract, products, inputs, tuple((p.projection.phase, p.projection.position) for p in products)


def _radix_k_wire_quote(products, schedule, *, weight_frames=1):
    setup = coefficient.PARAMS_BYTES + coefficient.GALOIS_BYTES + weight_frames * RADIX_WEIGHT_BYTES
    setup += (2 + weight_frames) * 4
    return setup + sum(
        2 * (coefficient.CIPHERTEXT_BYTES + 4) + 5
        + len(encode_frame(_header("coefficient_query", phase, pos, product)))
        + len(encode_frame(_header("masked_coefficient_reply", phase, pos, product)))
        for (phase, pos), product in zip(schedule, products, strict=True)
    )


def _encode_projection_row(encode, rows, index):
    return encode(rows[index])


def _complete_projection_reply(consume, phase, position, residues, limb):
    if limb is None:
        return consume(phase, position, residues)
    return consume(phase, position, residues, limb)


def _provider(connection, terminal, schedule, *, pack_owned=None, consume=None, public_rope=False,
              raw_bindings=None, limbs=None, resources=None, radix=False, radix_value_bindings=None):
    from tenseal import sealapi as seal
    from pllm import _native as native

    with (
        connection,
        terminal if terminal is not None else nullcontext(),
        TemporaryDirectory(prefix="pllm-full-key-provider-") as scratch,
    ):
        connection.setblocking(False)
        if terminal is not None:
            terminal.setblocking(False)
        weight_bytes = RADIX_WEIGHT_BYTES if radix else WEIGHT_BYTES
        raw = _receive(connection, weight_bytes, resources)
        if len(raw) != weight_bytes:
            raise ValueError("wrong public K weight frame length")
        count = CHANNELS * WIDTH
        if radix:
            weights = _radix_k_weights(raw)
            planes = _radix_k_planes(raw_bindings, weights)
            if radix_value_bindings is not None:
                value_weights = _radix_k_weights(_receive(connection, RADIX_WEIGHT_BYTES, resources))
                value_planes = _radix_k_planes(radix_value_bindings, value_weights)
        else:
            weights = QuantizedWeight(np.frombuffer(raw[:count], np.int8).reshape(CHANNELS, WIDTH),
                                        np.frombuffer(raw[count:], "<f4"), 8)
        if not radix and raw_bindings is not None:
            for binding in raw_bindings:
                binding.validate_weights(weights)
        if public_rope:
            public_plans = _read_public_rope_setup(
                _receive(connection, PUBLIC_ROPE_BYTES), weights, schedule,
            )
        directory = Path(scratch)
        parameters = coefficient.load_frame(
            seal.EncryptionParameters(seal.SCHEME_TYPE.BFV), None,
            _receive(connection, coefficient.PARAMS_BYTES, resources), directory / "parameters",
            coefficient.PARAMS_BYTES,
        )
        context = coefficient._context(seal, parameters)
        keys = coefficient.load_frame(
            seal.GaloisKeys(), context, _receive(connection, coefficient.GALOIS_BYTES, resources),
            directory / "galois", coefficient.GALOIS_BYTES,
        )
        if limbs is None:
            limbs = (None,) * len(schedule)
        for row, ((phase, position), limb) in enumerate(zip(schedule, limbs, strict=True)):
            request = _receive(connection, PREFIX.size + linear.SHARE_HEADER_LIMIT + coefficient.CIPHERTEXT_BYTES,
                               resources)
            query = _payload(request, "coefficient_query", phase, position, coefficient.CIPHERTEXT_BYTES, limb)
            final = radix and row == len(schedule) - 1
            if raw_bindings is None:
                rotation = (public_plans[row][0] if public_rope else
                            linear._generated_rotation(weights.values, weights.scales, (position,))[0])
            selected = weights.values
            if radix:
                selected = limb.select_weight(value_planes if radix_value_bindings is not None
                                               and not limb.projection.rotate else planes)
            packed, share = coefficient._project_and_mask(
                query, seal, native, context, keys, directory,
                selected, pack_owned=pack_owned,
            )
            response = coefficient.save_frame(packed, directory / "reply", coefficient.CIPHERTEXT_BYTES)
            if pack_owned is not None:
                del packed
            _send(connection, encode_frame(_header("masked_coefficient_reply", phase, position, limb), response),
                   resources)
            if radix and _receive(connection, 1, resources) != b"\x01":
                raise ValueError("client did not accept the radix K reply")
            if final:
                _require_transport_end(connection, resources)
                connection.shutdown(socket.SHUT_WR)
            if raw_bindings is None:
                share = linear._rotate_codes(share, *rotation)
            rotated = _key_layout(share.astype(linear.SHARE_DTYPE))
            if consume is None:
                _send(terminal, encode_frame(_header("rotated_provider_key", phase, position), rotated.tobytes()))
            else:
                _complete_projection_reply(consume, phase, position, rotated, limb)


def _biased_plan(weights, bias, activation_scale, position, *, public_plan=None):
    if public_plan is None:
        rotation, scales, bits, _ = linear._generated_rotation(weights.values, weights.scales, (position,))
    else:
        rotation, scales, bits, _, bias_bound = public_plan
        if not math.isfinite(activation_scale) or activation_scale < GENERATED_SCALE_FLOOR:
            raise ValueError("activation scale falls below the public RoPE floor")
    raw_scale = float(activation_scale) * weights.scales.astype(np.float64)
    encoded_bias = np.rint(bias.astype(np.float64) / raw_scale)
    if not np.all(np.isfinite(encoded_bias)) or np.any(np.abs(encoded_bias) >= MODULUS // 2):
        raise ValueError("trained K bias cannot be safely encoded in the BFV plaintext ring")
    codes = encoded_bias.astype(np.int64)
    if public_plan is not None and np.any(np.abs(codes) > bias_bound):
        raise ValueError("encoded bias exceeds the public RoPE envelope")
    diagonal, cross, partner = rotation
    dot = 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1) + np.abs(codes)
    bound = int(np.max(np.abs(diagonal) * dot + np.abs(cross) * dot[partner]))
    if not 0 < 2 * bound < MODULUS:
        raise ValueError("trained K with bias exceeds its no-wrap BFV range")
    return rotation, scales, bits, codes, bound


def _public_rope_digest(body, weights, schedule):
    digest = sha256(body)
    digest.update(weights.values.tobytes())
    digest.update(weights.scales.astype("<f4", copy=False).tobytes())
    digest.update(json.dumps(schedule, separators=(",", ":")).encode())
    return digest.digest()


def _public_rope_setup(bias, weights, schedule):
    if bias.shape != (CHANNELS,) or bias.dtype.kind != "f" or bias.dtype.itemsize != 4:
        raise ValueError("public RoPE bias must be a float32 lane vector")
    if not np.all(np.isfinite(bias)):
        raise ValueError("public RoPE bias must be finite")
    body = GENERATED_ROPE_PROFILE + bias.astype("<f4", copy=False).tobytes()
    return body + _public_rope_digest(body, weights, schedule)


def _read_public_rope_setup(payload, weights, schedule):
    if len(payload) != PUBLIC_ROPE_BYTES or not payload.startswith(GENERATED_ROPE_PROFILE):
        raise ValueError("invalid public RoPE setup version or length")
    body, binding = payload[:-32], payload[-32:]
    if not compare_digest(_public_rope_digest(body, weights, schedule), binding):
        raise ValueError("public RoPE setup binding mismatch")
    bias = np.frombuffer(body, "<f4", offset=len(GENERATED_ROPE_PROFILE))
    if (weights.values.shape != (CHANNELS, WIDTH) or weights.scales.shape != (CHANNELS,)
            or np.any(~np.isfinite(weights.scales)) or np.any(weights.scales <= 0)
            or np.any(~np.isfinite(bias))):
        raise ValueError("invalid public RoPE setup lanes")
    floor = Fraction(GENERATED_SCALE_FLOOR)
    bounds = [math.ceil(abs(Fraction(float(b))) / (floor * Fraction(float(s))))
              for b, s in zip(bias, weights.scales, strict=True)]
    if max(bounds) >= MODULUS // 2:
        raise ValueError("public RoPE bias envelope exceeds the signed range")
    extra = np.array(bounds, dtype=np.int64)
    return tuple((*linear._generated_rotation(weights.values, weights.scales, (position,),
                                              extra_bound=extra), extra)
                 for _, position in schedule)


def _generated_rope_error(normalized, fp_weights, bias, activation, weights, schedule, plans):
    """Bound float-reference error before launch; keep decomposed maxima local."""
    x = normalized.astype(np.float64)
    w = fp_weights.astype(np.float64)
    quant_x = activation.values.astype(np.float64) * activation.scales[:, None]
    quant_w = weights.values.astype(np.float64) * weights.scales[:, None]
    limit = np.nextafter(127 * activation.scales, np.float32(np.inf))
    if (np.any(~np.isfinite(x)) or np.any(np.abs(x) > limit[:, None])
            or np.any(activation.values == -128)):
        raise ValueError("activation exceeds the public RoPE code envelope")
    activation_error = np.abs(x - quant_x) @ np.abs(w).T
    weight_error = np.abs(quant_x) @ np.abs(w - quant_w).T
    dot_magnitude = np.abs(activation.values.astype(np.int64)) @ np.abs(weights.values.astype(np.int64)).T
    maxima = np.zeros(4)
    for row, ((_, position), (rotation, output_scales, _, codes, _)) in enumerate(zip(schedule, plans, strict=True)):
        diagonal, cross, partner = rotation
        angles = position / linear.QWEN_THETA ** (np.arange(DIM // 2) / (DIM // 2))
        cos = np.tile(np.cos(angles), 2 * HEADS)
        sin = np.tile(np.sin(angles), 2 * HEADS) * np.tile(np.repeat([-1, 1], DIM // 2), HEADS)
        raw_scale = float(activation.scales[row]) * weights.scales.astype(np.float64)
        output_scale = float(activation.scales[row]) * output_scales.reshape(-1)
        bias_error = np.abs(bias - codes * raw_scale)
        magnitude = dot_magnitude[row] + np.abs(codes)
        rotation_error = (np.abs(diagonal.reshape(-1) * output_scale - cos * raw_scale) * magnitude
                          + np.abs(cross.reshape(-1) * output_scale - sin * raw_scale[partner]) * magnitude[partner])
        parts = [np.abs(cos) * e + np.abs(sin) * e[partner]
                 for e in (activation_error[row], weight_error[row], bias_error)]
        maxima = np.maximum(maxima, np.max([*parts, rotation_error], axis=1))
    if not np.all(np.isfinite(maxima)) or maxima.sum() > GENERATED_ERROR_BUDGET:
        raise ValueError("generated RoPE error estimate exceeds its public budget")
    return dict(zip(("activation", "weight", "bias", "rotation"), maxima.tolist(), strict=True))


def _scalar_key_codes(positions, activation, weights, bias, fractions):
    """Independent head/lane, dot-product and bias oracle; no framing or layout reuse."""
    result = np.empty((1, HEADS, len(positions), DIM), dtype=np.int64)
    for row, (position, bits) in enumerate(zip(positions, fractions, strict=True)):
        scale = float(activation.scales[row])
        inputs = activation.values[row].tolist()
        for head in range(HEADS):
            for lane in range(DIM):
                partner = (lane + DIM // 2) % DIM
                first, second = head * DIM + lane, head * DIM + partner
                angle = position / linear.QWEN_THETA ** ((lane % (DIM // 2)) / (DIM // 2))
                cosine, sine = math.cos(angle), math.sin(angle) * (-1 if lane < DIM // 2 else 1)
                unit = 1 << bits
                scales = float(weights.scales[first]), float(weights.scales[second])
                denominator = max(scales)
                expected = 0
                for channel, weight_scale, factor in zip((first, second), scales, (cosine, sine), strict=True):
                    dot = sum(x * w for x, w in zip(inputs, weights.values[channel].tolist(), strict=True))
                    bias_code = round(float(bias[channel]) / (scale * weight_scale))
                    expected += (dot + bias_code) * round(factor * weight_scale / denominator * unit)
                result[0, head, row, lane] = expected
    return result


def _check_oracle(key, positions, activation, weights, bias, fractions, fp_activation, fp_weights):
    expected = _scalar_key_codes(positions, activation, weights, bias, fractions)
    differences = np.argwhere(key != expected)
    if differences.size:
        _, head, row, lane = differences[0]
        raise RuntimeError(f"checkpoint K disagrees with scalar oracle at {(positions[row], head, lane)}")
    fp = (fp_activation.astype(np.float64) @ fp_weights.astype(np.float64).T + bias).reshape(-1, HEADS, DIM)
    angle = np.asarray(positions)[:, None, None] / linear.QWEN_THETA ** (np.arange(DIM // 2) / (DIM // 2))
    left, right = np.split(fp, 2, axis=2)
    fp = np.concatenate((left * np.cos(angle) - right * np.sin(angle),
                         right * np.cos(angle) + left * np.sin(angle)), axis=2)
    packed = key[0].transpose(1, 0, 2).reshape(-1, CHANNELS)
    scale = weights.scales.reshape(HEADS, DIM).astype(np.float64)
    paired_scale = np.maximum(scale, np.roll(scale, DIM // 2, axis=1)).ravel()
    actual = packed * activation.scales[:, None] * paired_scale / np.exp2(fractions)[:, None]
    return float(np.max(np.abs(actual - fp.reshape(-1, CHANNELS))))


def benchmark(resources, *, bounded=False, expected_source_digest=None):
    started = perf_counter()
    if expected_source_digest is not None and not bounded:
        raise ValueError("source digest pin requires bounded checkpoint staging")
    if bounded:
        normalized, fp_weights, bias, accounting = _bounded_checkpoint(expected_source_digest=expected_source_digest)
    else:
        normalized, fp_weights, bias = _checkpoint()
    resources.observe()
    checkpoint_seconds = perf_counter() - started
    return {
        "model": linear.MODEL, "revision": linear.REVISION, "operator": "layer 0 K+bias+RoPE",
        "scope": "Checkpoint-sliced public-weight component. Fixed decode-position token fixture; "
                 "RMSNorm inputs staged locally, no private feedback, resident KV or protected attention. "
                 "Provider never receives token IDs, plaintext activations, activation scales or a secret key. "
                 "Only the trusted terminal opens K, after provider retirement. "
                 "No circuit-privacy, malicious-input, or distributed-OT claim.",
        "token_fixture": TOKENS,
        **_run_projection(normalized, fp_weights, bias, SCHEDULE, resources=resources, owned=bounded),
        **({"bounded_source_staging": accounting, "resource_quote": resource_quote()} if bounded else {}),
        "checkpoint_slice_seconds": checkpoint_seconds,
    }


def _run_projection(normalized, fp_weights, bias, schedule, *, resources=None, owned=False,
                     generated_sinks=None, generated_public_rope=False, generated_raw_plan=None,
                     generated_wide=None, generated_radix=None, generated_radix_value=None):
    if owned and not callable(getattr(coefficient.packing, "pack_lwes_owned", None)):
        raise RuntimeError("owned packing requires the shared pack_lwes_owned API")
    radix = generated_radix is not None
    if generated_radix_value is not None and not radix:
        raise ValueError("generated radix V requires an ordered K/V projection")
    wide = generated_wide is not None or radix
    if radix and (generated_wide is not None or generated_sinks is None or generated_public_rope
                  or resources is None or schedule != SCHEDULE):
        raise ValueError("invalid supervised radix K transport")
    raw_dot = generated_raw_plan is not None or wide
    codebook = getattr(generated_raw_plan, "codebook", None)
    raw_scale = float(generated_raw_plan.input_scale) if generated_raw_plan is not None else None
    if generated_raw_plan is not None and (wide or generated_sinks is None or generated_public_rope or schedule != SCHEDULE[-1:]
                    or normalized.shape != (1, WIDTH)
                    or not math.isfinite(raw_scale) or raw_scale <= 0
                     or (codebook is None and np.any(np.abs(normalized.astype(np.float64)) > 127 * raw_scale))):
        raise ValueError("invalid generated raw dot projection")
    if generated_sinks is not None and (not owned or (not raw_dot and schedule != SCHEDULE)
                                        or (resources is not None and not wide)):
        raise ValueError("generated K consumers require the full owned in-process control")
    if generated_public_rope and not owned:
        raise ValueError("generated public RoPE requires owned packing")

    activation = (None if wide or codebook is not None else
                  quantize_activation_per_row(normalized, bits=8, scales=raw_scale))
    limbs = (None,) * len(schedule)
    bindings = None
    value_bindings = None
    if radix:
        weights, rows = generated_radix
        if generated_radix_value is None:
            bindings, limbs, input_rows, schedule = _radix_k_schedule(weights, rows)
        else:
            kv, limbs, input_rows, schedule = _radix_kv_schedule(generated_radix, generated_radix_value)
            bindings, value_bindings = kv.keys, kv.values
    elif wide:
        weights, rows = generated_wide
        bindings = tuple(binding for binding, _, _ in rows)
        if (generated_sinks is None or generated_public_rope or resources is None or schedule != SCHEDULE
                or tuple((b.phase, b.position) for b in bindings) != schedule
                or bindings[0].codebook is None or bindings[0].codebook.profile != "int8"
                or any((b.plan, b.session, b.request, b.codebook) !=
                       (bindings[0].plan, bindings[0].session, bindings[0].request, bindings[0].codebook)
                       for b in bindings)):
            raise ValueError("invalid supervised generated wide projection")
        limbs = tuple(binding.limbs()[0] for binding in bindings)
        input_rows = tuple(digit for _, _, (digit,) in rows)
        if any(row.shape != (WIDTH,) or row.dtype != np.int8 or row.flags.writeable or np.any(row == -128)
               for row in input_rows):
            raise ValueError("invalid supervised generated wide digits")
    elif codebook is not None:
        input_rows = codebook.encode(normalized)
        limbs = generated_raw_plan.limbs()
        schedule = schedule * len(limbs)
    else:
        input_rows = activation.values
    if not wide:
        weights = quantize_weight_per_row(fp_weights, bits=8)
    if generated_raw_plan is not None:
        generated_raw_plan.validate_weights(weights)
        bindings = (generated_raw_plan,)
    if wide and not radix:
        for binding in bindings:
            binding.validate_weights(weights)
    if (2 * coefficient.DOT_COEFFICIENT >= coefficient.DEGREE
            or 2 * signed_dot_bound(WIDTH, 8, 8) >= MODULUS
            or (not radix and np.any(~np.any(weights.values, axis=1)))):
        raise ValueError("trained coefficient K projection is outside its admitted geometry")
    setup = _public_rope_setup(bias, weights, schedule) if generated_public_rope else None
    public_plans = _read_public_rope_setup(setup, weights, schedule) if setup is not None else (None,) * len(schedule)
    plans = (None if raw_dot else [_biased_plan(weights, bias, a, pos, public_plan=plan)
                                  for a, (_, pos), plan in zip(activation.scales, schedule, public_plans, strict=True)])
    error_quote = (_generated_rope_error(normalized, fp_weights, bias, activation, weights, schedule, plans)
                   if generated_public_rope else None)
    if generated_sinks is not None:
        consume_client, consume_provider = generated_sinks(activation, weights, plans)
    from tenseal import sealapi as seal
    parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
    parameters.set_poly_modulus_degree(coefficient.DEGREE)
    parameters.set_coeff_modulus(seal.CoeffModulus.Create(coefficient.DEGREE, list(coefficient.COEFFICIENT_BITS)))
    parameters.set_plain_modulus(MODULUS)
    local = coefficient._context(seal, parameters)
    keygen = seal.KeyGenerator(local)
    galois = seal.GaloisKeys()
    keygen.create_galois_keys(list(GALOIS_ELEMENTS), galois)
    encryptor, decryptor = seal.Encryptor(local, keygen.secret_key()), seal.Decryptor(local, keygen.secret_key())

    shares, records = [], []
    with ExitStack() as stack:
        if generated_sinks is not None:
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="generated-bfv-provider"))
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="pllm-full-key-client-")))
        connection, child = (stack.enter_context(end) for end in socket.socketpair())
        connection.setblocking(False)
        parameter_frame = coefficient.save_frame(parameters, directory / "parameters", coefficient.PARAMS_BYTES)
        galois_frame = coefficient.save_frame(galois, directory / "galois", coefficient.GALOIS_BYTES)
        if generated_sinks is not None:
            provider_task = worker.submit(
                _provider, child, None, schedule,
                pack_owned=coefficient.packing.pack_lwes_owned, consume=consume_provider,
                public_rope=generated_public_rope, raw_bindings=bindings, limbs=limbs, resources=resources,
                radix=radix, radix_value_bindings=value_bindings,
            )
        else:
            terminal, sender = (stack.enter_context(end) for end in socket.socketpair())
            terminal.setblocking(False)
            fds = (child.fileno(), sender.fileno())
            provider_mode = "--owned-provider" if owned else "--provider"
            if generated_public_rope:
                provider_mode = "--generated-public-rope-provider"
            command = [sys.executable, "-m", "examples.benchmarks.qwen_bumblebee_trained_key",
                       provider_mode, str(fds[0]), str(fds[1]), json.dumps(schedule)]
            if resources is None:
                process = subprocess.Popen(command, pass_fds=fds, stdin=subprocess.DEVNULL)
            else:
                process = resources.launch(subprocess.Popen, command, pass_fds=fds, stdin=subprocess.DEVNULL)
            child.close()
            sender.close()
        try:
            values = weights.values.astype("<i4", copy=False) if radix else weights.values
            _send(connection, values.tobytes() + weights.scales.astype("<f4", copy=False).tobytes(), resources)
            if value_bindings is not None:
                value_weights, _ = generated_radix_value
                _send(connection, value_weights.values.astype("<i4", copy=False).tobytes()
                      + value_weights.scales.astype("<f4", copy=False).tobytes(), resources)
            if setup is not None:
                _send(connection, setup, resources)
            _send(connection, parameter_frame, resources)
            _send(connection, galois_frame, resources)
            for row, ((phase, position), limb) in enumerate(zip(schedule, limbs, strict=True)):
                if resources is not None:
                    resources.check()
                started = perf_counter()
                query = seal.Ciphertext()
                polynomial = _encode_projection_row(lambda plane: coefficient._polynomial(seal, plane), input_rows, row)
                encryptor.encrypt_symmetric(polynomial, query)
                payload = coefficient.save_frame(query, directory / "query", coefficient.CIPHERTEXT_BYTES)
                request = encode_frame(_header("coefficient_query", phase, position, limb), payload)
                _send(connection, request, resources)
                final = radix and row == len(schedule) - 1
                reply = _receive(connection, PREFIX.size + linear.SHARE_HEADER_LIMIT + coefficient.CIPHERTEXT_BYTES,
                                 resources)
                reply_payload = _payload(reply, "masked_coefficient_reply", phase, position,
                                         coefficient.CIPHERTEXT_BYTES, limb)
                client_share, noise = coefficient._decrypt_coefficients(
                    reply_payload, seal, local, decryptor, directory, CHANNELS,
                )
                if wide and noise <= 0:
                    raise RuntimeError("generated wide BFV reply exhausted its noise budget")
                if radix:
                    _send(connection, b"\x01", resources)
                if final:
                    connection.shutdown(socket.SHUT_WR)
                    _require_transport_end(connection, resources)
                if not raw_dot:
                    rotation, _, bits, bias_codes, bound = plans[row]
                    client_share = linear._rotate_codes((client_share + bias_codes) % MODULUS, *rotation)
                rotated = _key_layout(client_share.astype(linear.SHARE_DTYPE))
                terminal_bytes = 0
                if generated_sinks is None:
                    frame = _receive(terminal, PREFIX.size + linear.SHARE_HEADER_LIMIT + SHARE_BYTES, resources)
                    raw = _payload(frame, "rotated_provider_key", phase, position, SHARE_BYTES)
                    shares.append((rotated, np.frombuffer(raw, dtype=linear.SHARE_DTYPE).reshape(rotated.shape)))
                    terminal_bytes = len(frame)
                else:
                    _complete_projection_reply(consume_client, phase, position, rotated, limb)
                records.append({
                    "phase": phase, "position": position, "masked_reply_noise_bits": noise,
                    **({} if raw_dot else {"rotation_fraction_bits": bits, "signed_code_bound_with_bias": bound}),
                    "query_bytes": len(request), "reply_bytes": len(reply), "terminal_only_bytes": terminal_bytes,
                    "local_operator_seconds": perf_counter() - started,
                })
            if generated_sinks is not None:
                provider_task.result(timeout=linear.TIMEOUT)
            elif resources is None:
                process.wait(timeout=linear.TIMEOUT)
            else:
                resources.communicate(process, timeout=linear.TIMEOUT)
            if generated_sinks is None and process.returncode != 0:
                raise RuntimeError("trained K provider did not retire cleanly")
        finally:
            if radix:
                connection.close()
            if generated_sinks is None and resources is None and process.poll() is None:
                process.kill()
                process.wait(timeout=linear.TIMEOUT)

    if generated_sinks is not None:
        stats = {"rows": records, "local_setup_bytes": len(parameter_frame) + len(galois_frame)}
        if radix:
            frames = 1 if value_bindings is None else 2
            stats["framed_bfv_bytes"] = (stats["local_setup_bytes"] + frames * RADIX_WEIGHT_BYTES + (2 + frames) * 4
                                          + sum(r["query_bytes"] + r["reply_bytes"] + 13 for r in records))
            if stats["framed_bfv_bytes"] != _radix_k_wire_quote(limbs, schedule, weight_frames=frames):
                raise RuntimeError("radix K traffic differs from its fixed framing")
        return stats

    # This is the only opening. No reconstructed K is fed into another role or stage.
    if resources is not None:
        resources.begin_terminal()
        resources._scopefull.run(resources._scopefull.records["retire"])
        resources.observe()
    key = np.concatenate([_open_terminal(client, provider) for client, provider in shares], axis=2)
    if np.any(np.abs(key) > np.asarray([plan[4] for plan in plans])[None, None, :, None]):
        raise RuntimeError("terminal K exceeded its no-wrap certificate")
    fp_error = _check_oracle(key, [position for _, position in schedule], activation, weights, bias,
                              [plan[2] for plan in plans], normalized, fp_weights)
    if generated_public_rope and fp_error > GENERATED_ERROR_BUDGET:
        raise RuntimeError("terminal RoPE exceeds the generated accuracy budget")
    if resources is not None:
        resources.observe()
    return {
        "layout": "batch_heads_sequence_feature", "key_shape": key.shape,
        "exact_terminal_codes_checked": key.size, "max_abs_error_vs_float_projection_and_rope": fp_error,
        "plaintext_modulus": MODULUS, "degree": coefficient.DEGREE,
        "coefficient_modulus_bits": coefficient.COEFFICIENT_BITS,
        "pack_automorphisms_per_row": AUTOMORPHISMS, "masked_coefficients_per_row": coefficient.DEGREE,
        "local_setup_bytes": len(parameter_frame) + len(galois_frame),
        "rows": records,
        **({"public_rope_setup_bytes": len(setup), "generated_rope_error_quote": error_quote,
            "generated_rope_error_budget": GENERATED_ERROR_BUDGET} if setup is not None else {}),
    }


def _open_terminal(client, provider):
    if any(share.shape != KEY_SHAPE or share.dtype != linear.SHARE_DTYPE
           or np.any(share >= MODULUS) for share in (client, provider)):
        raise ValueError("invalid trained K additive residues")
    return centered_residues(client.astype(np.int64) + provider, MODULUS)


def main():
    if sys.argv[1:2] in (["--provider"], ["--owned-provider"], ["--generated-public-rope-provider"]):
        _, mode, connection_fd, terminal_fd, encoded = sys.argv
        schedule = tuple(tuple(row) for row in json.loads(encoded))
        if not schedule or schedule != tuple(row for row in SCHEDULE if row in schedule):
            raise ValueError("unsupported public provider schedule")
        pack_owned = None
        if mode != "--provider":
            pack_owned = getattr(coefficient.packing, "pack_lwes_owned", None)
            if not callable(pack_owned):
                raise RuntimeError("owned packing requires the shared pack_lwes_owned API")
        _provider(socket.socket(fileno=int(connection_fd)), socket.socket(fileno=int(terminal_fd)),
                  schedule, pack_owned=pack_owned, public_rope=mode == "--generated-public-rope-provider")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bounded", action="store_true", help="Use bounded checkpoint staging and owned BFV packing")
    parser.add_argument("--expected-source-sha256", type=_source_digest,
                         help="Independently supplied SHA-256 for the bounded K source transcript")
    parser.add_argument("--attest-source", action="store_true",
                        help="Verify publisher files offline and emit only the bounded K source pin and metadata")
    args = parser.parse_args()
    if args.attest_source and (args.bounded or args.expected_source_sha256 is not None):
        parser.error("--attest-source is a separate source-only operation")
    if args.expected_source_sha256 is not None and not args.bounded:
        parser.error("--expected-source-sha256 requires --bounded")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.attest_source:
        quote = resource_quote()
        # Charge full backing plus source staging and 1 MiB stream scratch
        # (CPython file_digest uses a 256 KiB buffer), then the usual margin.
        peak = quote["phase_live_bytes_estimate"]["checkpoint_slice"] + MIB
        policy = _priced_policy(peak + (peak + 3) // 4, quote["host_reserve_bytes"])
        _controlled_report(args.output, policy, lambda _resources: _bounded_checkpoint(
            whole_file_pins=(PUBLISHER_CONFIG_SHA256, PUBLISHER_SHARD_SHA256),
        ))
        print(args.output)
        return
    policy = bounded_resource_policy() if args.bounded else MAPPED_POLICY
    _controlled_report(args.output, policy, lambda resources: benchmark(
        resources, bounded=args.bounded, expected_source_digest=args.expected_source_sha256,
    ))
    print(args.output)


def _controlled_report(path, policy, run):
    resources = ExecutionResourceScope(policy)
    entry = resources._scopefull
    with ExitStack() as staging:
        try:
            resources.start()
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            report = run(resources)
            resources.begin_terminal()
            entry.run(entry.records["retire"])
            document = {
                **report, "complete": True,
                "resource_policy": {
                    **resources.freeze_diagnostics(),
                    "launch_available_bytes": policy.launch_available_bytes,
                    "ongoing_available_bytes": policy.ongoing_available_bytes,
                },
            }
            document = resources._action(entry.records["result"], lambda: document)
            deadline = resources.operation_deadline(30)
            directory = staging.enter_context(TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent))
            sealed = Path(directory) / "report.json"
            stage = _ReportStage(sealed, document, resources, exclusive=True).prepare(resources, deadline)
            resources.publication_eligible(publication=stage)
            stage.publish()
            entry.output = sealed
            resources.finish(publication=stage)
            resources._success_handoff()
        except BaseException as error:
            entry.fail(error)
            raise
        # The final monitor sample and handoff can veto the sealed report.
        # Make the public no-replace link the first action after both succeed.
        os.link(sealed, path)


if __name__ == "__main__":
    main()
