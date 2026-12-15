"""Screen public CKKS polynomials and quote the two-head continuation control."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
from struct import unpack_from
import sys
from time import perf_counter

import numpy as np

from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_refresh_roles import REFRESH_HOST_RESERVE, REFRESH_RSS_CAP, refresh_memory_quote, run_roles
from examples.benchmarks.qwen_ckks_attention_block import block_fixture
from examples.benchmarks.qwen_ckks_backend_residual import CHECKPOINT_TOKENS, SLOTS, TWO_DECODE_SHAPES
from examples.benchmarks.qwen_ckks_qkv import qkv_plan, read_qkv_projections
from examples.benchmarks.qwen_ckks_rms_norm import HIDDEN, pack_rows, read_normalization_inputs
from pllm.runtime.ckks_diagonal_chain import CONTEXT_CKKS_ATOL, FEATURES, mean_centered_attention_context
from pllm.runtime.ckks_mlp import ACTIVATION_SCALE, GATE_RANGE, mlp_projection_diagonals, packed_silu
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE, _INVERSE_RMS, packed_rms_norm
from pllm.runtime.ckks_softmax import polynomial


ROTATION_KEYS = (-32, 1, 4, 32, 64, 256, 512, 2048)
ROTATION_CHAINS = {16: (4,) * 4, 1024: (512,) * 2}
CHECKPOINT_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
# Same revision and SHA-256 pins as gkm_width_audit.py; avoid importing its CLI.
CHECKPOINT_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
CONFIG_SHA256 = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
CHECKPOINT_BYTES = 988_097_824
CHECKPOINT_TENSORS = 290
CHECKPOINT_CONFIG_LIMIT = 16 << 10
CHECKPOINT_HEADER_LIMIT = 1 << 20
CHECKPOINT_READ_LIMIT = 2 << 20  # Covers the widest selected BF16 row block and hash chunks.
WIDTH = 128
KEY_SPOOL_CACHE_ALLOWANCE = 64 << 20
CONTINUATION_LAUNCH_FLOOR = 9_219_061_234
GENERATED_PLAN_RSS_BYTES = 632_799_232
GENERATED_LIVE_RSS_BYTES = 5_573_672_960
# Analytic pre-margin subtotal for the frozen trained 43-bit profile.
TRAINED_LIVE_RSS_BASIS = 5_903_887_144
TRAINED_STAGING_ALLOWANCE = 32 << 20
TRAINED_LIVE_SCRATCH_FLOOR = 3 << 30
# Retain the original admission allowance for the two copies of the plan.
TRAINED_PLAN_COPY_RESERVE = 72  # Two 6-byte doubling records per phase, two copies.


@dataclass(frozen=True)
class PostRmsProfile:
    identity: str
    gain: int
    epsilon: float = 1e-6
    width: int = WIDTH
    row_stride: int = 32

    def binding(self):
        low, high = SCALED_ENERGY_RANGE
        return {
            "identity": self.identity, "gain": self.gain, "epsilon": self.epsilon,
            "width": self.width, "row_stride": self.row_stride, "slots": SLOTS,
            "scaled_energy": [low, high], "degree": len(_INVERSE_RMS) - 1,
        }

    def require_energy(self, energy):
        scaled = energy * self.gain**2
        low, high = SCALED_ENERGY_RANGE
        if not np.all((scaled >= low) & (scaled <= high)):
            raise ValueError("post-attention residual exceeds the fixed RMS energy profile")
        return scaled


GENERATED_POST_RMS = PostRmsProfile("openfhe-post-rms/generated-v1", 64)
TRAINED_POST_RMS = PostRmsProfile("openfhe-post-rms/checkpoint-v1", 16)


def key_spool_quote(key_bytes, phases):
    def physical_rotations(plan):
        return {step for rotation in plan["logical_rotations"]
                for step in ROTATION_CHAINS.get(rotation, (rotation,))}

    previous = set()
    counts = []
    imports = 0
    relin = "relin"
    for phase in phases:
        stages = (
            physical_rotations(phase["input_norm"]) | {relin},
            {4, 32},
            {-32, 1, 4, 2048},
            physical_rotations(phase["attention"]) | {32, 256, relin},
            physical_rotations(phase["post_attention_norm"]) | physical_rotations(phase["silu"]) | {32, 256, relin},
        )
        counts.append([len(stage) for stage in stages])
        for stage in stages:
            imports += len(stage - previous)
            previous = stage
    records = len(ROTATION_KEYS) + 1
    return {
        "coefficient_bytes_on_disk": records * key_bytes,
        "pipe_binding_bytes": records * (8 + 32 + 32),
        "read_bytes": imports * key_bytes,
        "reload_bytes": (imports - records) * key_bytes,
        "cache_allowance_bytes": (
            KEY_SPOOL_CACHE_ALLOWANCE if sys.platform == "darwin" else key_bytes + KEY_SPOOL_CACHE_ALLOWANCE
        ),
        "stage_key_counts": counts,
    }


class RoundedArithmetic:
    """Slotwise rounding surrogate; this deliberately omits RLWE noise and FFT error."""

    def __init__(self, bits):
        self.scale = 2.0**bits

    def encode(self, values):
        return np.rint(np.asarray(values) * self.scale) / self.scale

    def negate(self, value):
        return -value

    def add(self, left, right):
        return self.encode(left + right)

    def add_plain(self, left, right):
        return self.add(left, self.encode(right))

    def multiply(self, left, right):
        return self.encode(left * right)

    def multiply_plain(self, left, right):
        return self.multiply(left, self.encode(right))


def screen(bits):
    arithmetic = RoundedArithmetic(bits)
    coordinates = np.linspace(-1, 1, 65_537)
    low, high = SCALED_ENERGY_RANGE
    energy = ((high - low) * coordinates + high + low) / 2
    inverse = polynomial(arithmetic, arithmetic.encode(coordinates), _INVERSE_RMS)
    gate = coordinates * GATE_RANGE
    activation = ACTIVATION_SCALE * packed_silu(arithmetic, arithmetic.encode(coordinates))
    rounded_zero = packed_silu(arithmetic, arithmetic.encode(0.0))
    return {
        "bits_per_slot": bits,
        "inverse_rms_max_abs_error": float(np.max(np.abs(inverse - energy**-0.5))),
        "silu_max_abs_error": float(np.max(np.abs(activation - gate / (1 + np.exp(-gate))))),
        "silu_zero": float(rounded_zero),
    }


def _schedule_quote(plan, output, *, retained_inputs=()):
    steps = [unpack_from("<HHH", record) for record in plan.records]
    inputs = len(plan.towers) - len(steps)
    operands = [(left, rhs) if op in (0, 1) else (left,) for op, left, rhs in steps]
    uses = Counter(operand for step in operands for operand in step)
    # A caller-owned input stays resident after its last packed operation.
    uses.update(retained_inputs)
    live = sum(plan.towers[:inputs])
    peak = live
    for tower_count, step in zip(plan.towers[inputs:], operands, strict=True):
        live += tower_count
        peak = max(peak, live)
        for operand in step:
            uses[operand] -= 1
            if uses[operand] == 0:
                live -= plan.towers[operand]
    rotations = sorted({rhs for op, _, rhs in steps if op == 5})
    return {
        "input_towers": plan.towers[:inputs],
        "output_towers": plan.towers[output],
        "live_towers": peak,
        "plan_bytes": 2 + sum(map(len, plan.records)),
        "operations": len(steps),
        "logical_rotations": rotations,
    }


def post_plan(towers, gamma, rows, profile):
    if np.shape(gamma) != (profile.width,) or profile.width * profile.row_stride != SLOTS:
        raise ValueError("post-RMS gamma or slot geometry differs from the bound profile")
    post = PackedSchedule(SLOTS, towers, unary=True)
    output = packed_rms_norm(
        post, 0, gamma, active_rows=rows, row_stride=profile.row_stride, epsilon=profile.epsilon,
        input_gain=profile.gain, rotation_keys=ROTATION_KEYS,
    )
    return post, output


def _post_plan_digest(encoded):
    # The last plaintext vector contains model gamma, not profile constants.
    return hashlib.sha256(encoded[:-8 * SLOTS]).hexdigest()


def quote_control(scale_bits, *, trained=False):
    q = {43: 53, 42: 54}[scale_bits]
    profile = TRAINED_POST_RMS if trained else GENERATED_POST_RMS
    phases = []
    for phase, (rows, prefix) in enumerate(TWO_DECODE_SHAPES):
        norm = PackedSchedule(SLOTS, q, unary=True)
        norm_out = packed_rms_norm(
            norm, 0, np.ones(896), active_rows=rows, row_stride=4, epsilon=1e-6,
            input_gain=64, rotation_keys=ROTATION_KEYS,
        )
        attention = PackedSchedule(SLOTS, norm.towers[norm_out] - 2, value_towers=q - 30)
        context = mean_centered_attention_context(
            attention, 0, 1, 2, ordinal=phase, shapes=TWO_DECODE_SHAPES,
        )
        post, post_out = post_plan(attention.towers[context] - 1, np.ones(WIDTH), rows, profile)
        post_bytes = post.encode(post_out, output_towers=10)
        silu = PackedSchedule(SLOTS, post.towers[post_out] - 1, unary=True)
        activation = packed_silu(silu, 0)
        phases.append({
            "rows": rows, "prefix": prefix,
            "input_norm": _schedule_quote(norm, norm_out),
            "attention": _schedule_quote(attention, context),
            "post_attention_norm": _schedule_quote(post, post_out),
            "post_rms_profile_sha256": _post_plan_digest(post_bytes),
            "silu": _schedule_quote(silu, activation),
            "terminal_towers": silu.towers[activation] - 2,
        })

    mib = 1 << 20
    bytes_per_tower = (1 << 17) * 8
    key_bytes = 4 * (q + 20) * bytes_per_tower
    table_bytes = (
        8 * (2 * 1024**2 * sum(rows for rows, _ in TWO_DECODE_SHAPES)
             + 2 * SLOTS * len(phases) + 2 * 64 * 128 + 3 * 128**2)
        + sum(phase[stage]["plan_bytes"] for phase in phases for stage in ("input_norm", "attention", "post_attention_norm"))
        + phases[0]["silu"]["plan_bytes"]
    )
    # Input RMSNorm dominates liveness. Retain two prior terminal outputs and
    # one resident K/V group, as well as a full-basis ingress frame allowance.
    max_live_towers = (
        max(phase["input_norm"]["live_towers"] for phase in phases)
        + 2 * phases[0]["terminal_towers"] + (q - 11) + (q - 30) + q
    )
    owners = {
        "public_contexts_and_tables": 640 * mib,  # Two no-key peak RSS readings, rounded up.
        "driver_runtime": 128 * mib,
    }
    # The client finishes emitting and drops the last key before encrypting
    # its first operand. The evaluator cannot enter the graph before then.
    phase_owners = {
        "key_import": {
            "client_streamed_key": key_bytes,
            "client_keygen_and_ordinary_key_scratch": 512 * mib,
        },
        "evaluation": {
            "evaluator_keys_at_max_stage": 7 * key_bytes,
            "live_ciphertext_coefficients": 2 * max_live_towers * bytes_per_tower,
            "evaluator_hybrid_digits_and_accumulators": key_bytes,
            "evaluator_alignment_encoding_and_thread_scratch": 416 * mib,
            "client_ingress_encryption_and_secret_key": 320 * mib,
        },
    }
    ingress_and_reply_allowance = 2 * mib
    phase_peak = max(sum(stage.values()) for stage in phase_owners.values())
    spool = key_spool_quote(key_bytes, phases)
    memory = refresh_memory_quote(
        sum(owners.values()) + phase_peak,
        2 * table_bytes + ingress_and_reply_allowance + (TRAINED_PLAN_COPY_RESERVE if trained else 0),
    )
    memory["launch_available_bytes"] = max(
        CONTINUATION_LAUNCH_FLOOR, memory["launch_available_bytes"] + spool["cache_allowance_bytes"],
    )
    return {
        "scope": "proposed local native control; analytic memory estimate, not sampled execution",
        "scale_bits": scale_bits,
        "query_heads": 2, "kv_heads": 1, "head_width": 64, "client_threads": 1, "evaluator_thread_limit": 4,
        "embedding_width": 896, "residual_width": 128, "intermediate_width": 128,
        "token_ids": CHECKPOINT_TOKENS,
        "rotation_keys": ROTATION_KEYS, "rotation_chains": ROTATION_CHAINS, "relinearization_keys": 1,
        "coefficient_bytes_per_key": key_bytes, "bootstrap_table_bytes": 0,
        "key_spool": spool,
        "public_plan_bytes": table_bytes, "post_rms_profile": profile.binding(),
        "max_live_towers_allowance": max_live_towers,
        "common_owners_bytes": owners, "phase_owners_bytes": phase_owners,
        "memory": memory,
        "phases": phases,
    }


def _checkpoint_inventory(checkpoint):
    shards = set()
    with os.scandir(checkpoint) as entries:
        for count, entry in enumerate(entries, start=1):
            if count > 64:
                raise ValueError("checkpoint inventory exceeds 64 entries")
            if entry.name.endswith((".safetensors", ".safetensors.index.json")):
                shards.add(entry.name)
    if shards != {"model.safetensors"}:
        raise ValueError("checkpoint staging requires a single unindexed Safetensors file")


@contextmanager
def _locked_checkpoint_reader(checkpoint, resources, *, require_launch_headroom=False):
    from pllm.runtime import checkpoint_shards, source_io

    def open_source(stack, name, maximum, *, exact=False):
        path = checkpoint / name
        resources.check()
        identity = source_io._checkpoint_identity(path)
        size = identity[9]
        if not 0 < size <= maximum or (exact and size != maximum):
            raise ValueError(f"checkpoint {name} size differs from the pinned bounds")
        # Local HF snapshots may use symlinks. Bind both the snapshot entry
        # and the opened regular file for hashing and every subsequent read.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        stack.callback(os.close, fd)

        def check_identity():
            if (source_io._stat_identity(os.fstat(fd)) != identity[6:]
                    or source_io._checkpoint_identity(path) != identity):
                raise ValueError(f"checkpoint {name} identity changed")

        def read_range(offset, size_to_read):
            resources.check()
            if offset < 0 or not 0 < size_to_read <= min(CHECKPOINT_READ_LIMIT, size - offset):
                raise ValueError(f"checkpoint {name} read exceeds its bounds")
            check_identity()
            raw = os.pread(fd, size_to_read, offset)
            if len(raw) != size_to_read:
                raise ValueError(f"checkpoint {name} short read")
            check_identity()
            resources.check()
            return raw

        return size, read_range, check_identity

    resources.check()
    if require_launch_headroom:
        resources.observe(launch=True)
    _checkpoint_inventory(checkpoint)
    with ExitStack() as files:
        config_size, config_range, check_config = open_source(files, "config.json", CHECKPOINT_CONFIG_LIMIT)
        config_bytes = config_range(0, config_size)
        if hashlib.sha256(config_bytes).hexdigest() != CONFIG_SHA256:
            raise ValueError("checkpoint config.json SHA-256 differs from the pin")
        config = source_io._checkpoint_json(config_bytes, "checkpoint config")
        fields = ("model_type", "hidden_size", "num_attention_heads", "num_key_value_heads",
                  "vocab_size", "num_hidden_layers", "rope_theta", "rms_norm_eps")
        if (tuple(config.get(key) for key in fields) != ("qwen2", HIDDEN, 14, 2, 151936, 24, 1e6, 1e-6)
                or config.get("rope_scaling") or config.get("head_dim", FEATURES) != FEATURES):
            raise ValueError("checkpoint differs from the pinned Qwen head profile")

        size, shard_range, check_shard = open_source(files, "model.safetensors", CHECKPOINT_BYTES, exact=True)
        digest = hashlib.sha256()
        for offset in range(0, size, CHECKPOINT_READ_LIMIT):
            digest.update(shard_range(offset, min(CHECKPOINT_READ_LIMIT, size - offset)))
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("checkpoint model.safetensors SHA-256 differs from the pin")

        specs = checkpoint_shards.parse_shards(
            [("model.safetensors", size)], file_size=lambda extent: extent,
            read_range=lambda _name, _entry, offset, count: shard_range(offset, count), read_index=None,
            parse_json=lambda raw, label, _limit: source_io._checkpoint_json(raw, label),
            validate_shape=lambda _key, shape: prod(shape) <= size // 2,
            tensor_count=CHECKPOINT_TENSORS, max_rank=2, header_limit=CHECKPOINT_HEADER_LIMIT,
            metadata_limit=CHECKPOINT_HEADER_LIMIT, fail=ValueError,
        )
        bf16 = checkpoint_shards.FLOAT_DTYPES["BF16"]

        def read(key, shape, selection, *, preserve_bf16=False):
            spec = specs.get(key)
            if spec is None or spec[1:3] != (shape, "BF16"):
                raise ValueError(f"checkpoint {key} differs from the admitted tensor profile")
            start, stop, step = selection.indices(shape[0])
            if step != 1 or start >= stop:
                raise ValueError("checkpoint requires a nonempty contiguous BF16 row slice")
            row_bytes = prod(shape[1:]) * bf16.itemsize
            raw = shard_range(spec[3] + start * row_bytes, (stop - start) * row_bytes)
            block = np.frombuffer(raw, dtype=bf16).reshape((stop - start, *shape[1:]))
            return block if preserve_bf16 else block.astype(np.float32)

        yield config, read
        _checkpoint_inventory(checkpoint)
        check_config()
        check_shard()
        resources.check()


def _trained_weights(checkpoint, resources):
    if resources is None:
        raise ValueError("trained continuation requires shared resource supervision")
    if checkpoint.name != CHECKPOINT_REVISION:
        raise ValueError(f"expected local snapshot {CHECKPOINT_REVISION}")
    intermediate = 4864
    selected = slice(WIDTH)
    with _locked_checkpoint_reader(checkpoint, resources) as (config, read):
        if config.get("intermediate_size") != intermediate:
            raise ValueError("checkpoint differs from the Qwen intermediate width")
        embeddings, gamma = read_normalization_inputs(read)
        projections = read_qkv_projections(read, 2, 1)
        output = read("model.layers.0.self_attn.o_proj.weight", (HIDDEN, HIDDEN), selected)[:, selected].copy()
        post_gamma = read("model.layers.0.post_attention_layernorm.weight", (HIDDEN,), selected)
        mlp = tuple(
            read(f"model.layers.0.mlp.{name}_proj.weight", shape, selected)[:, selected].copy()
            for name, shape in (("gate", (intermediate, HIDDEN)), ("up", (intermediate, HIDDEN)),
                                ("down", (HIDDEN, intermediate)))
        )
    return (embeddings, gamma, projections, output, post_gamma, mlp,
             config["rms_norm_eps"], config["rope_theta"])


def _generated_weights():
    rng = np.random.default_rng(1043)
    embeddings = rng.choice((-1 / 64, 1 / 64), size=(TWO_DECODE_SHAPES[-1][1], HIDDEN))
    projections = []
    for width in (WIDTH, FEATURES, FEATURES):
        matrix = np.zeros((width, HIDDEN))
        matrix[np.arange(width), np.arange(width)] = 0.125
        projections.append((matrix, np.linspace(-0.01, 0.01, width)))
    identity = np.eye(WIDTH)
    output = (identity + np.roll(identity, 1, axis=1) / 4) / 64
    mlp = (identity / 4, np.roll(identity, 9, axis=1) / 8, np.roll(identity, 3, axis=1) / 4)
    return embeddings, np.ones(HIDDEN), projections, output, np.ones(WIDTH), mlp, 1e-6, 1e6


def continuation_fixture(checkpoint=None, *, resources=None):
    staged = _trained_weights(checkpoint, resources) if checkpoint is not None else _generated_weights()
    embeddings, gamma, projections, output, post_gamma, mlp, epsilon, theta = staged
    profile = TRAINED_POST_RMS if checkpoint is not None else GENERATED_POST_RMS
    if epsilon != profile.epsilon:
        raise ValueError("post-RMS epsilon differs from the bound profile")
    qkv_plan_bytes, qkv = qkv_plan(
        embeddings, gamma, projections, epsilon, theta, input_towers=53, attention_layout=True,
        norm_rotation_keys=ROTATION_KEYS,
    )
    q, k, v = (values.reshape(len(values), -1, FEATURES) for values in qkv)
    residuals, attention_plan, attention_reference = block_fixture(
        (q, k, v), embeddings[:, :WIDTH], output, evaluator_centered=True,
        composed_attention=True, continuation=True,
    )
    parts, expected = [], []
    active_energy, active_gate = [], []
    for phase, (rows, _) in enumerate(TWO_DECODE_SHAPES):
        post, result = post_plan(19, post_gamma, rows, profile)
        parts.append(post.encode(result, output_towers=10))
        residual = attention_reference[phase, 0, 0].reshape(WIDTH, -1)[:, :rows].T
        energy = np.mean(residual**2, axis=1, keepdims=True) + epsilon
        scaled_energy = profile.require_energy(energy)
        normalized = residual / np.sqrt(energy) * post_gamma
        gate, up = (normalized @ weight.T for weight in mlp[:2])
        if not np.all(np.abs(gate) <= GATE_RANGE):
            raise ValueError("post-attention gate exceeds the fixed SiLU profile")
        delta = (gate / (1 + np.exp(-gate)) * up) @ mlp[2].T
        packed = np.zeros((WIDTH, SLOTS // WIDTH))
        packed[:, :rows] = (residual + delta).T
        expected.append(packed.ravel())
        active_energy.extend(scaled_energy.ravel())
        active_gate.append(float(np.max(np.abs(gate))))
    silu = PackedSchedule(SLOTS, 9, unary=True)
    parts.append(silu.encode(packed_silu(silu, 0), output_towers=4))
    parts.extend(table.astype("<f8").tobytes() for table in mlp_projection_diagonals(*mlp, WIDTH, 8))
    plan = b"".join((attention_plan, qkv_plan_bytes, *parts))
    tiles = np.frombuffer(residuals, dtype="<f8").reshape(len(TWO_DECODE_SHAPES), SLOTS)
    inputs = [pack_rows(embeddings[prefix - rows:prefix]) for rows, prefix in TWO_DECODE_SHAPES]
    fixture = np.stack((inputs, tiles), axis=1).astype("<f8", copy=False).tobytes()
    staging = None if checkpoint is None else {
        "checkpoint_revision": CHECKPOINT_REVISION,
        "config_sha256": CONFIG_SHA256,
        "weights_sha256": CHECKPOINT_SHA256,
        "weights_bytes": CHECKPOINT_BYTES,
    }
    return fixture, plan, np.asarray(expected), staging, {
        "post_norm_gain": profile.gain, "post_rms_profile": profile.binding(),
        "packed_plan_sha256": hashlib.sha256(plan).hexdigest(),
        "scaled_post_norm_energy": [float(min(active_energy)), float(max(active_energy))],
        "maximum_abs_gate_per_phase": active_gate,
    }


def _admit_fixture(quote, checkpoint, resources):
    fixture, plan, expected, staging, ranges = continuation_fixture(checkpoint, resources=resources)
    if len(plan) != quote["public_plan_bytes"]:
        raise ValueError("native plan bytes differ from the exact quote")
    if ranges["post_rms_profile"] != quote["post_rms_profile"]:
        raise ValueError("post-RMS profile differs from the bound quote")
    phases = quote["phases"]
    end = len(plan) - phases[0]["silu"]["plan_bytes"] - 3 * WIDTH**2 * 8
    for phase in reversed(phases):
        start = end - phase["post_attention_norm"]["plan_bytes"]
        if _post_plan_digest(memoryview(plan)[start:end]) != phase["post_rms_profile_sha256"]:
            raise ValueError("packed post-RMS program differs from the bound quote")
        end = start
    if hashlib.sha256(plan).hexdigest() != ranges["packed_plan_sha256"]:
        raise ValueError("packed plan differs from its staged digest")
    if expected.shape != (len(TWO_DECODE_SHAPES), SLOTS) or not np.all(np.isfinite(expected)):
        raise ValueError("continuation oracle geometry or nonfinite values violate the bound profile")
    if resources is not None:
        resources.check()
    return fixture, plan, expected, staging, ranges


def _measure_checkpoint_plan(checkpoint, resources):
    start = perf_counter()
    quote = quote_control(43, trained=True)
    resources.observe()
    fixture, plan, expected, staging, ranges = _admit_fixture(quote, checkpoint, resources)
    return {
        "scope": "trained checkpoint and clear plan admission only; no native roles or encrypted parity",
        "fixture_bytes": len(fixture), "public_plan_bytes": len(plan),
        "oracle_slots_per_phase": expected.shape[1],
        "oracle_phases": len(expected),
        "ranges": ranges, "staging": staging,
        "elapsed_seconds": perf_counter() - start,
    }


def trained_continuation_quote(*, live):
    # Same shapes and packed arrays for generated and trained. Allow extra
    # process RSS for bounded reads, BF16 conversion, and tensor metadata.
    basis = GENERATED_PLAN_RSS_BYTES
    if live:
        basis = max(GENERATED_LIVE_RSS_BYTES, TRAINED_LIVE_RSS_BASIS)
    quote = refresh_memory_quote(basis, TRAINED_STAGING_ALLOWANCE)
    # Charge the whole shard conservatively as possible file cache; no full
    # shard mapping enters the sliced loader's process allocations.
    quote["checkpoint_cache_bytes"] = CHECKPOINT_BYTES + CHECKPOINT_CONFIG_LIMIT
    quote["key_spool_cache_bytes"] = KEY_SPOOL_CACHE_ALLOWANCE if live else 0
    quote["launch_available_bytes"] += quote["checkpoint_cache_bytes"] + quote["key_spool_cache_bytes"]
    if live:
        quote["launch_available_bytes"] = max(quote["launch_available_bytes"], CONTINUATION_LAUNCH_FLOOR)
    quote["minimum_scratch_disk_bytes"] = TRAINED_LIVE_SCRATCH_FLOOR if live else 0
    return quote


def trained_delayed_q54_feasibility(generated_candidate, *, evaluator_threads=1, wan=False, rms_rescale=1):
    """Price the known costs of a prospective refined 4/1/1 arm on Darwin.

    Default to the generated Mode 8 sizing control. Set ``rms_rescale=4``
    with the pinned generated K4 PRE64 candidate to price that profile.
    This calculation consumes no trained operands, samples no host state,
    and cannot admit execution.
    """
    # fixed_upstream also uses the continuation quote helpers.
    from examples.benchmarks import openfhe_fixed_upstream as upstream
    from pllm.runtime._fss_resource_policy import trained_resource_policy

    if type(evaluator_threads) is not int or evaluator_threads != 1:
        raise ValueError("trained delayed Q54 is priced only for one evaluator thread")
    if type(rms_rescale) is not int or rms_rescale not in (1, 4):
        raise ValueError("trained delayed Q54 requires RMS rescale 1 or 4")
    k4 = rms_rescale == 4
    if k4:
        if type(generated_candidate) is not upstream._Candidate:
            raise ValueError("trained delayed Q54 K4 requires the pinned generated candidate")
        generated = upstream._generated_k4_continuation_quote(generated_candidate, wan=wan)
        prequote = upstream._k4_delayed_memory_prequote(wan=wan)
        if generated["preparation"] != upstream._delayed_preparation_quote(wan=wan, rms_rescale=4):
            raise ValueError("generated delayed Q54 K4 preparation differs from the reviewed baseline")
    else:
        generated = upstream._delayed_attention_quote(generated_candidate, wan=wan)
        prequote = upstream._delayed_live_memory_prequote(wan=wan)
    if generated["memory"] != prequote:
        raise ValueError("generated delayed Q54 sizing differs from the reviewed baseline")

    policy = trained_resource_policy()
    prep = trained_continuation_quote(live=False)
    live = trained_continuation_quote(live=True)
    phases = {}
    for name, baseline, trained in (
        ("preparation", generated["preparation"]["memory"], prep),
        ("live", generated["memory"], live),
    ):
        # Preparation and live roles are serial only if temporary owners retire
        # at handoff. Live already includes plan/fixture copies, retained
        # comparison and assessment buffers, all nine replies, and concurrent
        # client/evaluator work. Keep trained staging and shard cache charged
        # through live; descriptor closure alone need not clear file cache.
        # Legacy trained live basis already includes its packed payload.
        # Compare full pre-staging subtotals to avoid charging it twice.
        baseline_payload = baseline["payload_allowance_bytes"]
        subtotal = max(baseline["rss_basis_bytes"] + baseline_payload, trained["rss_basis_bytes"])
        basis = subtotal - baseline_payload
        staging = trained["payload_allowance_bytes"]
        payload = baseline_payload + staging
        memory = refresh_memory_quote(basis, payload)
        peak = memory["estimated_peak_bytes"]
        cache = trained["checkpoint_cache_bytes"] + trained["key_spool_cache_bytes"]
        # Keep the 16 GiB ongoing floor available after these allocations.
        headroom = policy.ongoing_available_bytes + peak + cache
        phases[name] = {
            "rss_basis_bytes": basis,
            "generated_payload_bytes": baseline_payload,
            "trained_staging_bytes": staging,
            "rss_margin_bytes": peak - basis - payload,
            "estimated_peak_rss_bytes": peak,
            "rss_room_bytes": policy.aggregate_rss_bytes - peak,
            # Invert the rounded-up 25% margin before pricing extra owners.
            "additional_rss_before_margin_bytes": 4 * policy.aggregate_rss_bytes // 5 - basis - payload,
            "checkpoint_cache_bytes": trained["checkpoint_cache_bytes"],
            "key_spool_cache_bytes": trained["key_spool_cache_bytes"],
            "availability_before_phase_bytes": headroom,
        }

    # If key-spool cache control cannot be established, price potential
    # residency of the entire key file, in place of the 64 MiB allowance.
    live_phase = phases["live"]
    full_key_cache = generated["key_spool"]["coefficient_bytes_on_disk"]
    full_cache_headroom = (live_phase["availability_before_phase_bytes"]
                           - live_phase["key_spool_cache_bytes"] + full_key_cache)
    launch = max(policy.launch_available_bytes, *(p["availability_before_phase_bytes"] for p in phases.values()))
    scratch = generated["conservative_disk_bytes"]
    scratch_floor = live["minimum_scratch_disk_bytes"]
    quote = {
        "scope": "trained refined delayed Q54 4/1/1; CPU-only planning lower bound",
        "admission_eligible": False,
        "evaluator_threads": evaluator_threads,
        "wan": wan,
        "trained_policy": policy,
        "required_pressure": "normal",
        "phases": phases,
        "live_comparison_bytes_in_payload": sum(generated["client_comparison_bytes"].values()),
        "minimum_launch_availability_bytes": launch,
        "launch_shortfall_at_policy_floor_bytes": launch - policy.launch_available_bytes,
        "minimum_launch_with_full_key_cache_bytes": max(launch, full_cache_headroom),
        "generated_scratch_reference_bytes": scratch,
        "minimum_scratch_bytes": max(scratch_floor, scratch),
        "scratch_room_at_policy_floor_bytes": max(0, scratch_floor - scratch),
        "required_evidence": (
            "Exact refined preparation and live allocation peaks, including native keys, ciphertext owners,"
            " remapped plans, allocator scratch, transport and assessment.",
            "Retirement of preparation temporaries before live roles, with retained buffers priced at handoff.",
            "Exact refined scratch and spool lifetimes, and bounded key-spool cache for the lower launch estimate.",
            "Supervised qualification of the exact generated route and separate trained entry review and release.",
        ),
    }
    if k4:
        # Comparison owners are already in the generated payload; native
        # reply staging is in the common slot workspace. Listing both here
        # does not add either to the combined peak.
        quote.update(
            scope="trained refined delayed Q54 K4 PRE64 4/1/1; CPU-only planning lower bound",
            rms_rescale=rms_rescale,
            client_comparison_bytes=generated["client_comparison_bytes"],
            client_reply_staging_bytes=generated["client_reply_staging_bytes"],
            full_key_spool_cache_bytes=full_key_cache,
            generated_staged_disk_bytes=generated["disk_bytes"],
            transport=generated["transport"],
            unpriced=generated["unpriced"] + (
                "Trained K4 replay, trained-only live owners beyond the retained allowances, and trained numeric parity.",
                "Overlap if preparation temporaries do not retire and additional on-disk artifact copies.",
            ),
        )
    return quote


def ckks_resource_policy(quote):
    from pllm._benchmark_contract import BenchmarkResourcePolicy
    from pllm.runtime.host_swap import AVAILABLE_SOURCE

    return BenchmarkResourcePolicy(
        launch_available_bytes=quote["launch_available_bytes"],
        ongoing_available_bytes=quote["host_reserve_bytes"],
        aggregate_rss_bytes=REFRESH_RSS_CAP,
        allowed_swap_growth_bytes=0,
        interval_seconds=0.1,
        availability_identity=AVAILABLE_SOURCE,
    )


def _measure_live_control(probe, checkpoint, timeout, *, evaluator_threads, resources=None):
    start = perf_counter()
    quote = quote_control(43, trained=checkpoint is not None)
    disk_floor = quote["key_spool"]["coefficient_bytes_on_disk"]
    if checkpoint is not None:
        memory = quote["memory"]
        if memory["rss_basis_bytes"] + memory["payload_allowance_bytes"] != TRAINED_LIVE_RSS_BASIS:
            raise ValueError("materialized continuation quote differs from its trained admission basis")
        resources.observe()
        # Include the temporary packed-plan copy and filesystem slack.
        disk_floor = max(disk_floor, TRAINED_LIVE_SCRATCH_FLOOR)
    if shutil.disk_usage(os.environ.get("TMPDIR", "/tmp")).free < disk_floor:
        raise ValueError("insufficient temporary disk space for continuation evaluation keys")
    fixture, plan, expected, staging, ranges = _admit_fixture(quote, checkpoint, resources)
    memory = {}
    output = run_roles(
        probe, fixture, packed_plan=plan, resident_kv=True, two_decodes=True, attention_block=(2, 1),
        evaluator_centered=True, composed_attention=True, continuation_quote=quote["memory"],
        continuation_evaluator_threads=evaluator_threads, timeout=timeout, resource_report=memory, resources=resources,
    )
    if resources is not None:
        resources.check()
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    errors = np.max(np.abs(actual - expected), axis=1)
    if not np.all(errors <= CONTEXT_CKKS_ATOL):
        raise ValueError(f"encrypted continuation differs from float64 softmax/SwiGLU: {errors.tolist()}")
    return {
        "scope": "local trained slices" if checkpoint is not None else "local generated sparse weights, full native geometry",
        "checked_terminal_slots": actual.size,
        "requested_evaluator_threads": evaluator_threads,
        "maximum_abs_error_per_phase": errors.tolist(),
        "ranges": ranges, "staging": staging,
        **({"memory": memory} if resources is None else {}),
        "elapsed_seconds": perf_counter() - start,
    }


def _encode_report(report):
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def supervise_ckks_control(measure, quote, *, stage_report=None, deadline=None):
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    resources = ExecutionResourceScope(ckks_resource_policy(quote))
    entry = resources._scopefull
    try:
        if deadline is not None:
            resources.command_deadline = deadline
        resources.start()
        report = measure(resources)
        # Keep the exact stdout text private until final resource acceptance.
        resources.begin_terminal()
        entry.run(entry.records["retire"])
        report["resource_quote"] = quote
        report["resource_policy"] = resources.freeze_diagnostics()
        staged = resources._action(
            entry.records["result"], lambda: report if stage_report is None else stage_report(report),
        )
        resources.publication_eligible()
        resources.finish()
        resources._success_handoff()
    except BaseException as exc:
        cleanup_returned = False
        try:
            entry.fail(exc)
            cleanup_returned = True
        except BaseException:
            pass  # Preserve the original error even if cleanup is interrupted.
        if entry.isolated_launch_attempted or getattr(entry, "exact_launch_attempted", False):
            prefix = "pllm.ckks_failure_custody.v1 "
            try:
                state, evidence = entry._failure_custody(cleanup_returned=cleanup_returned)
                line = prefix + json.dumps({"state": state, "cleanup_returned": cleanup_returned,
                                            "evidence": evidence}, separators=(",", ":"), allow_nan=False) + "\n"
                if len(line) > 4096:
                    raise ValueError("custody diagnostic exceeds its bound")
            except BaseException:
                line = prefix + '{"state":"UNKNOWN","cleanup_returned":' + (
                    "true" if cleanup_returned else "false") + ',"evidence":null}\n'
            try:
                sys.stderr.write(line)
            except BaseException:
                pass  # Never retry a failed or partial write.
        raise
    if deadline is not None:
        resources.remaining(deadline)
    return staged


def _supervise_trained(measure, *, live, stage_report=None):
    return supervise_ckks_control(measure, trained_continuation_quote(live=live), stage_report=stage_report)


def _trained_live_control(probe, checkpoint, timeout, *, evaluator_threads, stage_report=None):
    if evaluator_threads != 1:
        raise ValueError("trained continuation is priced only for one evaluator thread")
    return _supervise_trained(lambda resources: _measure_live_control(
        probe, checkpoint, timeout, evaluator_threads=evaluator_threads, resources=resources,
    ), live=True, stage_report=stage_report)


def live_control(probe, checkpoint, timeout, *, evaluator_threads=4):
    if checkpoint is None:
        return _measure_live_control(probe, checkpoint, timeout, evaluator_threads=evaluator_threads)
    return _trained_live_control(probe, checkpoint, timeout, evaluator_threads=evaluator_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quote-control", type=int, choices=(42, 43), help="quote without native or checkpoint IO")
    mode.add_argument("--openfhe-probe", type=Path, help="run the generated control unless a checkpoint is supplied")
    mode.add_argument("--checkpoint-plan-only", action="store_true", help="verify and stage a checkpoint without native roles")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--timeout", type=int, default=2700)
    parser.add_argument("--evaluator-threads", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    if args.checkpoint_plan_only:
        if args.checkpoint is None:
            parser.error("--checkpoint-plan-only requires --checkpoint")
        report = _supervise_trained(
            lambda resources: _measure_checkpoint_plan(args.checkpoint, resources),
            live=False, stage_report=_encode_report,
        )
        sys.stdout.write(report)
        return
    if args.quote_control is not None:
        print(json.dumps(quote_control(args.quote_control), indent=2, allow_nan=False))
        return
    if args.openfhe_probe is not None:
        probe = args.openfhe_probe.resolve()
        if args.checkpoint is not None:
            report = _trained_live_control(
                probe, args.checkpoint, args.timeout,
                evaluator_threads=args.evaluator_threads, stage_report=_encode_report,
            )
            sys.stdout.write(report)
            return
        print(json.dumps(live_control(probe, None, args.timeout,
                                      evaluator_threads=args.evaluator_threads),
                         indent=2, allow_nan=False))
        return
    if args.checkpoint is not None:
        parser.error("--checkpoint requires --openfhe-probe or --checkpoint-plan-only")
    print(json.dumps({
        "scope": "clear fixed-point rounding surrogate; no encrypted arithmetic or checkpoint",
        "gate_range": [-GATE_RANGE, GATE_RANGE],
        "samples_per_interval": 65_537,
        "results": [screen(bits) for bits in (57, 43, 42, 32, 25, 20)],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
