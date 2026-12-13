"""Local whole-layer numeric audit for the pinned Maverick Qwen2.5 pilot.

Uses real BF16 tensors and fixed public token IDs. Compares eager BF16 Qwen
against a hybrid layer with Q8 projections, certified per 64-column tile and
summed before the one BF16 rounding. QKV bias is rounded to Q16 and added
after reduction. No private protocol, certified code, or token release.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.research.maverick_cached_layer_admission import (
    DEFAULT_SNAPSHOT,
    PREFILL_POSITIONS,
    REVISION,
    TILE,
)
from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import _Bf16RowBinding, _Bf16RowRequest, _Bf16RowSpan
from pllm.runtime._authenticated_source_file import _SelectedFile


FIELD = 2_013_265_921
CENTERED = FIELD // 2
FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/qwen25_checkpoint_files.json"
TOKEN_IDS = (40, 657, 264, 220, 15, 13, 4710, 0, 198)


def authenticate(stream, lock, regions=()):
    """Return only selected bytes from the same pass that checks the file lock."""
    digest = hashlib.sha256()
    stream.seek(0)
    captured = {}
    cursor = 0

    def hash_gap(size):
        while size:
            block = read_bytes(stream, min(size, 1 << 20))
            digest.update(block)
            size -= len(block)

    for offset, size in sorted(set(regions)):
        if not cursor <= offset < offset + size <= lock["size"]:
            raise ValueError(f"{lock['path']}: invalid or overlapping capture")
        hash_gap(offset - cursor)
        captured[(offset, size)] = read_bytes(stream, size)
        digest.update(captured[(offset, size)])
        cursor = offset + size
    hash_gap(lock["size"] - cursor)
    if stream.read(1) or digest.hexdigest() != lock["sha256"]:
        raise ValueError(f"{lock['path']}: file identity mismatch")
    return captured


def q8(value):
    rounded = np.rint(value.astype(np.float64) * 256)
    if not np.isfinite(rounded).all() or (np.abs(rounded) > CENTERED).any():
        raise ValueError("nonfinite or out-of-field Q8 code")
    return rounded.astype(np.int64)


def q16_to_bf16_words(values):
    """Round signed multiples of 2^-16 directly to normal BF16, ties to even."""
    magnitude = np.abs(values)
    nonzero = magnitude != 0
    # frexp gives an exact exponent under the caller's |integer| < 2^53 bound.
    _, exponent = np.frexp(magnitude.astype(np.float64))
    shift = np.maximum(exponent - 8, 0)
    unit = np.left_shift(1, shift)
    mantissa, remainder = np.divmod(magnitude, unit)
    increment = (2 * remainder > unit) | ((2 * remainder == unit) & (mantissa % 2 != 0))
    rounded = (mantissa + increment) << shift
    _, exponent = np.frexp(rounded.astype(np.float64))
    significand = (rounded >> np.maximum(exponent - 8, 0)) << np.maximum(8 - exponent, 0)
    word = ((exponent - 17 + 127) << 7) | (significand & 127)
    return np.where(nonzero, word | np.where(values < 0, 0x8000, 0), 0).astype(np.uint16)


def certified_projection(weights, inputs, bias=None):
    """Certify lifts of 64x64 tiles; return wide Q16 sums and public counters."""
    outputs, columns = weights.shape
    positions, width = inputs.shape
    if width != columns or not outputs or not columns or outputs % TILE or columns % TILE:
        raise ValueError("unexpected tile geometry")
    if (weights < -CENTERED).any() or (weights > CENTERED).any() or (
        (inputs < -CENTERED).any() or (inputs > CENTERED).any()
    ):
        raise ValueError("noncanonical centered coefficients")
    # Bound each multiplication before any int64 tile contraction.
    if np.abs(weights).max().item() * np.abs(inputs).max().item() * TILE >= 1 << 63:
        raise ValueError("tile dot could overflow int64")
    if columns // TILE * CENTERED >= 1 << 52:
        raise ValueError("wide sum exceeds exact experiment range")
    result = np.zeros((positions, outputs), dtype=np.int64)
    worst_tile = 0
    full_bound = np.zeros_like(result)
    for start in range(0, columns, TILE):
        x = inputs[:, start:start + TILE]
        w = weights[:, start:start + TILE]
        # All row tiles share this column tile; each row has its own bound.
        bound = np.abs(x) @ np.abs(w).T
        worst_tile = max(worst_tile, int(bound.max()))
        if worst_tile > CENTERED:
            raise ValueError("tile lacks a signed no-wrap certificate")
        full_bound += bound
        dot = x @ w.T
        residue = dot % FIELD
        lifted = np.where(residue > CENTERED, residue - FIELD, residue)
        if (np.abs(lifted) > bound).any():
            raise AssertionError("decoded residue violates its certified interval")
        result += lifted
    # Independent direct contraction: the triangle bound also certifies every
    # intermediate accumulation is exact in binary64, irrespective of order.
    np.testing.assert_array_equal(result, inputs.astype(np.float64) @ weights.astype(np.float64).T)
    if bias is not None:
        scaled = np.rint(bias.astype(np.float64) * 65536)
        if not np.isfinite(scaled).all() or (np.abs(scaled) >= 1 << 52).any():
            raise ValueError("bias exceeds exact experiment range")
        result += scaled.astype(np.int64)
    return result, {
        "tile_absolute_bound_max": worst_tile,
        "whole_dot_absolute_bound_max": int(full_bound.max()),
        "whole_dot_uncertified_rows": int(np.count_nonzero(full_bound > CENTERED)),
    }


def _generated_qkv_pin():
    # Frozen generated fixture and decode plan. Storage is [output, input],
    # and each rank-one bias span uses the same output coordinate as its weight.
    spans = tuple(
        _Bf16RowSpan(
            f"layer.0.{projection}_proj", "decode", role,
            f"model.layers.0.self_attn.{projection}_proj.{role}", "BF16-LE-C", shape, row, 1,
        )
        for projection, row in (("q", 3), ("k", 17), ("v", 61))
        for role, shape in (("weight", (64, 64)), ("bias", (64,)))
    )
    return _Bf16RowBinding(
        "c" * 40,
        bytes.fromhex("7a70b4b9fac8b7c6924c78821135c231c90e71d68c7d2051f1e0f0b371b19308"),
        bytes.fromhex("c32cb88177ef1846335688abbc3a2a7af0e2665636a9548caf9c2de4e8f0bd2f"),
        "generated-maverick-qkv.safetensors", 25992,
        bytes.fromhex("9632e41b0c8003852f4f616d3df350688cc9b0b4422599f5e303af5c1f922796"),
        tuple((span.name, span.shape, "BF16") for span in spans), spans,
    )


def _generated_qkv_request(directory, binding):
    """Issue one request for the generated fixture; the supplied binding is a claim."""
    pin = _generated_qkv_pin()
    logical = directory / pin.shard_name
    path = logical.resolve(strict=True)
    row = _SelectedFile(
        str(path), path.name, pin.shard_size, source_io._stat_identity(path.lstat()), pin.shard_sha256,
    )
    return _Bf16RowRequest(
        binding, row, logical_path=str(logical),
        logical_identity=source_io._checkpoint_identity(logical), header_limit=1024,
    )


def _certify_generated_qkv(request, inputs):
    """Certify one generated decode input; return Q/K/V sums and rounded words."""
    if type(request) is not _Bf16RowRequest:
        raise TypeError("expected a generated BF16 row request")
    return request.consume(
        _generated_qkv_pin(), generation=request.generation, grant=request.quote,
        finish=lambda frames: _certify_qkv_frames(frames, inputs),
    )


def _certify_qkv_frames(frames, inputs):
    if inputs.shape != (1, TILE):
        raise ValueError("expected one generated decode input tile")

    def decode(frame):
        words = np.frombuffer(frame, dtype="<u2").astype(np.uint32)
        return (words << 16).view(np.float32)

    # Fill inactive output lanes with zero to preserve the existing 64x64
    # certificate. The three selected output lanes contract independently.
    weights = np.zeros((TILE, TILE), dtype=np.float32)
    bias = np.zeros(TILE, dtype=np.float32)
    for lane, (weight_frame, bias_frame) in enumerate(zip(frames[::2], frames[1::2], strict=True)):
        weights[lane] = decode(weight_frame)
        bias[lane] = decode(bias_frame)[0]
    sums, _ = certified_projection(q8(weights), q8(inputs), bias)
    selected = sums[0, :3]
    return tuple(map(int, selected)), tuple(map(int, q16_to_bf16_words(selected)))


def read_bytes(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("short checkpoint read")
    return bytearray(data)


def tensor_regions(metadata, payload, shape, rows=None):
    start, end = metadata["data_offsets"]
    if metadata["dtype"] != "BF16" or metadata["shape"] != list(shape):
        raise ValueError("BF16 tensor shape mismatch")
    if not 0 <= start < end or end - start != 2 * np.prod(shape):
        raise ValueError("invalid BF16 tensor extent")
    start += payload
    if rows is None:
        return [(start, 2 * int(np.prod(shape)))]
    if len(shape) != 2 or any(not 0 <= index < shape[0] for index in rows):
        raise ValueError("embedding row outside extent")
    row_bytes = 2 * shape[1]
    return [(start + row_bytes * index, row_bytes) for index in rows]


def difference(reference, candidate, torch):
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise ValueError("nonfinite layer output")
    error = candidate.float() - reference.float()
    return {
        "elements": error.numel(),
        "bitwise_differences": int(torch.count_nonzero(
            candidate.view(torch.int16) != reference.view(torch.int16)
        )),
        "max_abs_error": float(error.abs().max()),
        "rmse": float(error.square().mean().sqrt()),
    }


def run(snapshot, torch):
    from transformers import Qwen2Config
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding

    if snapshot.name != REVISION:
        raise ValueError("expected the pinned local snapshot")
    torch.set_num_threads(1)
    locks = {entry["path"]: entry for entry in json.loads(FIXTURE.read_text())}
    with (snapshot / "config.json").open("rb") as stream:
        lock = locks["config.json"]
        region = (0, lock["size"])
        config = Qwen2Config(**json.loads(authenticate(stream, lock, [region])[region]))
    config._attn_implementation = "eager"
    with torch.device("meta"):
        layer = Qwen2DecoderLayer(config, 0).eval()
    with (snapshot / "model.safetensors").open("rb") as stream:
        prefix = read_bytes(stream, 8)
        header_size = int.from_bytes(prefix, "little")
        if not 0 < header_size <= 1 << 20:
            raise ValueError("invalid safetensors header size")
        header = read_bytes(stream, header_size)
        tensors = json.loads(header)
        payload = 8 + header_size
        layer_regions = {
            name: tensor_regions(tensors[f"model.layers.0.{name}"], payload, param.shape)[0]
            for name, param in layer.named_parameters()
        }
        embedding_regions = tensor_regions(
            tensors["model.embed_tokens.weight"], payload,
            (config.vocab_size, config.hidden_size), rows=TOKEN_IDS,
        )
        header_region = (0, payload)
        captured = authenticate(
            stream, locks["model.safetensors"],
            [header_region, *layer_regions.values(), *embedding_regions],
        )
        if captured[header_region] != prefix + header:
            raise ValueError("safetensors header changed during capture")
    layer.load_state_dict({
        name: torch.frombuffer(captured[layer_regions[name]], dtype=torch.bfloat16).reshape(param.shape)
        for name, param in layer.named_parameters()
    }, strict=True, assign=True)
    embeddings = torch.stack([
        torch.frombuffer(captured[region], dtype=torch.bfloat16)
        for region in embedding_regions
    ]).unsqueeze(0)
    rotary = Qwen2RotaryEmbedding(config)
    projections = {
        name: module for name, module in layer.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    weights = {name: q8(module.weight.detach().float().numpy()) for name, module in projections.items()}
    biases = {
        name: None if module.bias is None else module.bias.detach().float().numpy()
        for name, module in projections.items()
    }
    traces = {}
    phase = "prefill"

    def forward(name):
        def project(hidden):
            inputs = q8(hidden.squeeze(0).float().numpy())
            sums, stats = certified_projection(weights[name], inputs, biases[name])
            traces[phase][name] = stats
            words = q16_to_bf16_words(sums)
            return torch.from_numpy(words.view(np.int16)).view(torch.bfloat16).unsqueeze(0)

        return project

    caches = [DynamicCache(), DynamicCache()]
    report = {}
    for phase, start, end in (
        ("prefill", 0, PREFILL_POSITIONS),
        ("decode", PREFILL_POSITIONS, len(TOKEN_IDS)),
    ):
        traces[phase] = {}
        x = embeddings[:, start:end]
        positions = torch.arange(start, end).unsqueeze(0)
        future = torch.arange(end) > positions.T
        mask = torch.zeros((1, 1, end - start, end), dtype=x.dtype).masked_fill(future, -torch.inf)
        kwargs = {"attention_mask": mask, "position_embeddings": rotary(x, positions)}
        reference = layer(x, past_key_values=caches[0], **kwargs)
        with ExitStack() as stack:
            for name, module in projections.items():
                stack.enter_context(patch.object(module, "forward", forward(name)))
            candidate = layer(x, past_key_values=caches[1], **kwargs)
        if traces[phase].keys() != projections.keys() or len(projections) != 7:
            raise AssertionError("incomplete linear coverage")
        kv = {}
        for field in ("keys", "values"):
            reference_state, hybrid_state = (getattr(cache.layers[0], field) for cache in caches)
            if reference_state.shape[-2] != end:
                raise AssertionError("incomplete cached sequence")
            kv[field] = difference(reference_state, hybrid_state, torch)
        report[phase] = {
            "projections": traces[phase],
            "output_vs_eager_bf16": difference(reference, candidate, torch),
            "cache_vs_eager_bf16": kv,
        }
    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    args = parser.parse_args()
    started = perf_counter()
    with torch.inference_mode():
        phases = run(args.snapshot, torch)
    print(json.dumps({
        "revision": REVISION,
        "scope": "authenticated local hybrid numeric audit; no verifier or native protocol",
        "phases": phases,
        "wall_seconds": perf_counter() - started,
    }, indent=2))


if __name__ == "__main__":
    main()
