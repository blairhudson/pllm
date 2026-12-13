"""Generated-only BF16 inputs to clear Q54 experiments.

Deterministic slack does not satisfy the independent protected L2 proof.
Run as a module for the low-memory authenticated clear attention benchmark.
"""

import json
from dataclasses import asdict
from hashlib import sha256
from math import prod
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_fixed_tail_source import EPSILON, THETA, FixedTailSource
from examples.benchmarks.openfhe_post_rms_batch import HEAD_WIDTH, HIDDEN, _dot, _down, _up, normalized_bounds
from examples.benchmarks.openfhe_post_rms_single_distractor import (
    _add, _exp_nonpositive, _mul, _rope_intervals, _rotate, _scores, _sub, _sum_last,
)
from pllm.runtime import source_io
from pllm.runtime._authenticated_safetensors import (
    _Bf16RowBinding,
    _Bf16RowRequest,
    _Bf16RowSpan,
    _snapshot_row_bundle,
)
from pllm.runtime._authenticated_source_file import _SelectedFile, _check_cancel
from pllm.runtime.ckks_diagonal_chain import MEAN_CENTERED_SCORE_RANGE
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE


# Compact index, token, absolute position, phase ordinal, phase kind.
_ROWS = (
    (0, 9707, 0, 0, "prefill"),
    (1, 11, 1, 0, "prefill"),
    (2, 1495, 2, 0, "prefill"),
    (3, 0, 3, 0, "prefill"),
    (4, 198, 4, 1, "decode"),
    (5, 785, 5, 2, "decode"),
)
_PHASES = ((4, 4), (5, 1), (6, 1))  # (prefix, new rows)
_PRODUCER = "generated.q54.layer0.embedding"
_SHAPE = (6, 896)
_HEADER_BYTES = 80
_ROW_BYTES = 1792

# Complete shard, full FP32 operand descriptor, unchanged upstream wire.
_DIGESTS = {
    642: (
        "d7475874a18bd51e39a7105b09382dbf37b2b83602a2e92abd7a8480450a1273",
        "7a44a836de5435ed01d41e7ab56c121e6596bf4556759898f9c8e02a286cdf22",
        "188f8bd9a52a2b6a13dae37c85c540675b17d74c52964d29b9361c1becd6c2c3",
    ),
    643: (
        "dac52cf7fbfb0b30e7f5c8ff3d01a4f9ffa88650f03331bc1d3b338d60aabe91",
        "ce18f758fea1415083cf47f51be6f89cd4fb2265a916445f051a2dd510ef2ab4",
        "8678e78053ad185a49190498d00ce8dc1e00b83feace3710b2412fd3a0ef4032",
    ),
}


def _pins(seed):
    if type(seed) is not int or seed not in _DIGESTS:
        raise ValueError("unsupported generated Q54 embedding seed")
    shard, operands, wire = _DIGESTS[seed]
    plan = json.dumps((_PRODUCER, _ROWS, _PHASES), separators=(",", ":")).encode()
    row_pin = _Bf16RowBinding(
        f"{seed:040x}",
        sha256(f"generated-q54-embedding-v1/{seed}/6x896".encode()).digest(),
        sha256(plan).digest(),
        f"generated-q54-{seed}.safetensors",
        8 + _HEADER_BYTES + 6 * _ROW_BYTES,
        bytes.fromhex(shard),
        (("embedding", _SHAPE, "BF16"),),
        tuple(
            _Bf16RowSpan(_PRODUCER, phase, "embedding", "embedding", "BF16-LE-C", _SHAPE, index, 1)
            for index, _, _, _, phase in _ROWS
        ),
    )
    source = FixedTailSource(
        tuple(row[1] for row in _ROWS), tuple(row[2] for row in _ROWS), _PHASES, operands
    )
    return row_pin, source, wire


def _issue_generated_embedding_request(directory, seed, binding):
    """Admit only a generated pin; inspect metadata after validating the claim."""
    pin, _, _ = _pins(seed)
    return _issue_generated_request(directory, binding, pin, _HEADER_BYTES)


def _issue_generated_request(directory, binding, pin, header_bytes):
    claim, _, _ = _snapshot_row_bundle(binding)
    if claim != pin:
        raise ValueError(f"generated Q54 {pin.spans[0].role} binding differs")
    logical = directory / pin.shard_name
    path = logical.resolve(strict=True)
    row = _SelectedFile(
        str(path),
        path.name,
        pin.shard_size,
        source_io._stat_identity(path.lstat()),
        pin.shard_sha256,
    )
    return _Bf16RowRequest(
        pin,
        row,
        logical_path=str(logical),
        logical_identity=source_io._checkpoint_identity(logical),
        header_limit=header_bytes,
    )


def _discriminate_generated_embeddings(seed, request, *, generation, grant, cancelled=None):
    """Keep input, wire and result private through confirmed close and final checks."""
    if type(request) is not _Bf16RowRequest:
        raise TypeError("expected a generated BF16 row request")
    pin, source, wire_sha = _pins(seed)

    def finish(frames):
        embeddings = _widen_rows(frames, pin.spans, _SHAPE)
        control, _, skip = upstream.generated_control()
        if seed == 643:
            bits = np.random.default_rng(643).integers(0, 2, _SHAPE)
            skip = np.copysign((15 + bits[:, : skip.shape[1]]) / 1024, skip).astype(np.float32)
        staged = (embeddings, *control[1:])
        wire = upstream.serialize_candidate(staged, source, skip)
        if sha256(wire).hexdigest() != wire_sha:
            raise ValueError("generated Q54 upstream wire differs")
        return upstream.discriminate(staged, source, skip, wire)

    return request.consume(
        pin, generation=generation, grant=grant, cancelled=cancelled, finish=finish
    )


_OUTPUT_SHAPE = (128, 128)
_OUTPUT_WINDOW = 32
_OUTPUT_HEADER_BYTES = 88
_OUTPUT_PRODUCER = "generated.q54.layer0.attention.o_proj"
_OUTPUT_OPERANDS_SHA = "98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41"
_OUTPUT_WIRE_SHA = "29b5f198fdd41f71e6ebef651e95b5527ceb83b5e0fe69655323ab305ffa7d1b"


def _output_pin():
    # Physical O is [output, input]. The producer is shared by all 4+1+1 phases.
    name = "o_proj.weight"
    return _Bf16RowBinding(
        f"{643:040x}",
        sha256(b"generated-q54-output-v1/642/128x128").digest(),
        sha256(
            b"q54-generated-composition/643/layer0/o-proj/output-input/4+1+1/o-div-32/32-rows-per-frame/v1"
        ).digest(),
        "generated-q54-o.safetensors",
        8 + _OUTPUT_HEADER_BYTES + 2 * 128 * 128,
        bytes.fromhex("2cac954767ccdae206c9b1901d9272b387b7fd113b63d616a2b8e50ce1ad9046"),
        ((name, _OUTPUT_SHAPE, "BF16"),),
        tuple(
            _Bf16RowSpan(
                _OUTPUT_PRODUCER,
                "prefill+decode",
                "output weight",
                name,
                "BF16-LE-C",
                _OUTPUT_SHAPE,
                first,
                _OUTPUT_WINDOW,
            )
            for first in range(0, _OUTPUT_SHAPE[0], _OUTPUT_WINDOW)
        ),
    )


def _issue_generated_output_request(directory, binding):
    return _issue_generated_request(directory, binding, _output_pin(), _OUTPUT_HEADER_BYTES)


def _widen_rows(frames, spans, shape):
    values = np.empty(shape, dtype=np.float32)
    words = values.view(np.uint32)
    for span, frame in zip(spans, frames, strict=True):
        target = words[span.first_row : span.first_row + span.row_count]
        target[:] = np.frombuffer(frame, dtype="<u2").reshape(target.shape)
    words <<= 16
    return values


def _replay_generated_output(request, *, generation, grant, cancelled=None):
    """Replay the existing generated fixed schedule with authenticated O/32."""
    if type(request) is not _Bf16RowRequest:
        raise TypeError("expected a generated BF16 row request")
    pin = _output_pin()

    def finish(frames):
        output = _widen_rows(frames, pin.spans, _OUTPUT_SHAPE)
        output /= 32

        generated, _, skip = upstream._generated_composition_operands()
        _, source, _ = _pins(643)
        binding = FixedTailSource(
            source.tokens, source.positions, source.phases, _OUTPUT_OPERANDS_SHA
        )
        staged = (*generated[:3], output, *generated[4:])
        del generated
        wire = upstream.serialize_candidate(staged, binding, skip)
        if sha256(wire).hexdigest() != _OUTPUT_WIRE_SHA:
            raise ValueError("generated Q54 O/32 upstream wire differs")
        return upstream._composed_clear(staged, binding, skip, wire)

    return request.consume(
        pin, generation=generation, grant=grant, cancelled=cancelled, finish=finish
    )


_COMBINED_HEADER_BYTES = 176
_COMBINED_PINS = {
    642: (
        "fc4b531dac2921a96c4d8c82c4a173bc889a92ede0cbdac2e3e77d08a283ab3c",
        "7031613b8dde6e0cdf81bfaf0f9d01f5e8ab7013e5ec1d90cbf60f32a994827d",
        "aa2a130e3036510cf3a0e60426a200766af6da7ce2878ff9e770049f323db8df",
        "8a72bbb468ef36513fed2eb7511f64f3ac9ae312cb48598556ab3d7bac36dbd7",
    ),
    643: (
        "096b5c7459526ffdbf9f26ff547eba7cf30daaa7aeaaee3c3108d308b67a3932",
        "938dd8ec2efcd40aea3102de00771642341abe84d0fa3660cc04abbcb1ed5589",
        _OUTPUT_OPERANDS_SHA,
        _OUTPUT_WIRE_SHA,
    ),
}
_O_BF16_SHA = "a03e099a6ac9663473c987b3d8f9e8d1e1aa5bec5c1cf4a7b7fbea22f0d9ef29"
_COMBINED_WIRE_BYTES = 104_042_758
# Debit resident FP32 operands + skip, both candidate wires, and terminal replay
# slots separately from the reader. This is not a process-memory peak: upstream
# pack/replay temporaries are separate and use the existing schedule limits.
_COMBINED_NUMERIC_DEBIT = (1_209_344, 2 * _COMBINED_WIRE_BYTES, 24_576)


def _combined_pin(seed):
    embedding, source, _ = _pins(seed)
    output = _output_pin()
    shard, _, operands, _ = _COMBINED_PINS[seed]
    plan = b"generated-q54-combined/embedding-then-o/legacy-v1\0"
    pin = _Bf16RowBinding(
        embedding.revision,
        sha256(embedding.config_sha256 + output.config_sha256).digest(),
        sha256(plan + embedding.plan_sha256 + output.plan_sha256).digest(),
        f"generated-q54-combined-{seed}.safetensors",
        8 + _COMBINED_HEADER_BYTES + 6 * _ROW_BYTES + 2 * 128 * 128,
        bytes.fromhex(shard),
        embedding.inventory + output.inventory,
        embedding.spans + output.spans,
    )
    return pin, FixedTailSource(source.tokens, source.positions, source.phases, operands)


def _issue_generated_combined_request(directory, seed, binding):
    pin, _ = _combined_pin(seed)
    return _issue_generated_request(directory, binding, pin, _COMBINED_HEADER_BYTES)


def _check_frame_digest(frames, expected, label):
    digest = sha256()
    for frame in frames:
        digest.update(frame)
    if digest.hexdigest() != expected:
        raise ValueError(f"generated Q54 {label} BF16 digest differs")


def _replay_generated_combined(request, seed, *, generation, grant, numeric_grant, cancelled=None):
    """Release one composed report for (FP32 bytes, wire bytes, terminal slots)."""
    if type(request) is not _Bf16RowRequest:
        raise TypeError("expected a generated BF16 row request")
    pin, source = _combined_pin(seed)
    _, embedding_sha, _, wire_sha = _COMBINED_PINS[seed]
    funded = (
        type(numeric_grant) is tuple
        and len(numeric_grant) == len(_COMBINED_NUMERIC_DEBIT)
        and all(
            type(available) is int and available >= required
            for available, required in zip(numeric_grant, _COMBINED_NUMERIC_DEBIT, strict=True)
        )
    )

    def finish(frames):
        count = _SHAPE[0]
        _check_frame_digest(frames[:count], embedding_sha, "embedding")
        _check_cancel(cancelled)
        _check_frame_digest(frames[count:], _O_BF16_SHA, "output")
        _check_cancel(cancelled)
        control, _, control_skip = upstream.generated_control()
        gamma, projections = control[1:3]
        tail = control[4:]
        del control, control_skip
        embeddings = _widen_rows(frames[:count], pin.spans[:count], _SHAPE)
        _check_cancel(cancelled)
        output = _widen_rows(frames[count:], pin.spans[count:], _OUTPUT_SHAPE)
        output /= 32
        staged = (embeddings, gamma, projections, output, *tail)
        skip = embeddings[:, : upstream.WIDTH].copy()
        _check_cancel(cancelled)
        wire = upstream.serialize_candidate(staged, source, skip)
        _check_cancel(cancelled)
        if len(wire) != _COMBINED_WIRE_BYTES or sha256(wire).hexdigest() != wire_sha:
            raise ValueError("generated Q54 combined upstream wire differs")
        _check_cancel(cancelled)
        return upstream._composed_clear(staged, source, skip, wire)

    # An insufficient numeric grant also burns the single request before I/O.
    return request.consume(
        pin,
        generation=generation,
        grant=grant if funded else None,
        cancelled=cancelled,
        finish=finish,
    )


# Q0/Q1 and KV0, 64 features per head. O covers only the first 128 residual
# coordinates. Generated matrices keep physical [output,input] orientation.
_ATTENTION_TENSORS = (
    ("embedding", _SHAPE, "embedding", ((0, 4), (4, 1), (5, 1))),
    ("input_layernorm.weight", (HIDDEN,), "input RMS weight", ((0, HIDDEN),)),
    ("q_proj.weight", (2 * HEAD_WIDTH, HIDDEN), "Q0/Q1 weight", ((0, 32), (32, 32), (64, 32), (96, 32))),
    ("q_proj.bias", (2 * HEAD_WIDTH,), "Q0/Q1 bias", ((0, 2 * HEAD_WIDTH),)),
    ("k_proj.weight", (HEAD_WIDTH, HIDDEN), "K0 weight", ((0, 32), (32, 32))),
    ("k_proj.bias", (HEAD_WIDTH,), "K0 bias", ((0, HEAD_WIDTH),)),
    ("v_proj.weight", (HEAD_WIDTH, HIDDEN), "V0 weight", ((0, 32), (32, 32))),
    ("v_proj.bias", (HEAD_WIDTH,), "V0 bias", ((0, HEAD_WIDTH),)),
    ("o_proj.weight", _OUTPUT_SHAPE, "output weight", ((0, _OUTPUT_SHAPE[0]),)),
)
_ATTENTION_HEADER_BYTES = 1024
_ATTENTION_PAYLOAD_BYTES = 2 * sum(prod(shape) for _, shape, _, _ in _ATTENTION_TENSORS)
_ATTENTION_SHARD_SHA = "c7871ee720d0e25ac5473a1c514ac7eedcfc3e59d3e693b346999e83b6ea079c"
_ATTENTION_TENSOR_SHAS = (
    _COMBINED_PINS[643][1],
    "b8bd44cc8031ec7917f555713b259ec196b631f285c44a3a27176dac33564a5d",
    "acba4bd6f2debe7e5ac6291c9a41059f796531ebde6c44bbd1006c5ff28382fb",
    "03b879fcc24794854b58bfb508ecd7d23240724b15d683388320e5b348783244",
    "0c44347a6efac204e1302e9388d3ab430dfafaa851e9ab1bd0da4facabc2935a",
    "32f544b45a622390a112d9944ac9f28ba1ea3d48c0788c3ffa84017f6cb252de",
    "4c2937286c2e69b4f4e8b978311dea72d5b3a22c44a2bd130c63787087c2058b",
    "81553accf78de008c682a307e33841c88878442baffadd3dcb977794a868fd10",
    _O_BF16_SHA,
)

# Logical work counts (a MAC counts once), and retained numeric array payloads.
# Reader allowance, transient widening, O/32, RoPE tables, interval scratch
# and Python/NumPy object overhead are separate from these counters.
_ATTENTION_WORK = {
    "operand_digest_bytes": _ATTENTION_PAYLOAD_BYTES,
    "widened_operand_bytes": 4 * _ATTENTION_PAYLOAD_BYTES,
    "kv_interval_bytes": 2 * 2 * 6 * HEAD_WIDTH * 8,
    "residual_interval_bytes": 2 * 6 * upstream.WIDTH * 8,
    "rms_elements": 6 * HIDDEN,
    "qkv_macs": 6 * HIDDEN * 4 * HEAD_WIDTH,
    "rotary_pairs": 6 * 3 * (HEAD_WIDTH // 2),
    "causal_score_macs": 2 * sum(range(1, 7)) * HEAD_WIDTH,
    "softmax_lanes": 2 * sum(range(1, 7)),
    "context_macs": 2 * sum(range(1, 7)) * HEAD_WIDTH,
    "output_macs": 6 * prod(_OUTPUT_SHAPE),
}


def _attention_pin():
    spans = tuple(
        _Bf16RowSpan(
            f"generated.q54.layer0.{name.split('.')[0]}",
            ("prefill" if first == 0 else "decode") if name == "embedding" else "prefill+decode",
            role, name, "BF16-LE-C", shape, first, count,
        )
        for name, shape, role, windows in _ATTENTION_TENSORS
        for first, count in windows
    )
    config = json.dumps((HIDDEN, HEAD_WIDTH, (0, 1), 0, EPSILON, THETA), separators=(",", ":")).encode()
    plan = json.dumps(
        ("clear-attention-v1", _ROWS, _PHASES, _ATTENTION_TENSORS,
         "split-half-absolute", "causal-softmax", "embedding-skip-prefix", 32),
        separators=(",", ":"),
    ).encode()
    return _Bf16RowBinding(
        f"{643:040x}", sha256(config).digest(), sha256(plan).digest(),
        "generated-q54-attention.safetensors", 8 + _ATTENTION_HEADER_BYTES + _ATTENTION_PAYLOAD_BYTES,
        bytes.fromhex(_ATTENTION_SHARD_SHA),
        tuple((name, shape, "BF16") for name, shape, _, _ in _ATTENTION_TENSORS), spans,
    )


def _write_generated_attention(directory):
    """Materialize only the generated fixture; replay cannot call this generator."""
    control, _, _ = upstream._generated_composition_operands()
    physical_o = control[3] * 32
    operands = (control[0], control[1], *(x for pair in control[2] for x in pair), physical_o)
    header, payload, offset = {}, [], 0
    for (name, shape, _, _), array in zip(_ATTENTION_TENSORS, operands, strict=True):
        words = array.view(np.uint32)
        if array.shape != shape or np.any(words & 0xffff):
            raise ValueError("generated attention fixture is not exact BF16")
        data = (words >> 16).astype("<u2").tobytes()
        end = offset + len(data)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        payload.append(data)
        offset = end
    metadata = json.dumps(header, separators=(",", ":")).encode()
    if len(metadata) > _ATTENTION_HEADER_BYTES or offset != _ATTENTION_PAYLOAD_BYTES:
        raise ValueError("generated attention fixture extent differs")
    path = directory / "generated-q54-attention.safetensors"
    with path.open("xb") as handle:
        handle.write(pack("<Q", _ATTENTION_HEADER_BYTES))
        handle.write(metadata.ljust(_ATTENTION_HEADER_BYTES))
        handle.writelines(payload)
    return path


def _issue_generated_attention_request(directory, binding):
    return _issue_generated_request(directory, binding, _attention_pin(), _ATTENTION_HEADER_BYTES)


def _attention_softmax(scores):
    # Shift by one exact upper endpoint per head. All exact shifted scores are
    # nonpositive; clamp only the outward rounding spill above zero.
    shift = scores[1].max(axis=-1, keepdims=True)
    low, high = _sub(scores, (shift, shift))
    mass = _exp_nonpositive(low)[0], _exp_nonpositive(np.minimum(0., high))[1]
    lo, hi = _sum_last(mass)
    if not np.all((0 < lo) & (lo <= hi) & np.isfinite(hi)):
        raise ValueError("generated attention denominator unresolved")
    return (_down(mass[0] / hi[:, None]), _up(mass[1] / lo[:, None])), (lo, hi)


def _attention_bounds(operands, *, check):
    """Outward clear arithmetic with phase-local Q and same-request K/V append."""
    embeddings, gamma, qw, qb, kw, kb, vw, vb, output = operands
    energy = upstream._energy(embeddings)
    if any(not SCALED_ENERGY_RANGE[0] <= x <= SCALED_ENERGY_RANGE[1] for x in energy):
        raise ValueError("generated attention input energy outside range")
    cosine, sine = _rope_intervals(THETA, check=check)
    keys, values = (np.empty((2, len(_ROWS), HEAD_WIDTH)) for _ in range(2))
    residuals, phases, resident = [], [], 0
    output = output / 32
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for prefix, count in _PHASES:
            check()
            start = prefix - count
            if start != resident:
                raise ValueError("stale generated attention resident KV")
            active = slice(start, prefix)
            block = embeddings[active]
            normalized = normalized_bounds(block, gamma, EPSILON)
            query = tuple(x.reshape(count, 2, HEAD_WIDTH) for x in _dot(*normalized, qw, qb))
            query = _rotate(query, cosine[:, active, None], sine[:, active, None])
            keys[:, active] = _rotate(_dot(*normalized, kw, kb), cosine[:, active], sine[:, active])
            values[:, active] = _dot(*normalized, vw, vb)
            resident = prefix
            for row, position in enumerate(range(start, prefix)):
                check()
                visible = position + 1
                scores = _scores(
                    tuple(side[row] for side in query), tuple(side[:visible, None] for side in keys)
                )
                scores = tuple(side.T for side in scores)
                mean = _sum_last(scores)
                center = _sub(scores, (_down(mean[0] / visible)[:, None], _up(mean[1] / visible)[:, None]))
                low, high = MEAN_CENTERED_SCORE_RANGE
                if not np.all((low <= center[0]) & (center[1] <= high)):
                    raise ValueError("generated attention centered scores outside range")
                mass, denom = _attention_softmax(scores)
                context = _sum_last(_mul(
                    tuple(side[:, None, :] for side in mass),
                    tuple(side[:visible].T for side in values),
                ))
                attended = _dot(*(side.reshape(1, -1) for side in context), output, np.zeros(upstream.WIDTH))
                skip = block[row, :upstream.WIDTH]
                lower, upper = _add(attended, (skip, skip))
                if not np.isfinite((lower, upper)).all():
                    raise ValueError("nonfinite generated attention residual")
                residuals.append({
                    "position": position, "visible": visible, "lower": tuple(lower[0]), "upper": tuple(upper[0]),
                    "scaled_energy": (upstream._outward_float(energy[position], -1),
                                      upstream._outward_float(energy[position], 1)),
                    "normalized": upstream._extent(tuple(side[row] for side in normalized)),
                    "scores": upstream._extent(scores), "centered_scores": upstream._extent(center),
                    "softmax_shift": tuple(scores[1].max(axis=-1)),
                    "shifted_denominator": tuple(zip(*denom, strict=True)),
                })
            phases.append({"prefix": prefix, "appended": count, "reused": start})
    return {"phases": phases, "rows": residuals}


def _replay_generated_attention(request, *, generation, grant, numeric_grant, cancelled=None):
    """Release residual intervals only after the single source request commits."""
    if type(request) is not _Bf16RowRequest:
        raise TypeError("expected a generated BF16 row request")
    pin = _attention_pin()
    debit = tuple(_ATTENTION_WORK.values())
    funded = (
        type(numeric_grant) is tuple and len(numeric_grant) == len(debit)
        and all(type(got) is int and got >= cost for got, cost in zip(numeric_grant, debit, strict=True))
    )

    def check():
        _check_cancel(cancelled)

    def finish(frames):
        groups, offset = [], 0
        for (_, shape, label, windows), digest in zip(_ATTENTION_TENSORS, _ATTENTION_TENSOR_SHAS, strict=True):
            check()
            end = offset + len(windows)
            group = frames[offset:end]
            _check_frame_digest(group, digest, label)
            groups.append((group, pin.spans[offset:end], shape))
            offset = end
        # No numeric consumer sees any frame until all tensor commitments pass.
        operands = []
        for group, spans, shape in groups:
            check()
            operands.append(_widen_rows(group, spans, shape).astype(np.float64))
        result = _attention_bounds(operands, check=check)
        return dict(
            result, status="clear-attention-replay",
            scope="generated BF16 storage, outward clear CPU arithmetic; no packed or protected execution",
            shard_sha256=pin.shard_sha256.hex(), plan_sha256=pin.plan_sha256.hex(),
            source={"shard_bytes": pin.shard_size, "verified_operand_bytes": _ATTENTION_PAYLOAD_BYTES,
                    "operand_spans": len(pin.spans),
                    "quote": asdict(request.quote)},
            work=dict(_ATTENTION_WORK),
        )

    return request.consume(
        pin, generation=generation, grant=grant if funded else None,
        cancelled=cancelled, finish=finish,
    )


def generated_attention(directory):
    """Run the generated clear attention benchmark in an existing directory."""
    _write_generated_attention(directory)
    request = _issue_generated_attention_request(directory, _attention_pin())
    return _replay_generated_attention(
        request, generation=request.generation, grant=request.quote,
        numeric_grant=tuple(_ATTENTION_WORK.values()),
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="generated-clear-attention-") as directory:
        print(json.dumps(generated_attention(Path(directory).resolve()), indent=2))
