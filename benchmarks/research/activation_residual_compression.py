"""Local activation-proxy rate/distortion screen; never sends a request.

Pluralis-inspired control: subtract one calibration mean, apply a fixed
orthonormal Hadamard rotation, then quantize the dense residual. This uses
neither a learned anchor model nor a token/embedding table. Local codec bytes
and existing prepared-stage frame bytes are separate measurements.

Run: PYTHONPATH=python uv run --no-sync python -m benchmarks.research.activation_residual_compression
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from secrets import token_bytes

import numpy as np

from pllm.runtime.native import mask_prepared_input
from pllm.runtime.preparation_protocol import seeded_ring_profile
from pllm.runtime.quantization import quantize_activation_per_row, signed_qmax
from pllm.runtime.residue_codec import pack_row_response
from pllm.runtime.stage_protocol import (
    MaskedStageResponse,
    PreparedStageBatchRequest,
    PreparedStageBatchResponse,
)

FIXTURE = "examples/benchmarks/wire_precision_prompts.json"
WIDTH = 64
SEED = 374819
BITS = tuple(range(2, 9))
OPERATING_BITS = (4, 6)
MODES = ("plain", "anchor", "rotation", "anchor_rotation")
HEADER = struct.Struct("<4sIHBB")  # magic, rows, width, quantizer bits, mode
MAGIC = b"ARC1"


def hadamard(rows: np.ndarray) -> np.ndarray:
    """Normalized Sylvester butterfly; no stored rotation matrix or seed."""
    width = rows.shape[1]
    if width == 0 or width & (width - 1):
        raise ValueError("Hadamard width must be a power of two")
    result = rows.copy()
    span = 1
    while span < width:
        block = result.reshape(rows.shape[0], -1, 2, span)
        left, right = block[:, :, 0, :].copy(), block[:, :, 1, :].copy()
        block[:, :, 0, :] = left + right
        block[:, :, 1, :] = left - right
        span *= 2
    return result / np.float32(np.sqrt(width))


def anchor_state(calibration: np.ndarray) -> bytes:
    return calibration.mean(axis=0, dtype=np.float64).astype("<f4").tobytes()


def _anchor(mode: str, state: bytes, width: int) -> np.ndarray | float:
    if len(state) != (4 * width if mode in ("anchor", "anchor_rotation") else 0):
        raise ValueError("anchor state has wrong size for mode and width")
    return np.frombuffer(state, "<f4") if state else 0.0


def encode(rows: np.ndarray, bits: int, mode: str, state: bytes) -> bytes:
    """Dense fixed-bit local packet; scales and mode stay inside the client."""
    count, width = rows.shape
    mode_id = MODES.index(mode)
    residual = rows - _anchor(mode, state, width)
    if mode in ("rotation", "anchor_rotation"):
        residual = hadamard(residual)
    quantized = quantize_activation_per_row(residual, bits=bits)
    # Bias signed codes for unsigned packing; the top code is reserved.
    codes = quantized.values.reshape(-1).astype(np.int16) + signed_qmax(bits)
    planes = (codes[:, None] >> np.arange(bits)) & 1
    packed = np.packbits(planes, bitorder="little").tobytes()
    return (
        HEADER.pack(MAGIC, count, width, bits, mode_id)
        + quantized.scales.astype("<f4", copy=False).tobytes()
        + packed
    )


def decode(packet: bytes, state: bytes) -> np.ndarray:
    if len(packet) < HEADER.size:
        raise ValueError("truncated local packet")
    magic, count, width, bits, mode_id = HEADER.unpack_from(packet)
    if magic != MAGIC or not count or not width or mode_id >= len(MODES):
        raise ValueError("invalid local packet header")
    qmax = signed_qmax(bits)
    scale_end = HEADER.size + 4 * count
    code_bits = count * width * bits
    if len(packet) != scale_end + (code_bits + 7) // 8:
        raise ValueError("invalid local packet length")
    if code_bits % 8 and packet[-1] >> (code_bits % 8):
        raise ValueError("invalid local packet padding")
    mode = MODES[mode_id]
    anchor = _anchor(mode, state, width)
    scales = np.frombuffer(packet, "<f4", count, HEADER.size)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("invalid local packet scales")
    packed = np.frombuffer(packet, np.uint8, offset=scale_end)
    planes = np.unpackbits(packed, count=code_bits, bitorder="little").reshape(-1, bits)
    codes = (planes @ (1 << np.arange(bits))).reshape(count, width)
    if np.any(codes > 2 * qmax):
        raise ValueError("reserved local quantizer code")
    residual = (codes - qmax).astype(np.float32) * scales[:, None]
    if mode in ("rotation", "anchor_rotation"):
        residual = hadamard(residual)
    return residual + anchor


def public_cohorts() -> tuple[dict[str, np.ndarray], str]:
    raw = (Path(__file__).resolve().parents[2] / FIXTURE).read_bytes()
    prompts = json.loads(raw)
    names = ("tuning", "heldout", "confirmation")
    if set(prompts) != set(names) or any(not prompts[name] for name in names):
        raise ValueError("expected three nonempty public splits")
    texts = [text for name in names for text in prompts[name]]
    if len(set(texts)) != len(texts):
        raise ValueError("public splits overlap")

    def features(text: str) -> np.ndarray:
        # Fixed byte-bigram hash proxy; no tokenizer, learned embedding or checkpoint.
        data = b"\x00" + text.lower().encode() + b"\x00"
        row = np.zeros(WIDTH, dtype=np.float32)
        for index in range(len(data) - 1):
            bucket, sign = hashlib.blake2s(data[index : index + 2], digest_size=2).digest()
            row[bucket % WIDTH] += 1 if sign & 1 else -1
        return row / np.float32(np.sqrt(len(data) - 1))

    cohorts = {name: np.stack([features(text) for text in prompts[name]]) for name in names}
    if len({row.tobytes() for rows in cohorts.values() for row in rows}) != len(texts):
        raise ValueError("public feature rows overlap")
    return cohorts, hashlib.sha256(raw).hexdigest()


def synthetic_cohorts() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    bias = rng.normal(0, 4, WIDTH).astype(np.float32)

    def sparse_residual(count: int) -> np.ndarray:
        result = rng.normal(0, 0.06, (count, WIDTH)).astype(np.float32)
        result[np.arange(count), rng.integers(WIDTH, size=count)] += rng.uniform(-4, 4, count)
        return result

    stationary_calibration = bias + sparse_residual(64)
    return {
        "synthetic_stationary": (stationary_calibration, bias + sparse_residual(128)),
        "synthetic_anchor_shift": (stationary_calibration, -bias + sparse_residual(128)),
        "synthetic_iid": (
            rng.standard_normal((64, WIDTH), dtype=np.float32),
            rng.standard_normal((128, WIDTH), dtype=np.float32),
        ),
    }


def _point(rows: np.ndarray, bits: int, mode: str, state: bytes) -> dict:
    packet = encode(rows, bits, mode, state)
    error = decode(packet, state).astype(np.float64) - rows
    scales_bytes = 4 * len(rows)
    return {
        "bits": bits,
        "relative_l2": float(np.linalg.norm(error) / np.linalg.norm(rows.astype(np.float64))),
        "max_abs_error": float(np.max(np.abs(error))),
        "local_codes_bytes": len(packet) - HEADER.size - scales_bytes,
        "local_header_bytes": HEADER.size,
        "local_gain_bytes": scales_bytes,
        "client_decoder_state_bytes": len(state),
        "local_warm_bytes": len(packet),
        "local_cold_bytes": len(packet) + len(state),
    }


def _matched_plain(candidate: dict, plain: list[dict]) -> dict:
    def under_budget(key: str) -> dict | None:
        return min(
            (point for point in plain if point[key] <= candidate[key]),
            key=lambda point: (point["relative_l2"], point[key]),
            default=None,
        )

    def at_error(key: str) -> dict | None:
        return min(
            (point for point in plain if point[key] <= candidate[key]),
            key=lambda point: point["local_warm_bytes"],
            default=None,
        )

    return {
        "equal_warm_payload": next(
            point for point in plain if point["local_warm_bytes"] == candidate["local_warm_bytes"]
        ),
        "best_within_cold_budget": under_budget("local_cold_bytes"),
        "smallest_at_relative_l2": at_error("relative_l2"),
        "smallest_at_max_abs_error": at_error("max_abs_error"),
    }


def protected_frames(rows: np.ndarray) -> dict:
    """Serialize unchanged stage geometry with fresh masks; discard all frames."""
    count, width = rows.shape
    out_features = 32
    # Toy public stage bound: each weight magnitude <= 63. Neither the original
    # nor reconstructed clear row changes this contract's Q8 integer bounds.
    bound = width * 63 * signed_qmax(8)
    profile = seeded_ring_profile(bound)
    wire_bits = profile.wire_bits
    packed_bits = bound.bit_length() + 1
    codes = quantize_activation_per_row(rows, bits=8).values
    ring_mask = (1 << wire_bits) - 1
    input_mask = np.frombuffer(token_bytes(codes.size * 4), "<u4").reshape(codes.shape)
    masked = mask_prepared_input(codes, input_mask & ring_mask, wire_bits)
    batch_id = "01" * 16  # Offline framing placeholders; no real sessions/tickets.
    tickets = tuple(index.to_bytes(16, "big").hex() for index in range(count))
    # A uniformly masked toy reply. No provider evaluation or network calls.
    output = np.frombuffer(token_bytes(count * out_features * 4), "<u4")
    output = (output & ring_mask).reshape(count, out_features)
    response = PreparedStageBatchResponse(batch_id, output, wire_bits)
    packed_response = MaskedStageResponse(
        correlation_id=batch_id,
        masked_output=output,
        modulus=profile.modulus,
        wire_bits=wire_bits,
        server_ns=0,
        stage_id="arc-toy",
        ring=profile.ring,
    )
    full_request = PreparedStageBatchRequest(batch_id, tickets, masked, wire_bits)
    packed_request = PreparedStageBatchRequest(
        batch_id, tickets, masked, wire_bits, input_bits=packed_bits
    )
    packed_reply = pack_row_response(
        packed_response, bytes([packed_bits]) * out_features, namespace="prepared"
    )
    return {
        "rows": count,
        "input_features": width,
        "output_features": out_features,
        "ring_wire_bits": wire_bits,
        "stage_packed_bits": packed_bits,
        "full_ring_upload_bytes": len(full_request.pack()),
        "full_ring_reply_bytes": len(response.pack()),
        "stage_packed_upload_bytes": len(packed_request.pack()),
        "stage_packed_reply_bytes": len(packed_reply),
    }


def run() -> dict:
    public, fixture_sha256 = public_cohorts()
    cohorts = synthetic_cohorts()
    for split in ("heldout", "confirmation"):
        cohorts[f"public_{split}"] = public["tuning"], public[split]

    results = {}
    for name, (calibration, heldout) in cohorts.items():
        anchor = anchor_state(calibration)
        plain = [_point(heldout, bits, "plain", b"") for bits in BITS]
        base_frames = protected_frames(heldout)
        modes = {}
        for mode in MODES[1:]:
            state = anchor if mode in ("anchor", "anchor_rotation") else b""
            comparisons = []
            for bits in OPERATING_BITS:
                candidate = _point(heldout, bits, mode, state)
                frames = protected_frames(decode(encode(heldout, bits, mode, state), state))
                if frames != base_frames:
                    raise RuntimeError("client codec changed fixed-width prepared framing")
                comparisons.append(
                    {
                        "candidate": candidate,
                        "plain_matches": _matched_plain(candidate, plain),
                        "reconstructed_prepared_frames": frames,
                    }
                )
            modes[mode] = comparisons
        results[name] = {
            "calibration_rows": len(calibration),
            "heldout_rows": len(heldout),
            "plain_ladder": plain,
            "baseline_prepared_frames": base_frames,
            "comparisons": modes,
        }
    return {
        "schema": "pllm.activation_residual_compression.v1",
        "fixture": FIXTURE,
        "fixture_sha256": fixture_sha256,
        "synthetic_seed": SEED,
        "cohorts": results,
        "selectable": False,
        "compatible_flow": "decode entirely at the client before standard Q8 quantization and protection",
        "provider_visibility": (
            "No provider receives tokens, embeddings, gains, plaintext activations, sparse indices, "
            "codec state or packet lengths dependent on private data from this codec. The original "
            "stage geometry is held fixed in this screen; no provider is contacted."
        ),
        "protected_measurement_scope": (
            "Actual serialized prepared-stage upload/reply frames, local toy geometry, fixed server timing. "
            "No HTTP/TCP/TLS, inventory/correction traffic, measured WAN or end-to-end inference."
        ),
        "protected_frame_savings_bytes": 0,
        "quality_scope": (
            "Activation proxies only; no checkpoint trajectory, downstream quality, latency, "
            "or changed protected protocol was evaluated. No serving timing/length privacy claim."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
