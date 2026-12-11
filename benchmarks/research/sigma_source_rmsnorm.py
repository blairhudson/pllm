"""Compare SIGMA Q12 RMSNorm with BF16, or derive candidate O/down source pins.

Run with a local checkpoint snapshot path. The rows are generated, exactly
representable in both BF16 and Q12; no trained activations or evaluator run.
"""

from fractions import Fraction
from hashlib import sha256
from math import floor, isqrt
from pathlib import Path
import argparse
from dataclasses import asdict, replace
import json
import struct

from benchmarks.research import decoder_numeric_reference as decoder
from benchmarks.research.maverick_numeric_encoding_oracle import decode_bf16, round_bf16_bits
from pllm.runtime.rms_norm_source_reference import (
    NormHandoffPin, NormMatrixPin, NormProducerPin, NormProjectionPhase, NormProjectionPin,
    NormSourcePin, admit_rms_norm_source,
)
from pllm.runtime.safetensors_store import SafeTensorStore


SOURCE = NormSourcePin(
    source="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    site="layer.1.input_norm",
    weight="model.layers.1.input_layernorm.weight",
    dtype="BF16",
    custody="public:dealer,evaluator-0,evaluator-1",
    config_sha256="18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    tensor_sha256="4e108f6b8790ef9cfcec937bad3e8d318c4f90b2ea82a842ddaa0fe72451791c",
    commitment="ffe1f9c7ba7384bfdd44691f94b6ac1021500a3291ffa4a013ed8bf2cc079f80",
)
HANDOFF = NormHandoffPin(
    "layer.0.mlp_residual",
    "853c551afebed428ed90ee7c244f882ebf3abb9de1db79c0b8ee5b67dc34053b",
)
Q12 = 4096
WIDTH = 896


def _manifest_digest(domain, fields):
    payload = json.dumps(fields, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return sha256(domain + b"\0" + payload).hexdigest()


def _bf16_code(word):
    """Independently decode BF16 directly to a signed floor-Q12 code."""
    exponent = (word >> 7) & 255
    if exponent == 255:
        raise ValueError("nonfinite projection coefficient")
    mantissa = word & 127
    if exponent:
        mantissa += 128
    if word & 0x8000:
        mantissa = -mantissa
    shift = max(exponent, 1) - 122
    code = mantissa << shift if shift >= 0 else mantissa >> -shift
    if not -32768 <= code <= 32767:
        raise ValueError("projection coefficient outside signed i16 Q12")
    return code


def _matrix_pin(store, key, shape, *, tiled=False):
    raw = store.read_float_tensor_bytes(key, shape=shape, dtype="BF16")
    outputs, inputs = shape
    tile = 256 if tiled else inputs
    digest = sha256()
    for first in range(0, inputs, tile):
        width = min(tile, inputs - first)
        for output in range(outputs):
            start = (output * inputs + first) * 2
            codes = [_bf16_code(word) for (word,) in
                     struct.iter_unpack("<H", raw[start:start + 2 * width])]
            digest.update(struct.pack(f"<{width}h", *codes))
    layout = "input-tile-256-output-input" if tiled else "output-input"
    return NormMatrixPin(key, shape, "BF16", sha256(raw).hexdigest(), digest.hexdigest(), layout)


def derive_projection_pins(snapshot: Path) -> None:
    """Emit candidate pins and cross-check the independent derivation with admission."""
    store = SafeTensorStore(snapshot)
    with (snapshot / "config.json").open("rb") as config_file:
        config = config_file.read(1 << 20)
    # Refuse an unexpected config/gamma before reading the candidate matrices.
    admit_rms_norm_source(config, store, SOURCE, handoff=HANDOFF)
    down_shape = (WIDTH, 4864)
    down_key = "model.layers.0.mlp.down_proj.weight"
    producer_fields = (
        "layer.0.attention_residual", ("token_lookup", "layer.0.o_proj"),
        "layer.0.down_proj", "layer.0.gated_multiply", down_key, down_shape, 0,
        "signed-q12-by-q12-dot-q24-add-q24-floor-to-q12",
    )
    producer = NormProducerPin(*producer_fields, _manifest_digest(
        b"pllm.rms-norm-source-producer.v1", [HANDOFF.commitment, *producer_fields],
    ))
    handoff = replace(HANDOFF, producer=producer)
    o = _matrix_pin(store, "model.layers.0.self_attn.o_proj.weight", (WIDTH, WIDTH))
    down = _matrix_pin(store, down_key, down_shape, tiled=True)
    phases = tuple(NormProjectionPhase(
        phase, "layer.0.o_proj", "layer.0.attention_hidden", "token_lookup",
        "layer.0.down_proj", "layer.0.gated_multiply",
    ) for phase in ("prefill", "decode"))
    quantizer = "signed-i16-le-floor-q12"
    profile = "ring50-o-skip-q24:ring40-gated-down-q24:retained-signed-floor-q12-v1"
    projections = NormProjectionPin(o, down, phases, quantizer, profile, _manifest_digest(
        b"pllm.rms-norm-projection-certificate.v1",
        [producer.commitment, SOURCE.site, quantizer, profile,
         asdict(o), asdict(down), [asdict(phase) for phase in phases]],
    ))
    admit_rms_norm_source(config, store, SOURCE, handoff=handoff, projections=projections)
    print(json.dumps({
        "status": "candidate; requires independent checkpoint provenance approval",
        "source": asdict(SOURCE),
        "handoff": asdict(handoff),
        "projections": asdict(projections),
    }, indent=2))


def fixed_point_row(row: tuple[int, ...], gamma: tuple[int, ...], guard: int) -> tuple[int, ...]:
    """Independent integer equations, no inverse table or protocol code."""
    energy = sum(value**2 for value in row) + guard
    bucket = 1 << (energy.bit_length() - 1)
    denominator = (128 * energy // bucket) * bucket
    inverse = isqrt((len(row) << 55) // denominator)
    return tuple((value * inverse // Q12) * coefficient // Q12
                 for value, coefficient in zip(row, gamma, strict=True))


def compare(snapshot: Path) -> None:
    store = SafeTensorStore(snapshot)
    with (snapshot / "config.json").open("rb") as config:
        source = admit_rms_norm_source(config.read(1 << 20), store, SOURCE, handoff=HANDOFF)
    raw_gamma = store.read_float_vector_bytes(SOURCE.weight, width=WIDTH, dtype="BF16")
    if sha256(raw_gamma).hexdigest() != SOURCE.tensor_sha256:
        raise ValueError("checkpoint gamma changed between reads")
    gamma_bf16 = struct.unpack("<896H", raw_gamma)
    gamma_q12 = tuple(floor(decode_bf16(word).value * Q12) for word in gamma_bf16)
    if struct.pack("<896h", *gamma_q12) != source.gamma_q12_le:
        raise ValueError("source quantizer and independent oracle differ")
    print(f"{source.pin.source}@{source.pin.revision} {source.pin.site}")
    print(f"gamma BF16 SHA-256 {SOURCE.tensor_sha256}; epsilon energy {source.rounded_epsilon_energy}")
    print("Generated BF16/Q12 inputs; errors measured in Q12 codes against BF16 reference")
    cases = {
        "zero": (0,) * WIDTH,
        "near-epsilon": tuple((i % 7) - 3 for i in range(WIDTH)),
        "signed": tuple(((i % 17) - 8) * 256 for i in range(WIDTH)),
        "endpoints": tuple(((-1)**i) * (1 << 19) for i in range(WIDTH)),
    }
    for name, row in cases.items():
        words = tuple(round_bf16_bits(Fraction(value, Q12)) for value in row)
        if any(decode_bf16(word).value * Q12 != value for word, value in zip(words, row, strict=True)):
            raise ValueError("oracle input differs across encodings")
        fixed = fixed_point_row(row, gamma_q12, source.rounded_epsilon_energy)
        checkpoint = decoder.norm(words, gamma_bf16)
        errors = [abs(code - decode_bf16(word).value * Q12)
                  for code, word in zip(fixed, checkpoint, strict=True)]
        print(f"{name}: different {sum(bool(error) for error in errors)}/{WIDTH}; "
              f"max absolute {float(max(errors)):.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="local snapshot directory")
    parser.add_argument("--derive-projection-pins", action="store_true")
    args = parser.parse_args()
    command = derive_projection_pins if args.derive_projection_pins else compare
    command(args.snapshot)
