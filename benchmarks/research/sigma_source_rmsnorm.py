"""Compare SIGMA Q12 RMSNorm with the BF16 reference using pinned public gamma.

Run with a local checkpoint snapshot path. The rows are generated, exactly
representable in both BF16 and Q12; no trained activations or evaluator run.
"""

from fractions import Fraction
from hashlib import sha256
from math import floor, isqrt
from pathlib import Path
import argparse
import struct

from benchmarks.research import decoder_numeric_reference as decoder
from benchmarks.research.maverick_numeric_encoding_oracle import decode_bf16, round_bf16_bits
from pllm.runtime.rms_norm_source_reference import (
    NormHandoffPin, NormSourcePin, admit_rms_norm_source,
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
    compare(parser.parse_args().snapshot)
