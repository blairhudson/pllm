"""Independent source-format pins for a generated dense 1+2 import.

No checkpoint, native import, compiler ledger, or candidate receipt is an
input. The literals below describe the entire admitted source inventory.

Format (reviewed against import.rs and source.rs):
* Original IEEE: domain, then tensors in UTF-8 name order. Each record is
  length-prefixed name, one dtype byte, rank, dimensions, row-major IEEE
  words. Then rotary records in operation-ID order: length-prefixed ID,
  theta, rows, width, interleaved F32 cosine/sine. Frame boundaries are absent.
* Q12 source: separate domain and the same tensor names and shapes, no
  dtype byte, signed nearest-even Q12 words. The rotary wrapper hashes the
  tensor digest and each descriptor's ID, theta, rows, width, digest of
  interleaved F32 pairs (its own domain), then Q12 cosine followed by sine.
  Rotary IEEE bits therefore also bind the Q12 source identity.
* Name lengths, ranks, dimensions and theta are little-endian u64; Q12
  words are little-endian i64. SHA-256 digest inputs use raw bytes.

Proposed native matcher (test-only, not defined or run in this change):
  cargo test --locked --offline -j 1 -p pllm-compiler --lib \
    fss_decoder::import::tests::mixed_ieee_1_plus_2_matches_independent_source_pins -- --exact
Use SourceBuilder::new_with_capacity with canonical CONFIG, 1, 2,
sdk::DENSE_ROPE_CHECKED_ENERGY_NUMERIC, and Capacity::Decoder;
feed the exact literals below in sorted order, and call seal_source (no
Program). Assert admitted inventories first, then input_digest and
source.digest() against these literal pins for full and one-element frames.
Repeat with the named IEEE mutations and assert their respective effects.
"""

from hashlib import sha256
from math import prod
from struct import pack

from oracle import ieee_q12


CONFIG = {
    "model_type": "qwen2", "hidden_size": 2, "intermediate_size": 2,
    "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
    "vocab_size": 3, "max_position_embeddings": 4, "hidden_act": "silu",
    "rms_norm_eps": 0.000001, "rope_theta": 10000, "tie_word_embeddings": True,
}
DTYPE_TAG = {"f32": b"\x00", "f16": b"\x01", "bf16": b"\x02"}
IEEE_DOMAIN = b"pllm.fss.original-ieee-stream.v1\0"
Q12_DOMAIN = b"pllm.fss-decoder.public-source.ring50-q12.nearest-even.v1\0"
ROTARY_SOURCE_DOMAIN = b"pllm.fss-decoder.pinned-f32-rotary-source.v1\0"
ROTARY_IEEE_DOMAIN = b"pllm.fss-decoder.rotary-f32-payloads.v1\0"

EMBEDDING = "model.embed_tokens.weight"
SAME_BIN = "3e000001"  # Next F32 above 1/8, still Q12 512.
CROSSED_BIN = "3e004000"  # 1/8 + 2^-12, Q12 513.
EXPECTED_IEEE = "c1a3fe59c1124a174a4864d2a69bc69eebf9de564d309f015781f800dfb25df6"
EXPECTED_SOURCE = "15982cb0ad1e19d65de4f8f7036c4974bf7e86b1f19b5491e6af68cbe3edc963"

# Physical row-major checkpoint shapes. Deliberately not declared in import
# order. Tied output head contributes no duplicate embedding.
TENSORS = {
    "model.norm.weight": ("bf16", (2,), ("3f80", "3f82")),
    EMBEDDING: ("f32", (3, 2), ("3e000000", "be800000", "3e800000",
                                "3ec00000", "bf000000", "3f200000")),
    "model.layers.0.input_layernorm.weight": ("bf16", (2,), ("3f81", "3f80")),
    "model.layers.0.post_attention_layernorm.weight": ("f16", (2,), ("3c00", "3c10")),
    "model.layers.0.mlp.down_proj.weight": ("f16", (2, 2), ("3000", "b400", "3800", "3400")),
    "model.layers.0.mlp.gate_proj.weight": ("f16", (2, 2), ("b000", "3400", "3000", "b800")),
    "model.layers.0.mlp.up_proj.weight": ("bf16", (2, 2), ("3e00", "3e80", "be00", "3f00")),
    "model.layers.0.self_attn.k_proj.bias": ("f32", (2,), ("3c800000", "bc000000")),
    "model.layers.0.self_attn.k_proj.weight": ("bf16", (2, 2), ("3e80", "bf00", "3e00", "be80")),
    "model.layers.0.self_attn.o_proj.weight": ("f16", (2, 2), ("3400", "3800", "b400", "3000")),
    "model.layers.0.self_attn.q_proj.bias": ("f16", (2,), ("2400", "a000")),
    "model.layers.0.self_attn.q_proj.weight": ("f32", (2, 2), ("3e800000", "be000000",
                                                            "3f000000", "bec00000")),
    "model.layers.0.self_attn.v_proj.bias": ("bf16", (2,), ("bc00", "3d00")),
    "model.layers.0.self_attn.v_proj.weight": ("bf16", (2, 2), ("be80", "3e00", "3f00", "3e80")),
}
# Two retained rows (1 input + 2 selections - 1), width 2, split-half.
# Frozen F32 words for positions 0 and 1 at frequency 1; no live libm call.
ROTARY = dict.fromkeys(("layer.0.rope_q", "layer.0.rope_k"), (
    10000, (2, 2), ("3f800000", "3f800000", "3f0a5140", "3f0a5140"),
    ("00000000", "00000000", "3f576aa4", "3f576aa4"),
))


def _name(name):
    raw = name.encode("utf-8")
    return pack("<Q", len(raw)) + raw


def _ieee(word):
    return bytes.fromhex(word)[::-1]


def _q12(dtype, words):
    return b"".join(pack("<q", ieee_q12(dtype, word)) for word in words)


def source_digests(tensors, rotary):
    """Serialize trusted fixture records; return original IEEE and Q12 hex."""
    original = sha256(IEEE_DOMAIN)
    source = sha256(Q12_DOMAIN)
    for name, (dtype, shape, words) in sorted(tensors.items()):
        if len(words) != prod(shape):
            raise ValueError("tensor word count differs from shape")
        shape_bytes = pack(f"<{len(shape) + 1}Q", len(shape), *shape)
        name_bytes = _name(name)
        source.update(name_bytes + shape_bytes + _q12(dtype, words))
        original.update(name_bytes + DTYPE_TAG[dtype] + shape_bytes + b"".join(map(_ieee, words)))

    if rotary:
        source = sha256(ROTARY_SOURCE_DOMAIN + source.digest())
        for operation, (theta, (rows, width), cosine, sine) in sorted(rotary.items()):
            if len(cosine) != rows * width or len(sine) != rows * width:
                raise ValueError("rotary word count differs from shape")
            descriptor = _name(operation) + pack("<3Q", theta, rows, width)
            pairs = b"".join(_ieee(cos) + _ieee(sin) for cos, sin in zip(cosine, sine, strict=True))
            original.update(descriptor + pairs)
            source.update(descriptor + sha256(ROTARY_IEEE_DOMAIN + pairs).digest()
                          + _q12("f32", cosine) + _q12("f32", sine))
    return original.hexdigest(), source.hexdigest()
