"""Checkpoint-free known-answer and distinction tests for source pins."""

import pytest

from oracle import ieee_q12
from source_digest_reference import (CROSSED_BIN, EMBEDDING, EXPECTED_IEEE, EXPECTED_SOURCE,
                                     ROTARY, SAME_BIN, TENSORS, source_digests)


def test_mixed_ieee_1_plus_2_independent_source_pins():
    assert {dtype for dtype, _, _ in TENSORS.values()} == {"f32", "f16", "bf16"}
    assert len(TENSORS) == 14
    assert source_digests(TENSORS, ROTARY) == (EXPECTED_IEEE, EXPECTED_SOURCE)
    # Input collection order is immaterial; canonical record order is lexical.
    assert source_digests(dict(reversed(TENSORS.items())), dict(reversed(ROTARY.items()))) == (
        EXPECTED_IEEE, EXPECTED_SOURCE)


@pytest.mark.parametrize(("word", "code", "source_changes"), [
    (SAME_BIN, 512, False),
    (CROSSED_BIN, 513, True),
])
def test_ieee_mutation_distinguishes_q12_bin_crossing(word, code, source_changes):
    dtype, shape, words = TENSORS[EMBEDDING]
    assert ieee_q12(dtype, words[0]) == 512
    assert ieee_q12(dtype, word) == code
    mutated = TENSORS | {EMBEDDING: (dtype, shape, (word, *words[1:]))}
    original, source = source_digests(mutated, ROTARY)
    assert original != EXPECTED_IEEE
    assert (source != EXPECTED_SOURCE) is source_changes


def test_tensor_payload_order_and_name_binding():
    dtype, shape, words = TENSORS[EMBEDDING]
    reordered = TENSORS | {EMBEDDING: (dtype, shape, (words[1], words[0], *words[2:]))}
    k = "model.layers.0.self_attn.k_proj.weight"
    v = "model.layers.0.self_attn.v_proj.weight"
    substituted = TENSORS | {k: TENSORS[v], v: TENSORS[k]}  # Same shapes and dtypes.
    for tensors in (reordered, substituted):
        original, source = source_digests(tensors, ROTARY)
        assert original != EXPECTED_IEEE
        assert source != EXPECTED_SOURCE


def test_equal_q12_dtype_substitution_changes_only_original_ieee():
    _, shape, words = TENSORS[EMBEDDING]
    # Exact BF16 encoding of the six original F32 values.
    bf16 = ("3e00", "be80", "3e80", "3ec0", "bf00", "3f20")
    assert [ieee_q12("bf16", word) for word in bf16] == [ieee_q12("f32", word) for word in words]
    original, source = source_digests(TENSORS | {EMBEDDING: ("bf16", shape, bf16)}, ROTARY)
    assert original != EXPECTED_IEEE
    assert source == EXPECTED_SOURCE


def test_rotary_keeps_ieee_bits_even_with_unchanged_q12():
    operation = "layer.0.rope_k"
    theta, shape, cosine, sine = ROTARY[operation]
    changed = "3f0a5141"
    assert ieee_q12("f32", changed) == ieee_q12("f32", cosine[2])
    rotary = ROTARY | {operation: (theta, shape, (*cosine[:2], changed, changed), sine)}
    original, source = source_digests(TENSORS, rotary)
    assert original != EXPECTED_IEEE
    assert source != EXPECTED_SOURCE
