"""Packed reduction regressions using generated attention rows."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider, ckks_reference as ckks
from pllm.runtime.ckks_diagonal_attention import FEATURES, POSITIONS
from pllm.runtime.ckks_interleaved_cache import ClientInterleavedGQA, InterleavedGQACache
from pllm.runtime.ckks_softmax import NEXUS_DENOMINATOR, row_sum


class SlotOracle:
    """Clear slot arithmetic for checking indexing and evaluation-key use."""

    def __init__(self):
        self.rotations = []
        self.encoder = SimpleNamespace(slot_count=lambda: FEATURES * POSITIONS * chain.ROWS)

    level = staticmethod(lambda _: 1)
    add = add_plain = staticmethod(np.add)
    multiply = multiply_plain = staticmethod(np.multiply)
    negate = staticmethod(np.negative)

    def sum_products(self, pairs, *, rotations=()):
        products = sum(x * y for x, y in pairs)
        result = products.copy()
        for step in rotations:
            products = self.rotate(products, step)
            result += products
        return result

    def rotate(self, slots, step):
        self.rotations.append(step)
        return np.roll(slots, -step)


@pytest.mark.parametrize("width", [1, 8])
def test_periodic_softmax_row_sum_uses_only_one_step_key(width):
    # Tile twice so a wrap across a logical row is part of the checked result.
    row = np.arange(1, width + 1)
    arithmetic = SlotOracle()
    np.testing.assert_array_equal(row_sum(arithmetic, np.tile(row, 2), width), np.full(2 * width, row.sum()))
    assert arithmetic.rotations == [1] * (width - 1)


@pytest.mark.parametrize("ordinal", [0, 1])
@pytest.mark.parametrize("nexus", [False, True], ids=["polynomial", "repeated-square"])
@pytest.mark.parametrize("projected", [False, True])
def test_diagonal_context_uses_only_its_declared_rotations(ordinal, nexus, projected, monkeypatch):
    rng = np.random.default_rng(0)
    rows, prefix = chain.SHAPES[ordinal]
    q, k, v = [rng.uniform(-0.45, 0.45, (n, FEATURES)) for n in (rows, prefix, prefix)]
    q /= np.sqrt(FEATURES)
    k -= k[0].copy()
    scores = q @ k.T
    active = np.arange(prefix - rows + 1, prefix + 1)
    visible = np.arange(prefix) < active[:, None]

    # Assemble one packed tile independently from the production indexing.
    shape = (FEATURES, POSITIONS, chain.ROWS)
    q_slots, k_slots, v_slots, base_slots = [np.zeros(shape) for _ in range(4)]
    for row in range(rows):
        for diagonal in range(POSITIONS):
            position = (row + diagonal) % POSITIONS
            if position >= prefix:
                continue
            if nexus:
                base = (chain.NEXUS_ROW_SCALE / active[row]) ** (1 / NEXUS_DENOMINATOR)
                base_slots[:, diagonal, row] = base if visible[row, position] else 0
                q_slots[:, diagonal, row] = q[row] * base_slots[:, diagonal, row] / NEXUS_DENOMINATOR
            else:
                q_slots[:, diagonal, row] = q[row] / 2
            k_slots[:, diagonal, row] = k[position]
            v_slots[:, diagonal, row] = v[position]

    arithmetic = SlotOracle()
    if nexus:
        # Clear indexing oracle has no ciphertext-scale snap to compensate.
        arithmetic.context = None
        monkeypatch.setattr(chain, "_nexus_base_scale", lambda *_: base_slots[0])
        exp = (1 + scores / NEXUS_DENOMINATOR)**NEXUS_DENOMINATOR
        scale, iterations = chain.NEXUS_ROW_SCALE, chain.NEXUS_RECIPROCAL_ITERATIONS
    else:
        exp = np.polynomial.polynomial.polyval(scores / 2, chain.EXP_COEFFICIENTS)**2
        scale, iterations = chain.ROW_SCALE, chain.RECIPROCAL_ITERATIONS
    weights = np.where(visible, exp * (scale / active[:, None]), 0)
    denom = weights.sum(axis=1)
    expected = np.zeros(shape)
    context = weights @ v * ((1 - (1 - denom)**(2**iterations)) / denom)[:, None]
    if projected:
        context = 0.5 * context - 0.25 * np.roll(context, -1, axis=1)
    expected[:, 0, :rows] = context.T

    actual = chain.evaluate(
        arithmetic, q_slots.ravel(), k_slots.ravel(), v_slots.ravel(), ordinal=ordinal, nexus=nexus, projected=projected,
    )
    np.testing.assert_allclose(actual.reshape(shape), expected, atol=1e-12, rtol=0)
    row, first_feature, second_feature = chain.ROTATIONS
    expected_rotations = [first_feature] * 7 + [second_feature] * 7 + [row] * (2 * (POSITIONS - 1))
    assert arithmetic.rotations == expected_rotations + ([first_feature] if projected else [])


def test_encrypted_product_sum_aligns_inputs_and_checks_accumulator_level(tmp_path):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm import _native

    client, provider, _ = ckks.setup(
        seal, _native, tmp_path, depth=2, rotation_steps=(1, 2),
        relinearization=True, live_ciphertexts=8, queries=1, binding=b"\0" * 32,
    )
    try:
        arithmetic = provider.arithmetic
        repeats = client.encoder.slot_count() // 8
        row = np.arange(8) / 8
        other = (1 + row[::-1]) / 3
        operand = provider.load_input(client.encrypt_frame(other.tolist() * repeats))
        request = client.request(row.tolist() * repeats)

        def evaluate(a, query):
            lower = a.multiply_plain(operand, 0.5)
            with pytest.raises(ValueError, match="common level and scale"):
                a.sum_products(((query, operand), (query, lower)))
            with pytest.raises(ValueError, match="at least one pair"):
                a.sum_products(())
            result = a.sum_products(((query, lower), (operand, lower)), rotations=(1, 2))
            assert a.level(result) == 0 and result.scale == float(2**40) and result.size() == 2
            assert a.level(query) == a.level(operand) == 2
            assert a.level(lower) == 1
            counts = a.counts.copy()
            with pytest.raises(ValueError, match="packed projection requires an unused rescale level"):
                ckks.packed_diagonal_linear(a, result, ((1, 0.5),))
            assert a.counts == counts
            return result

        reply = provider.evaluate(request, evaluate)
        products = row * other / 2 + other**2 / 2
        expected = sum(np.roll(products, -shift) for shift in (0, 1, 3))
        np.testing.assert_allclose(client.receive(reply, 2), np.tile(expected, repeats), atol=1e-5, rtol=0)
        assert arithmetic.counts["rotations"] == 2
        assert arithmetic.counts["relinearizations"] == 1
        assert arithmetic.counts["rescales"] == 2  # Plaintext setup plus the whole sum.
    finally:
        client.retire()
        provider.retire()


def test_cachemir_gqa_reduction_across_key_and_value_packing_boundaries(tmp_path):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm import _native

    c = InterleavedGQACache
    client, provider = ckks_provider.open_session(
        seal, _native, tmp_path, operator=ckks_provider.GQA_CACHE,
        width=c.SLOTS, queries=c.QUERY_COUNT, binding=b"\0" * 32,
    )
    try:
        assert provider.process.pid != os.getpid()
        cache = ClientInterleavedGQA(client, provider)
        rng = np.random.default_rng(2)
        keys, values = rng.uniform(-0.2, 0.2, (2, c.TOKENS, c.HEAD_WIDTH))
        boundaries = {
            2: {"key": 1, "value": 4},
            3: {"key": 2, "value": 4},
            8: {"key": 4, "value": 4},
            9: {"key": 5, "value": 8},
        }
        for active, (key, value) in enumerate(zip(keys, values, strict=True), 1):
            query = rng.uniform(-0.2, 0.2, (c.HEADS, c.HEAD_WIDTH))
            result, scores = cache.attention_row(query, key, value)
            if active in boundaries:
                assert cache.ciphertext_counts == boundaries[active]
            dense = keys[:active] @ query.T / np.sqrt(c.HEAD_WIDTH)
            np.testing.assert_allclose(scores, np.broadcast_to(dense, scores.shape), atol=0.003, rtol=0)

            # Isolate the V contraction, then check the complete causal row
            # against an independent softmax of the dense dot products.
            for logits, atol in ((scores[0], 1e-5), (dense, 1e-4)):
                weights = np.exp(logits - logits.max(axis=0))
                weights /= weights.sum(axis=0)
                expected = weights.T @ values[:active]
                np.testing.assert_allclose(result, np.broadcast_to(expected, result.shape), atol=atol, rtol=0)

        counts = cache.operation_counts
        # 25 key reads use one product each, 10 value reads use four
        # products each. Both paths relinearize/rescale once per read.
        assert counts["ciphertext_multiplications"] == 65
        assert counts["relinearizations"] == c.QUERY_COUNT
        assert counts["rescales"] == c.QUERY_COUNT + counts["plaintext_multiplications"]
        assert client.next_ordinal == c.QUERY_COUNT
        assert not client.alive and client.decryptor is None
    finally:
        client.retire()
        provider.close()
    assert provider.process.returncode == 0
