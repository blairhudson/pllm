"""Packed reduction regressions using generated attention rows."""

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

    add = add_plain = staticmethod(np.add)
    multiply = multiply_plain = staticmethod(np.multiply)
    negate = staticmethod(np.negative)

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
def test_diagonal_context_uses_only_its_declared_rotations(ordinal, nexus, monkeypatch):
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
    expected[:, 0, :rows] = (weights @ v * ((1 - (1 - denom)**(2**iterations)) / denom)[:, None]).T

    actual = chain.evaluate(
        arithmetic, q_slots.ravel(), k_slots.ravel(), v_slots.ravel(), ordinal=ordinal, nexus=nexus,
    )
    np.testing.assert_allclose(actual.reshape(shape), expected, atol=1e-12, rtol=0)
    row, first_feature, second_feature = chain.ROTATIONS
    assert arithmetic.rotations == [first_feature] * 7 + [second_feature] * 7 + [row] * (2 * (POSITIONS - 1))


def test_cachemir_gqa_reduction_at_key_packing_boundary(tmp_path):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm import _native

    c = InterleavedGQACache
    # Use the benchmark's actual shallow CKKS parameters with only three
    # generated cache rows. Exercise resident operands through framed reads.
    client, provider, _ = ckks.setup(
        seal, _native, tmp_path, binding=b"\0" * 32, relinearization=True, queries=c.QUERY_COUNT,
        **ckks_provider._options(ckks_provider.GQA_CACHE, c.SLOTS, c.QUERY_COUNT),
    )
    try:
        cache = c(provider.arithmetic, _native)
        packer = ClientInterleavedGQA(client, None)
        rng = np.random.default_rng(2)
        keys, values = rng.uniform(-0.2, 0.2, (2, 3, c.HEAD_WIDTH))
        for key, value in zip(keys, values, strict=True):
            packed = [packer._pack(np.broadcast_to(row, (c.HEADS, c.HEAD_WIDTH))) for row in (key, value)]
            encrypted_key, encrypted_value = [provider.load_input(client.encrypt_frame(slots)) for slots in packed]
            cache.append(encrypted_key, encrypted_value)
        assert cache.ciphertext_counts == {"key": 2, "value": 4}

        def read(family, index, slots):
            request = client.request(slots)
            reply = provider.evaluate(request, lambda _, x: cache.read(family, index, x))
            return np.asarray(client.receive(reply, c.DEPTH)).reshape(packer.repeats, c.SLOTS, c.HEADS, c.CHUNKS)

        heads = c.HEADS
        queries = rng.uniform(-0.2, 0.2, (heads, c.HEAD_WIDTH)) / np.sqrt(c.HEAD_WIDTH)
        packed_q = packer._pack(queries, replicate_tokens=True)
        rotations = provider.arithmetic.counts["rotations"]
        scores = np.concatenate([read("key", i, packed_q)[:, :c.KEY_TILE, :, 0] for i in range(2)], axis=1)
        assert provider.arithmetic.counts["rotations"] - rotations == 2 * len(c.SCORE_REDUCTION)
        expected = np.tile((keys @ queries.T)[None, :, :], (packer.repeats, 1, 1))
        np.testing.assert_allclose(scores[:, :3], expected, atol=0.003, rtol=0)

        weights = np.exp(scores[0, :3] - scores[0, :3].max(axis=0))
        weights /= weights.sum(axis=0)
        plane = np.zeros((c.SLOTS, c.HEADS, c.CHUNKS))
        plane[:len(weights)] = weights[:, :, None]
        result = read("value", 0, packer._slots(plane))[:, ::c.KEY_TILE]
        result = result.transpose(0, 2, 3, 1).reshape(packer.repeats, heads, c.HEAD_WIDTH)
        expected = np.tile((weights.T @ values)[None, :, :], (packer.repeats, 1, 1))
        np.testing.assert_allclose(result, expected, atol=1e-5, rtol=0)
    finally:
        client.retire()
        provider.retire()
