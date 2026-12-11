"""Checkpoint-free CacheMir resident diagonal K/V discriminator.

Reuse the 4+2 route's physical append/anchor/attention recipe for two distinct
layers and a second decode append. L/R state and error are tested in slot
arithmetic only; the native route currently holds a single pair and anchor.
This does not exercise the separate paper-style interleaved K/V placement
(`Geometry`, `KeyLayout`, `ValueLayout`, `DerivedView`) or level-DAG execution.

First shared ingress is an evaluator-owned post-O-plus-skip residual as in
the THOR control. Bind every layer-local K/V owner and anchor to that same
response, source/plan, layer, absolute cursor, head, basis/scale/key epoch.
O/skip and RMSNorm/SwiGLU consume a derived read, never rescale, overwrite or
refresh retained K/V implicitly. Commit all layers' paired K/V at one step
barrier only after successful continuation; fail closed on stale position,
capacity, level, unknown/excess error, or failed staging. Production capacity
must charge original parents through commit, staged owners and append
operands, with derived views and actual backend scratch charged separately.
"""

from functools import reduce
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic
from pllm.runtime.ckks_diagonal_chain import (
    CONTEXT_CKKS_ATOL,
    EXP_COEFFICIENTS,
    FEATURES,
    POSITIONS,
    RECIPROCAL_ITERATIONS,
    ROW_SCALE,
    ROWS,
    evaluate,
    pack_attention_anchor,
    pack_attention_operands,
)
from pllm.runtime.ckks_reference import sum_rotated


SHAPES = ((4, 4), (1, 5), (1, 6))
SLOTS = FEATURES * POSITIONS * ROWS
APPEND_ERROR = 2**-21
RETAINED_ERROR_LIMIT = 3 * APPEND_ERROR
SCALE = FEATURES**-0.5


class Layer(NamedTuple):
    key: np.ndarray
    value: np.ndarray
    anchor: np.ndarray
    bound: float


class Slots(RoundedArithmetic):
    encoder = SimpleNamespace(slot_count=lambda: SLOTS)

    def rotate(self, value, step):
        return np.roll(value, -step)

    def sum_products(self, pairs, *, rotations):
        products = (self.multiply(left, right) for left, right in pairs)
        return sum_rotated(self, reduce(self.add, products), rotations)


def dense_context(q, key, value):
    """Independent causal polynomial and reciprocal, with no slot operations."""
    active = len(key) - len(q) + 1 + np.arange(len(q))
    keep = np.arange(len(key)) < active[:, None]
    logits = (q @ (key - key[0]).T) * SCALE
    assert np.max(np.abs(logits[keep])) <= 2
    root = np.polynomial.polynomial.polyval(logits / 2, EXP_COEFFICIENTS)
    weights = np.where(keep, root**2 * ROW_SCALE / active[:, None], 0)
    denominator = weights.sum(axis=1)
    assert np.max(np.abs(1 - denominator)) < 1
    inverse = (1 - (1 - denominator)**(2**RECIPROCAL_ITERATIONS)) / denominator
    return (weights @ value) * inverse[:, None]


def expected_resident(rows):
    """Independent raw diagonal slots; historical input is never repacked in step()."""
    padded = np.zeros((POSITIONS, FEATURES))
    padded[:len(rows)] = rows
    token = (np.arange(POSITIONS)[:, None] + np.arange(ROWS)) % POSITIONS
    return padded[token].transpose(2, 0, 1).ravel()


@pytest.mark.parametrize("fault", ["commit", "late-layer-fault", "late-layer-error-budget"])
def test_cachemir_append_only_two_layers_and_error_horizon(fault):
    rng = np.random.default_rng(475)
    inputs = rng.integers(-32, 33, size=(2, 3, 6, FEATURES)) / 256
    a = Slots(43)
    committed = (0, ())

    key_direction = expected_resident(np.broadcast_to((-1.0)**np.arange(POSITIONS)[:, None],
                                                       (POSITIONS, FEATURES)))

    def step(ordinal, increments, *, fault=None):
        nonlocal committed
        cursor, parents = committed
        if cursor != ordinal or ordinal >= len(SHAPES):
            raise ValueError("stale or exhausted CacheMir step")
        rows, prefix = SHAPES[ordinal]
        staged = []
        for layer, (q, new_key, new_value) in enumerate(increments):
            parent = parents[layer] if parents else None
            append_error = 2 * APPEND_ERROR if layer == 1 and fault == "late-layer-error-budget" else APPEND_ERROR
            bound = append_error + (parent.bound if parent is not None else 0)
            if bound > RETAINED_ERROR_LIMIT:
                raise ValueError("CacheMir retained error budget exhausted")
            q, key, value = pack_attention_operands(
                q, new_key, new_value, SCALE,
                ordinal=ordinal, slots=SLOTS, resident=True, shapes=SHAPES,
            )
            # Directed full-slot owner errors, including nominal zero slots,
            # represent interference from previously allocated rows.
            key = a.add_plain(key, append_error * key_direction)
            value = a.add_plain(value, -append_error)
            if parent is None:
                anchor = a.encode(pack_attention_anchor(new_key[0], SLOTS))
            else:
                key = a.add(parent.key, key)
                value = a.add(parent.value, value)
                anchor = parent.anchor
            staged.append(Layer(key, value, anchor, bound))
            if fault == "late-layer-fault" and layer == 1:
                raise RuntimeError("injected late-stage failure")
            result = evaluate(a, a.encode(q), a.add(key, -anchor), value,
                              ordinal=ordinal, shapes=SHAPES)
            # In the native extension these checks belong outside the
            # evaluator. The dense oracle sees the full synthetic history.
            query, history_key, history_value = inputs[layer]
            context = dense_context(query[prefix - rows:prefix], history_key[:prefix], history_value[:prefix])
            expected = np.zeros((FEATURES, POSITIONS, ROWS))
            expected[:, 0, :rows] = context.T
            np.testing.assert_allclose(result, expected.ravel(), atol=CONTEXT_CKKS_ATOL, rtol=0)
            assert bound == (ordinal + 1) * APPEND_ERROR
            np.testing.assert_array_equal(key - expected_resident(history_key[:prefix]), bound * key_direction)
            np.testing.assert_array_equal(value - expected_resident(history_value[:prefix]), -bound)
        committed = cursor + 1, tuple(staged)

    for ordinal, (rows, prefix) in enumerate(SHAPES):
        increments = inputs[:, :, prefix - rows:prefix]
        previous = committed
        snapshots = [Layer(layer.key.copy(), layer.value.copy(), layer.anchor.copy(), layer.bound)
                     for layer in previous[1]]
        if fault != "commit" and ordinal == 2:
            exception, message = (RuntimeError, "late-stage") if fault == "late-layer-fault" else (
                ValueError, "retained error budget")
            with pytest.raises(exception, match=message):
                step(ordinal, increments, fault=fault)
            assert committed is previous
        else:
            step(ordinal, increments)
            with pytest.raises(ValueError, match="stale"):
                step(ordinal, increments)
        for layer, snapshot in zip(previous[1], snapshots, strict=True):
            for current, original in zip(layer, snapshot, strict=True):
                np.testing.assert_array_equal(current, original)

    if fault == "commit":
        with pytest.raises(ValueError, match="exhausted"):
            step(len(SHAPES), ())
