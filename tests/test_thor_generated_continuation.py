"""Checkpoint-free THOR packing/refresh discriminator; no HE or trained claim.

First shared ingress is the encrypted post-O-plus-original-skip tile, not the
opened one-head context from the 4+2 SEAL harness. Bind response, source/plan,
layer, absolute rows, physical slots and ordered basis/scale/key epoch before
using source gamma and SwiGLU. Keep the skip through the down projection.

The current 43-bit continuation takes the 4096-slot, stride-32 width-128 tile
at 20 towers (attention result), accounting for the O/skip projection's level,
and terminates at 2 towers. Its next pre-attention ingress is stride 4 at 53
towers. A real same-context depth recovery and ciphertext-only layout transform
must preserve all live lanes, zero support and a composed error certificate.
This test prices one straightforward repack; it does not select a bootstrap or
claim that seven mask levels are necessary for every possible transform.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from pllm.runtime.ckks_diagonal_chain import pack_diagonal_zero
from pllm.runtime.ckks_mlp import packed_mlp_residual


WIDTH = 128
SLOTS = 4096
STRIDE = 32
NEXT_STRIDE = 4
NEXT_INGRESS_TOWERS = 53
REFRESH_PERTURBATION = 2**-23


class Slots(RoundedArithmetic):
    encoder = SimpleNamespace(slot_count=lambda: SLOTS)

    def rotate(self, value, step):
        return np.roll(value, -step)


def compact_features(a, source, rows):
    """Shift each feature bit down three positions, low bits first."""
    slots = np.arange(SLOTS)
    supported = slots % STRIDE < rows
    for bit in (STRIDE << i for i in range(WIDTH.bit_length() - 1)):
        move = (slots & bit) != 0
        shifted = a.multiply_plain(source, (move & supported).astype(float))
        kept = a.multiply_plain(source, (~move & supported).astype(float))
        source = a.add(kept, a.rotate(shifted, bit - bit // 8))
        # Subsequent stages inherit the support from the first mask.
        supported = True
    return source


@pytest.mark.parametrize("rows", [4, 1], ids=["prefill", "decode"])
def test_thor_post_mlp_cross_layer_layout_and_refresh_floor(rows):
    rng = np.random.default_rng(381 + rows)
    residual = rng.choice((-1.0, 1.0), size=(rows, WIDTH)) * rng.uniform(0.047, 0.058, (rows, WIDTH))
    # Pack ordered 64-channel halves exactly as diagonal-zero blocks on the
    # attention side. Concatenation here is fixture assembly before encryption.
    ingress = np.concatenate([pack_diagonal_zero(block, SLOTS)[:SLOTS // 2]
                              for block in np.split(residual, 2, axis=1)])
    identity = np.eye(WIDTH)
    gamma = np.linspace(0.8, 1.2, WIDTH)
    gate = np.roll(identity, 1, axis=1) / 4
    up = np.roll(identity, 9, axis=1) / 8
    down = np.roll(identity, 3, axis=1) / 32
    options = dict(active_rows=rows, row_stride=STRIDE, epsilon=1e-6, input_gain=16,
                   rotation_keys=(32, 64, 256, 512, 2048))
    energy = np.mean(residual**2, axis=1, keepdims=True) + options["epsilon"]
    assert np.all((0.5 <= 16**2 * energy) & (16**2 * energy <= 2))
    normalized = residual / np.sqrt(energy) * gamma
    gate_ref = normalized @ gate.T
    assert np.max(np.abs(gate_ref)) < 3
    terminal = residual + (gate_ref / (1 + np.exp(-gate_ref)) * (normalized @ up.T)) @ down.T

    a = Slots(43)
    out = packed_mlp_residual(a, a.encode(ingress), gamma, gate, up, down, **options)
    expected_before = np.zeros((WIDTH, STRIDE))
    expected_before[:, :rows] = terminal.T
    np.testing.assert_allclose(out, expected_before.ravel(), atol=1e-7, rtol=0)

    # Add directed errors to live and padding lanes. This stand-in models a
    # bounded perturbation, not CKKS refresh or native mask precision.
    perturbation = np.full((WIDTH, STRIDE), REFRESH_PERTURBATION)
    perturbation[:, :rows] = REFRESH_PERTURBATION * np.sign(residual.T)
    next_input = compact_features(a, a.add(out, perturbation.ravel()), rows)
    expected_next = np.zeros((SLOTS // NEXT_STRIDE, NEXT_STRIDE))
    expected_next[:WIDTH, :rows] = terminal.T
    error = np.max(np.abs(next_input - expected_next.ravel()))
    assert REFRESH_PERTURBATION / 2 < error <= 1e-7 + REFRESH_PERTURBATION
    assert not np.any(next_input.reshape(-1, NEXT_STRIDE)[WIDTH:])
    assert not np.any(next_input.reshape(-1, NEXT_STRIDE)[:, rows:])
    # A same-length reinterpretation must fail even with no refresh error.
    assert np.max(np.abs(out - expected_next.ravel())) > 0.04

    plan = PackedSchedule(SLOTS, 19, unary=True)
    result = packed_mlp_residual(plan, 0, gamma, gate, up, down, **options)
    assert plan.towers[result] == 2
    with pytest.raises(ValueError, match="exhausts"):
        compact_features(plan, result, rows)
    restored = PackedSchedule(SLOTS, NEXT_INGRESS_TOWERS, unary=True)
    result = compact_features(restored, 0, rows)
    assert restored.towers[result] == 46 < NEXT_INGRESS_TOWERS
    # This is an arithmetic quote, not an available basis or a key budget.
    repack_depth = WIDTH.bit_length() - 1
    restored = PackedSchedule(SLOTS, NEXT_INGRESS_TOWERS + repack_depth, unary=True)
    result = compact_features(restored, 0, rows)
    assert restored.towers[result] == NEXT_INGRESS_TOWERS
