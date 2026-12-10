from types import SimpleNamespace

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from pllm.runtime.ckks_mlp import packed_mlp_residual


class Slots(RoundedArithmetic):
    def __init__(self, slots):
        super().__init__(43)
        self.encoder = SimpleNamespace(slot_count=lambda: slots)

    def rotate(self, value, step):
        return np.roll(value, -step)


def test_packed_gated_mlp_matches_unpacked_oracle_and_depth():
    # Three hidden features and five intermediate features in eight padded
    # feature lanes. Two active rows exercise striding and zero padding.
    rng = np.random.default_rng(3)
    hidden = np.array([[0.8, -1.1, 0.9], [-0.9, 0.8, 1.0]])
    gamma = np.array([0.7, 1.2, 0.9])
    gate = rng.uniform(-0.5, 0.5, size=(5, 3))
    up = rng.uniform(-0.5, 0.5, size=(5, 3))
    down = rng.uniform(-0.5, 0.5, size=(3, 5))
    epsilon = 1e-6
    options = dict(active_rows=2, row_stride=4, epsilon=epsilon, input_gain=1,
                   rotation_keys=(4, 8, 16), baby_count=2)
    slots = np.zeros((8, 4))
    slots[:3, :2] = hidden.T
    expected = np.zeros_like(slots)
    normalized = hidden / np.sqrt(np.mean(hidden**2, axis=1, keepdims=True) + epsilon) * gamma
    gate_ref = normalized @ gate.T
    expected[:3, :2] = (hidden + (gate_ref / (1 + np.exp(-gate_ref)) * (normalized @ up.T)) @ down.T).T

    result = packed_mlp_residual(Slots(slots.size), slots.ravel(), gamma, gate, up, down, **options)
    np.testing.assert_allclose(result.reshape(slots.shape), expected, atol=2e-6, rtol=0)
    assert np.count_nonzero(result.reshape(slots.shape)[:, 2:]) == 0
    assert np.count_nonzero(result.reshape(slots.shape)[3:]) == 0

    schedule = PackedSchedule(slots.size, 19, unary=True)
    terminal = packed_mlp_residual(schedule, 0, gamma, gate, up, down, **options)
    assert schedule.towers[terminal] == 2
