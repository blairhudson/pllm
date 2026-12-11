"""Sparse generated-only fixture for the protected resident context discriminator."""

import numpy as np

from examples.benchmarks import qwen_bumblebee_resident_qk as resident


def fixture():
    key = resident.key
    rows = np.zeros((5, key.WIDTH), dtype=np.float32)
    rows[:, 0] = np.sqrt(key.WIDTH / 2) * np.array([1, -1, 0, -1, 1])
    rows[:, 1] = np.sqrt(key.WIDTH / 2)
    rows[2, 1] = np.sqrt(key.WIDTH)
    gamma = np.ones(key.WIDTH, dtype=np.float32)

    def projection(width, coefficient):
        matrix = np.zeros((width, key.WIDTH), dtype=np.float32)
        matrix[:, 0] = coefficient
        return matrix, np.zeros(width, dtype=np.float32)

    value = projection(key.CHANNELS, 2**-4)
    value[0][key.DIM::2, 0] *= -1
    return rows, gamma, projection(key.CHANNELS, 2**-7), value, projection(key.WIDTH, 3 * 2**-9)
