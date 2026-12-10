from itertools import product
from random import Random

import pytest

from benchmarks.research import prime_ring_rotation as ring
from benchmarks.research.lwe_key_switch_rows import Rounding
from benchmarks.research.lwe_sampled_row_switch import run


def clear_phase(ciphertext, secret):
    # Independent output-diagonal oracle; public test keys only.
    mask, body = ciphertext
    return tuple(
        (value - sum(
            (-1 if i > j else 1) * a * secret[(j - i) % ring.DEGREE]
            for i, a in enumerate(mask)
        )) % ring.MODULUS
        for j, value in enumerate(body)
    )


@pytest.mark.parametrize("bit", [0, 1])
def test_external_product_phase(bit):
    random = Random(21)
    key = (1, -1, 0, 1)
    selector = ring.sample_selector(bit, key, random)
    cases = [
        ((ring.MODULUS - 1, 0, 1, 256), (0, 255, 256, ring.MODULUS - 1)),
        tuple(tuple(random.randrange(ring.MODULUS) for _ in range(4)) for _ in range(2)),
    ]
    for ciphertext in cases:
        assert clear_phase(ring.external_product(ciphertext, selector), key) == tuple(
            bit * word for word in clear_phase(ciphertext, key)
        )


def test_generated_blind_rotation_matches_clear_lut_at_every_phase():
    random = Random(23)
    key = (1, -1, -1, 1)
    lut = (33, 61, 125, 239)
    accumulator = ring.encrypt(tuple(random.randrange(ring.MODULUS) for _ in key), key, lut)
    extended = lut + tuple(-word % ring.MODULUS for word in lut)
    for bits in product((0, 1), repeat=2):
        selectors = tuple(ring.sample_selector(bit, key, random) for bit in bits)
        for mask in [(0, 0), (1, 3), (7, 4)]:
            for phase in range(ring.GRID):
                body = (phase + sum(a * s for a, s in zip(mask, bits, strict=True))) % ring.GRID
                result = ring.blind_rotate(accumulator, mask, body, selectors)
                assert clear_phase(result, key) == tuple(
                    extended[(phase + index) % ring.GRID] for index in range(ring.DEGREE)
                )


@pytest.mark.parametrize("rounding", list(Rounding))
def test_generated_lut_crosses_role_boundary(tmp_path, rounding):
    assert run(tmp_path, rounding, rotate_lut=True) == (868, 1)
    assert list(tmp_path.iterdir()) == []
