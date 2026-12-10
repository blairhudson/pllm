from fractions import Fraction
from itertools import product
from random import Random

import pytest

from benchmarks.research import prime_ring_rotation as ring
from benchmarks.research.lwe_key_switch_rows import Rounding, switch_modulus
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


def signed_margin(words, secret, rounded, segment):
    """Independent rational oracle: both signed distances from the cell edges."""
    ideal = Fraction(words[-1] - sum(a * s for a, s in zip(words[:-1], secret, strict=True)), ring.MODULUS)
    quantized = Fraction(rounded[-1] - sum(
        a * s for a, s in zip(rounded[:-1], secret, strict=True)
    ), ring.GRID)
    center = Fraction(segment, ring.GRID)
    half_cell = Fraction(1, 2 * ring.GRID)
    signed = (ideal - center + Fraction(1, 2)) % 1 - Fraction(1, 2)
    residual = (quantized - ideal + Fraction(1, 2)) % 1 - Fraction(1, 2)
    displacement = signed + residual
    return half_cell + displacement, half_cell - displacement


@pytest.mark.parametrize("rounding", list(Rounding))
def test_off_grid_noisy_rotation_margin_and_full_phase(rounding):
    random = Random(37)
    key = (1, -1, 0, 1)
    lut = (33, 61, 125, 239)
    noisy_lut = ring.add_noise(lut, random)
    acc = ring.encrypt(tuple(random.randrange(ring.MODULUS) for _ in key), key, noisy_lut)
    extended = lut + tuple(-word % ring.MODULUS for word in lut)
    for bits in product((0, 1), repeat=2):
        selectors = tuple(ring.sample_selector(bit, key, random, noisy=True) for bit in bits)
        for segment in range(ring.GRID):
            for e in (-1, 1):
                mask = (ring.MODULUS - 1, ring.MODULUS // 17)
                # The second component is nearer a half-cell than a center;
                # choose zero selector here so its residual stays below budget.
                if bits[1]:
                    mask = (ring.MODULUS - 1, ring.MODULUS // 127)
                center = round(Fraction(segment * ring.MODULUS, ring.GRID))
                body = (center + sum(a * s for a, s in zip(mask, bits, strict=True)) + e) % ring.MODULUS
                rounded = ring.round_rotation((*mask, body), rounding)
                left, right = signed_margin((*mask, body), bits, rounded, segment)
                assert min(left, right) == Fraction(1, 2 * ring.GRID)
                phase = clear_phase(ring.blind_rotate(acc, rounded[:-1], rounded[-1], selectors), key)
                for index, word in enumerate(phase):
                    error = (word - extended[(segment + index) % ring.GRID] + ring.MODULUS // 2) % ring.MODULUS
                    assert abs(error - ring.MODULUS // 2) <= ring.ACCUMULATOR_NOISE_BOUND


def test_half_cell_variants_and_strict_fixture_margin():
    q = ring.MODULUS
    boundary = q // (2 * ring.GRID)
    words = (0, 0, boundary)
    binary = switch_modulus(words, q, ring.GRID, Rounding.PINNED_BINARY64)
    exact = switch_modulus(words, q, ring.GRID, Rounding.EXACT_HALF_UP)
    assert binary == (0, 0, 1) and exact == (0, 0, 0)
    assert min(signed_margin(words, (0, 0), binary, 0)) < 0
    assert min(signed_margin(words, (0, 0), exact, 0)) > 0
    for rounding in Rounding:
        assert ring.round_rotation((0, 0, boundary - 2), rounding) == (0, 0, 0)
        assert ring.round_rotation((0, 0, boundary + 2), rounding) == (0, 0, 1)
        for offset in (0, 1):
            with pytest.raises(ValueError, match="uncertified LUT segment margin"):
                ring.round_rotation((0, 0, boundary + offset), rounding)


@pytest.mark.parametrize("rounding", list(Rounding))
def test_noisy_off_grid_lut_crosses_role_boundary(tmp_path, rounding):
    assert run(tmp_path, rounding, off_grid=True) == (868, 1)
    assert list(tmp_path.iterdir()) == []
