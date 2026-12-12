from bisect import bisect_right
from math import isqrt
from random import Random

import pytest

from exact_energy_reference import (
    HALF, ONE, checked_tree_energy, release_tokens, rms_row, two_selection_result,
)
from oracle import Trace, norm


WIDTH = 896
GAMMA = (ONE,) * WIDTH
ZERO = (0,) * WIDTH


def independent_rms(row, gamma):
    energy = 1 + sum(pow(value, 2) for value in row)
    if energy > HALF - 1:
        return (0,) * len(row), False

    # Select the greatest integer bin edge at or below S, then solve the
    # reciprocal inequality by bisection rather than integer sqrt.
    edges = sorted((index << exponent, index, exponent)
                   for exponent in range(49) for index in range(128, 256))
    edge, _, _ = edges[bisect_right(edges, (128 * energy, 256, 49)) - 1]
    low, high = 0, 1 << 31
    while low + 1 < high:
        middle = (low + high) // 2
        if middle * middle * edge <= (1 << 55) * len(row):
            low = middle
        else:
            high = middle
    return tuple(divmod(divmod(value * low, ONE)[0] * weight, ONE)[0]
                 for value, weight in zip(row, gamma)), True


def row_with_energy(energy):
    # Base-four digits give an exact sum of squares without a root search.
    row = []
    for shift in range(25):
        row.extend([1 << shift] * ((energy >> (2 * shift)) & 3))
    return tuple(row) + ZERO[len(row):]


@pytest.mark.parametrize(("row", "valid"), [
    ((isqrt((HALF - 2) // WIDTH) + 1,) + ZERO[1:], True),
    ((isqrt((HALF - 2) // WIDTH) + 1,) * WIDTH, False),
    ((-HALF,) + ZERO[1:], False),
    ((HALF - 1,) + ZERO[1:], False),
    (row_with_energy(HALF - 2), True),
    (row_with_energy(HALF - 1), False),
    ((1 << 25,) + ZERO[1:], False),  # Square aliases zero in A50.
])
def test_exact_energy_admission(row, valid):
    expected = independent_rms(row, GAMMA)
    assert expected[1] is valid
    assert rms_row(row, GAMMA) == expected
    # Every larger coordinate is a guaranteed energy failure. Masking before
    # squaring bounds the whole, unreduced sum to one unsigned 59-bit word.
    limit = isqrt(HALF - 2)
    bounded = [value if abs(value) <= limit else 0 for value in row]
    denominator = sum(value * value for value in bounded) + 1
    assert denominator < 1 << 59
    assert (bounded == list(row) and denominator < HALF) is valid
    assert checked_tree_energy(row) == (
        sum(value * value for value in row) + 1 if valid else 1, valid
    )


@pytest.mark.parametrize("row", [
    (1 << 24, -(1 << 24), 1 << 24, -(1 << 24), 7),  # A50 wrap aliases 49.
    (1 << 24, 0, -(1 << 24)),  # Odd tail must still join the root.
    (0,) * (WIDTH - 1) + (-(1 << 25),),  # Invalid last leaf survives odd levels.
    (-(1 << 24), 4, -7),
    (-1,),
    ZERO,
])
def test_checked_tree_partial_validity(row):
    energy = sum(value * value for value in row)
    valid = energy <= HALF - 2
    assert checked_tree_energy(row) == (energy + 1 if valid else 1, valid)


def test_reciprocal_bucket_and_both_signed_floors():
    rng = Random(164)
    for exponent in (6, 7, 8, 20, 47, 48):
        for mantissa in (128, 129, 255):
            edge = (mantissa << exponent) // 128
            for delta in (-1, 0, 1):
                row = row_with_energy(edge + delta - 1)
                row = tuple(-value if index % 2 == 0 else value
                            for index, value in enumerate(row))
                gamma = tuple(rng.randrange(-3 * ONE, 3 * ONE) for _ in row)
                assert rms_row(row, gamma) == independent_rms(row, gamma)
    with pytest.raises(ValueError, match="signed50"):
        rms_row((1,) + ZERO[1:], (HALF - 1,) + GAMMA[1:])


def test_existing_scalar_norm_agrees_where_coordinate_guard_is_satisfied():
    boundary = isqrt((HALF - 2) // WIDTH)
    row = (-boundary, boundary, -1, 1) + ZERO[4:]
    gamma = (ONE + 7, -ONE + 3, -17, 7) + GAMMA[4:]
    assert rms_row(row, gamma) == (
        tuple(norm([row], gamma, ZERO, "rms", Trace(), "rms")[0]), True)


def test_width896_one_past_coordinate_guard_depends_on_complete_row():
    boundary = isqrt((HALF - 2) // WIDTH)
    value = -(boundary + 1)
    sparse = (value,) + ZERO[1:]
    dense = (value,) * WIDTH
    gamma = (-ONE,) + GAMMA[1:]
    # Same offending coordinate for the scalar guard, opposite decisions for
    # the ordinary complete-row guard. Failures zero the whole row after affine.
    assert abs(sparse[0]) == abs(dense[0]) > boundary
    output, valid = rms_row(sparse, gamma)
    assert valid and output[0] > 0 and output[1:] == ZERO[1:]
    assert rms_row(dense, gamma) == (ZERO, False)


@pytest.mark.parametrize(("bad_token", "expected", "released"), [
    (None, ((2, 3), True), (2, 3)),
    (0, ((0, 0), False), None),
    (1, ((0, 0), False), None),
    (2, ((0, 0), False), None),
])
def test_padding_and_feedback_keep_failure_sticky_and_mask_both_selections(
        bad_token, expected, released):
    bad = (1 << 25,) + ZERO[1:]
    embedding = {0: ZERO, 1: (ONE,) + ZERO[1:], 2: (-ONE,) + ZERO[1:]}
    if bad_token is not None:
        embedding[bad_token] = bad
    seen = []

    def select(row):
        seen.append(row)
        return (2, 3)[len(seen) - 1]

    def normalize(row, gamma):
        _, valid = checked_tree_energy(row)
        return rms_row(row, gamma) if valid else (ZERO, False)

    masked, valid = two_selection_result(embedding, 1, GAMMA, select, normalize=normalize)
    assert (masked, valid) == expected
    assert release_tokens(masked, valid) == released
    assert seen == [independent_rms(embedding[token], GAMMA)[0] for token in (1, 2)]
