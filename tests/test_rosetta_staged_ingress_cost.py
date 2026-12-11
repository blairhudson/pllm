"""Independent checks of the priced fixed-width arithmetic on public fixtures."""

from fractions import Fraction

import pytest

from benchmarks.research.rosetta_guarded_q25 import FORWARD_WIDTH
from benchmarks.research.rosetta_split_owner import (
    ALIGNMENT,
    ALIGNED_CODE,
    M,
    Q25,
    RAW_CODE,
    oracle_only_round,
    oracle_only_seal,
)
from benchmarks.research.rosetta_staged_ingress_cost import (
    ALIGNED_ROUNDING_CONSTANT,
    MASK_BITS,
    NUMERATOR_WIDTH,
    REDUCED_WIDTH,
)


def fixed_width_body(left, right, body0, body1):
    word_mask = Q25 - 1
    p = (left + right) & ((1 << REDUCED_WIDTH) - 1)
    p = p - M if p >= M else p
    numerator = ((p << MASK_BITS) + ALIGNED_ROUNDING_CONSTANT) & ((1 << NUMERATOR_WIDTH) - 1)
    remainder, low_quotient = 0, 0
    for bit in reversed(range(NUMERATOR_WIDTH)):
        remainder = (remainder << 1) | ((numerator >> bit) & 1)
        assert remainder < 1 << REDUCED_WIDTH
        take = remainder >= M
        if take:
            remainder -= M
        low_quotient = ((low_quotient << 1) | take) & word_mask
    return (low_quotient + body0 + body1) & word_mask


def test_aligned_constant_full_domain_width():
    assert M % 2 == 1
    assert 2 * (M - 1) < 1 << REDUCED_WIDTH
    assert ALIGNED_ROUNDING_CONSTANT + (M - 1) * Q25 < 2 * M * Q25 < 1 << NUMERATOR_WIDTH
    assert NUMERATOR_WIDTH == 86
    assert (RAW_CODE, ALIGNMENT, ALIGNED_CODE) == (23_410, -16_370, 7_040)
    p = round(Fraction(RAW_CODE * M, Q25))
    assert fixed_width_body(M - 1, p + 1, 0, 0) == ALIGNED_CODE


@pytest.mark.parametrize("raw_code", [
    0, -ALIGNMENT - 1, -ALIGNMENT, RAW_CODE, Q25 // 2, Q25 - 1,
])
def test_aligned_rounding_boundary_matches_frozen_seal(raw_code):
    below = ((2 * raw_code + 1) * M) // (2 * Q25)
    zero = (0,) * FORWARD_WIDTH
    for phase in (0, below, below + 1, M - 1):
        for left, right in ((0, phase), (M - 1, (phase + 1) % M)):
            centered = phase if phase <= M // 2 else phase - M
            expected = (round(Fraction(centered * Q25, M)) + ALIGNMENT) % Q25
            assert fixed_width_body(left, right, 0, 0) == expected
            assert (oracle_only_round(left, right) + ALIGNMENT) % Q25 == expected
            for body0, body1, noise in ((Q25 - 1, 0, -1), (Q25 - 1, 2, 1)):
                assert fixed_width_body(left, right, body0, body1) == (
                    oracle_only_seal(left, right, zero, zero, noise)[-1]
                )
