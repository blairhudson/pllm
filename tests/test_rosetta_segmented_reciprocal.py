from fractions import Fraction

import pytest

from pllm.runtime.rosetta_segmented_reciprocal import (
    APPROXIMATION_ABS_ERROR,
    ideal_reciprocal,
    selector_error_at,
)


def test_segmented_reciprocal_matches_independent_barycentric_oracle():
    domain = (Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4))
    for left, right in zip(domain, domain[1:]):
        for i in range(65):
            weight = Fraction(i, 64)
            x = left * (1 - weight) + right * weight
            secant = (1 - weight) / left + weight / right
            exact = 1 / x
            expected = (1 - (1 - x * secant) ** 4) / x
            assert ideal_reciprocal(x) == expected
            assert 0 <= exact - expected <= APPROXIMATION_ABS_ERROR
    assert APPROXIMATION_ABS_ERROR == Fraction(1, 24 ** 4)


def test_selector_at_threshold_is_continuous_and_ambiguity_is_local():
    margin = Fraction(1, 128)
    assert selector_error_at(Fraction(2), margin) == 0
    assert selector_error_at(Fraction(2) - margin, margin) == margin / 6
    assert selector_error_at(Fraction(2) + margin, margin) == margin / 6
    assert selector_error_at(Fraction(2) + 2 * margin, margin) == 0


@pytest.mark.parametrize("value", [Fraction(127, 128), Fraction(513, 128), 2.0])
def test_rejects_outside_exact_experiment_domain(value):
    with pytest.raises(ValueError, match=r"\[1, 4\]"):
        ideal_reciprocal(value)
    with pytest.raises(ValueError, match=r"\[1, 4\]"):
        selector_error_at(value, Fraction(1, 128))
