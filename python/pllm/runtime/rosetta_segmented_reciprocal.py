"""Numeric contract for the experimental CGGI selector/CKKS reciprocal.

This profile is for a maximum-shifted four-entry softmax row. It selects
four continuous secants and refines their result in CKKS. It is distinct
from ROSETTA's encrypted affine accumulator and floor-index protocol.
"""

from fractions import Fraction


ENDPOINTS = (Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4))
THRESHOLDS = ENDPOINTS[1:-1]
SECANTS = tuple(
    (-1 / (lower * upper), 1 / lower + 1 / upper)
    for lower, upper in zip(ENDPOINTS, ENDPOINTS[1:])
)
SLOPE_JUMPS = tuple(right[0] - left[0] for left, right in zip(SECANTS, SECANTS[1:]))
REFINEMENTS = 2
SEED_RELATIVE_ERROR = max(
    (upper - lower) ** 2 / (4 * lower * upper)
    for lower, upper in zip(ENDPOINTS, ENDPOINTS[1:])
)
APPROXIMATION_ABS_ERROR = SEED_RELATIVE_ERROR ** (2 ** REFINEMENTS) / ENDPOINTS[0]


def ideal_reciprocal(denominator: Fraction) -> Fraction:
    """Evaluate the clear circuit with ideal selector bits and exact arithmetic."""
    if not isinstance(denominator, Fraction) or not ENDPOINTS[0] <= denominator <= ENDPOINTS[-1]:
        raise ValueError("expected an exact denominator in [1, 4]")
    slope, intercept = SECANTS[-1]
    estimate = slope * denominator + intercept
    for threshold, jump in zip(THRESHOLDS, SLOPE_JUMPS):
        if denominator < threshold:
            estimate -= jump * (denominator - threshold)
    for _ in range(REFINEMENTS):
        estimate *= 2 - denominator * estimate
    return estimate


def selector_error_at(denominator: Fraction, absolute_phase_radius: Fraction) -> Fraction:
    """Bound seed error from adjacent-sign ambiguity for an admitted phase radius.

    The radius is in denominator units and must be established independently
    by the backend. This does not bound other errors such as modular wrap,
    PBS failures, approximate CKKS output bits, or CKKS rounding.
    """
    if not isinstance(denominator, Fraction) or not ENDPOINTS[0] <= denominator <= ENDPOINTS[-1]:
        raise ValueError("expected an exact denominator in [1, 4]")
    if not isinstance(absolute_phase_radius, Fraction) or absolute_phase_radius < 0:
        raise ValueError("expected a nonnegative exact phase radius")
    return sum((
        jump * abs(denominator - threshold)
        for threshold, jump in zip(THRESHOLDS, SLOPE_JUMPS)
        if abs(denominator - threshold) <= absolute_phase_radius
    ), Fraction())
