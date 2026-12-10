"""Exact public bounds for an integer common-scale attention score."""
from fractions import Fraction


def common_scale_factor(source_scale: Fraction, target_scale: Fraction, shift: int) -> int:
    """Quote the same public multiplier used by the private centered lift."""
    if not (isinstance(source_scale, Fraction) and isinstance(target_scale, Fraction)
            and source_scale > 0 and target_scale > 0 and type(shift) is int and 1 <= shift <= 30):
        raise ValueError("invalid common-scale ratio")
    factor = round(source_scale / target_scale * (1 << shift))
    if not 1 <= factor <= 1 << 27:
        raise ValueError("common-scale ratio is outside the centered-lift contract")
    return factor


def common_scale_qk_bound(query, key, *, target_scale: Fraction, shift: int,
                          source_modulus: int, accumulator_bits: int):
    """Quote one QK dot product from public per-lane (absolute code bound, scale).

    Returns an integer accumulator bound, a real-unit bound for the aligned
    score, and an error bound against the pre-alignment real-unit score.
    Input bounds must come from producer admission; observed maxima are not a
    certificate. The bound is before the public 1/sqrt(head dimension) factor.
    """
    if len(query) != len(key) or not 1 <= len(query) <= 4096:
        raise ValueError("QK lane geometry differs")
    if (type(source_modulus) is not int or not 3 <= source_modulus < 1 << 32 or source_modulus % 2 == 0
            or type(accumulator_bits) is not int or not 2 <= accumulator_bits <= 64):
        raise ValueError("invalid QK ring geometry")

    def lane(bound, scale):
        if type(bound) is not int or not 0 <= bound <= source_modulus // 2:
            raise ValueError("QK source bound exceeds centered BFV range")
        factor = common_scale_factor(scale, target_scale, shift)
        ratio = Fraction(factor, 1 << shift)
        aligned = round(bound * ratio)
        # Each code can incur public factor-approximation error plus rounding.
        error = min(Fraction(1, 2), bound * ratio) * target_scale
        error += bound * abs(scale - ratio * target_scale)
        return aligned, bound * scale, error

    code_bound, error_bound = 0, Fraction(0)
    for q, k in zip(query, key, strict=True):
        qa, qr, qe = lane(*q)
        ka, kr, ke = lane(*k)
        code_bound += qa * ka
        error_bound += qe * kr + qr * ke + qe * ke
    if code_bound >= 1 << (accumulator_bits - 1):
        raise ValueError("QK signed accumulator bound exceeds its ring")
    return code_bound, code_bound * target_scale ** 2, error_bound
