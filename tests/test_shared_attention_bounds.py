from fractions import Fraction
from itertools import product

import pytest

from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound


def test_common_scale_bounds_generated_dot_in_real_units():
    query = [(3, Fraction(3, 16)), (2, Fraction(7, 48))]
    key = [(2, Fraction(5, 16)), (3, Fraction(1, 8))]
    scale = Fraction(1, 4)
    shift = 4
    code_bound, real_bound, error_bound = common_scale_qk_bound(
        query, key, target_scale=scale, shift=shift, source_modulus=127, accumulator_bits=64)
    codes = []
    for values in product(*(range(-bound, bound + 1) for bound, _ in query + key)):
        aligned = [round(Fraction(code * common_scale_factor(unit, scale, shift), 1 << shift))
                   for code, (_, unit) in zip(values, query + key, strict=True)]
        result = aligned[0] * aligned[2] + aligned[1] * aligned[3]
        original = sum(values[i] * values[i + 2] * query[i][1] * key[i][1] for i in range(2))
        codes.append(result)
        assert abs(result * scale ** 2) <= real_bound
        assert abs(result * scale ** 2 - original) <= error_bound
    assert max(map(abs, codes)) == code_bound


def test_common_scale_refuses_bfv_wrap_and_signed_accumulator_overflow():
    kwargs = dict(target_scale=Fraction(1), shift=1, source_modulus=127, accumulator_bits=8)
    with pytest.raises(ValueError, match="centered BFV"):
        common_scale_qk_bound([(64, Fraction(1))], [(0, Fraction(1))], **kwargs)
    with pytest.raises(ValueError, match="accumulator"):
        common_scale_qk_bound([(12, Fraction(1))], [(11, Fraction(1))], **kwargs)
