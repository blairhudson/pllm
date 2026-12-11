from fractions import Fraction

from examples.benchmarks.openfhe_post_rms_domain_control import chebyshev_seed, compare
from examples.benchmarks.openfhe_post_rms_mixed_control import generated_control, screen


def test_generated_rms_replacement_domain_and_tower_comparison():
    result = compare()
    target = result["inverse_relative_target"]
    broad, conditional = result["broad"], result["conditional"]
    for candidate in (broad, conditional):
        assert candidate["samples"] == 131_074
        assert candidate["ideal_relative_tail_bound_before_coefficient_rounding"] <= target / 2
        assert candidate["candidate_max_sampled_relative_error"] < target
        assert candidate["old_max_sampled_relative_error"] > target
        quote = candidate["packed_post_rms"]
        assert quote["additional_rotation_keys"] == []
        assert quote["additional_relinearization_keys"] == 0
    assert broad["degree_64_relative_error_floor"] > target
    assert broad["packed_post_rms"]["operations"] > broad["packed_post_rms"]["operation_limit"]
    assert broad["packed_post_rms"]["output_towers"] < 10
    assert conditional["packed_post_rms"]["operations"] <= conditional["packed_post_rms"]["operation_limit"]
    assert conditional["packed_post_rms"]["output_towers"] == 10
    assert conditional["degree"] == 16
    wider, _ = chebyshev_seed((19 / 128, 3 / 4))
    assert len(wider) - 1 > 16


def test_mixed_causal_rows_refute_both_bounds_despite_repeated_fit():
    control = generated_control()
    assert control["repeated"]["all_screened_rows_robust"]
    mixed = control["mixed"]
    assert mixed["ideal_minimum"][0] <= 0.000256 <= mixed["ideal_minimum"][1]
    assert mixed["ideal_maximum"][0] <= 0.281506 <= mixed["ideal_maximum"][1]
    assert mixed["ideal_refusal"] == mixed["outside_for_entire_error_ball"] == {"below": True, "above": True}


def test_mixed_screen_distinguishes_margin_failure_from_unresolved_overlap():
    # Norm 0.062 fits ideally, but a 1e-3 anti-parallel error can leave the domain.
    norm_sq = Fraction(31, 500)**2
    near_low = screen([(norm_sq, norm_sq)], error=Fraction(1, 1000))
    assert near_low["ideal_refusal"] == near_low["outside_for_entire_error_ball"] == {"below": False, "above": False}
    assert near_low["refutes_uniform_margin"] == {"below": True, "above": False}
    unresolved = screen([(0, Fraction(1, 64))], error=Fraction(1, 1000))
    assert not unresolved["all_screened_rows_robust"]
    assert unresolved["refutes_uniform_margin"] == {"below": False, "above": False}
