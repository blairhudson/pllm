from examples.benchmarks.openfhe_post_rms_domain_control import chebyshev_seed, compare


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
