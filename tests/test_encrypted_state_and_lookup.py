"""Numerical regressions for the bounded encrypted operator experiments."""
import json

import numpy as np
import pytest

from pllm import _native


def test_interleaved_ckks_layout_uses_distinct_key_and_value_tiles():
    plan = json.loads(_native.ckks_interleaved_cache_layout(8, 2, 2, 5))
    assert plan["output_slots"] == [[0, 4], [2, 6]]
    assert plan["tokens"][3]["key"] == [[[1, 1], [1, 5]], [[1, 3], [1, 7]]]
    assert plan["tokens"][3]["value"] == [[[1, 1], [0, 5]], [[1, 3], [0, 7]]]
    assert plan["tokens"][4]["key"] == [[[2, 0], [2, 4]], [[2, 2], [2, 6]]]
    assert plan["tokens"][4]["value"] == [[[2, 0], [3, 4]], [[2, 2], [3, 6]]]
    assert all(op["retain_parent"] for op in plan["tokens"][3]["append"])
    assert not any(op["retain_parent"] for op in plan["tokens"][4]["append"])
    with pytest.raises(ValueError, match="geometry bound"):
        _native.ckks_interleaved_cache_layout(64, 2, 2, 5)


def test_encrypted_kv_append_and_attention_across_both_boundaries():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_interleaved_cache import benchmark

    report = benchmark()
    assert report["ciphertexts_before_append"] == {"key": 2, "value": 2}
    assert report["ciphertexts_after_append"] == {"key": 3, "value": 4}
    assert report["max_abs_ckks_error"] < 1e-5
    assert report["max_abs_softmax_error"] < 0.005
    assert report["remaining_depth"] == 0


def test_encrypted_affine_lookup_checks_every_cell_and_masks_unused_slots():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_affine_lookup import benchmark

    report = benchmark()
    assert report["checked_outputs"] == 48
    assert report["checked_zero_slots"] == report["degree"] - 48
    assert report["final_noise_budget_bits"] > 0
    assert report["max_abs_reciprocal_error"] < 0.01


def test_encrypted_denominator_selects_across_cell_boundaries():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_affine_lookup import benchmark_encrypted_denominator

    report = benchmark_encrypted_denominator()
    assert report["checked_outputs"] == 23
    assert report["checked_zero_slots"] == report["degree"] - 23
    assert report["final_noise_budget_bits"] > 0
    assert report["max_abs_reciprocal_error"] < 0.031


def test_nexus_softmax_keeps_logit_spread_and_excludes_padding():
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm.runtime.encrypted_attention import _ckks_rows

    rows = [np.array([0., -1., -3.]), np.array([4., -12., -100.]), np.zeros(8)]
    results = _ckks_rows(seal, rows, "repeated_squaring", b"\0" * 32)
    for row, actual in zip(rows, results, strict=True):
        expected = np.exp(row - row.max())
        np.testing.assert_allclose(actual, expected / expected.sum(), atol=0.001)
