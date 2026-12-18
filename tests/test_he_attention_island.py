"""Generated attention-island reference, admission and failure checks."""

import numpy as np
import pytest

from examples.benchmarks import he_attention_island as probe


def test_plain_reference_uses_only_causal_prefix_and_distinguishes_stale_append():
    q, k, v = probe.fixture()
    probe.checked_fixture(q, k, v)
    # One visible key: normalized attention returns exactly its value.
    np.testing.assert_allclose(probe.oracle(q, k, v, 0, exact=True), v[0])
    edited = v.copy()
    edited[-1] = 50
    np.testing.assert_array_equal(
        probe.oracle(q, k, v, 2, exact=True), probe.oracle(q, k, edited, 2, exact=True),
    )
    final = probe.oracle(q, k, v, 3, exact=True)
    stale = probe.oracle(q, k, v, 3, exact=True, omit=(2,))
    assert np.max(np.abs(final - stale)) > 10 * probe.EXP_ATOL


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), 0.2500001))
def test_fixture_admission_rejects_nonfinite_and_out_of_range_operands(bad):
    q, k, v = probe.fixture()
    q[0, 0, 0] = bad
    with pytest.raises(ValueError, match="operand range"):
        probe.checked_fixture(q, k, v)


@pytest.mark.parametrize(
    "layout", [(2, True, 0, 4), (4, True, 1, 4), (4, False, 0, 5), (4, False, 2, 2)]
)
def test_layout_refuses_unsupported_combinations(layout):
    with pytest.raises(ValueError, match="outside profile"):
        probe.binding(*layout)


def test_binding_changes_with_layout_and_public_position_extent():
    bindings = {
        probe.binding(4, True, 0, 4), probe.binding(1, True, 0, 4),
        probe.binding(4, False, 0, 4), probe.binding(4, False, 2, 4),
    }
    assert len(bindings) == 4


def test_normalization_interval_covers_corner_scores():
    bound = 2 * probe.BOUND**2 / np.sqrt(2)
    lo, hi = (1 - bound / 4) ** 4, (1 + bound / 4) ** 4
    assert 0 < lo < hi < 2
    # Two Goldschmidt iterations leave the fourth power of the initial error.
    assert max((1 - lo) ** 4, (1 - hi) ** 4) < 8e-5
