import numpy as np
import pytest

from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_score_fusion_interval import (
    RING,
    interval_key_bytes,
    score_interval_share,
)


@pytest.fixture
def executor():
    from pllm import _native

    if not hasattr(getattr(_native, "_ScoreIntervalExecutor", None), "evaluate_columns"):
        pytest.skip("native score interval column executor required")
    return NativeScoreExecutor(threads=2)


def test_native_interval_columns_match_each_party_share_across_batches(executor):
    bits = 8
    width = interval_key_bytes(bits)
    points = np.resize([0, 1, 128, 255], executor._batch_keys + 7)
    opened = np.resize([0, 127, 128, 255, 1, 129, 254], points.size)
    columns = (
        (((1, RING - 1), (128, 1)), 19),  # Total change wraps to zero.
        (((1, 2), (128, 3), (255, 4)), 11),
        (((64, 6), (128, RING - 7)), RING - 1),
        ((), 7),
    )
    for party, body in enumerate(executor._issue(points, bits)):
        actual = executor._evaluate_columns(body, party, bits, opened, width, columns)
        expected = np.array([
            [
                score_interval_share(memoryview(body)[lane * width:(lane + 1) * width],
                                     party, bits, int(y), changes, last)
                for changes, last in columns
            ]
            for lane, y in enumerate(opened)
        ], dtype=np.uint64)
        np.testing.assert_array_equal(actual, expected)


def test_native_interval_columns_enforce_aggregate_work_and_column_count(executor):
    native = executor._executor
    bits = 16
    opened = bytes(2 * executor._batch_keys)
    body = bytes(interval_key_bytes(bits) * executor._batch_keys)
    changes = b"".join(threshold.to_bytes(2, "little") + (1).to_bytes(8, "little")
                       for threshold in range(1, 401))
    assert native.evaluate(body, 0, bits, opened, changes, 400)
    with pytest.raises(ValueError, match="evaluation work limit"):
        native.evaluate_columns(body, 0, bits, opened, ((changes, 400),) * 2)
    for columns in ((), ((b"", 0),) * 33):
        with pytest.raises(ValueError, match="column count"):
            native.evaluate_columns(body, 0, bits, opened, columns)


def test_adapter_splits_work_bounded_batches_and_supports_older_wheels(executor):
    bits = 4
    width = interval_key_bytes(bits)
    opened = np.arange(4, dtype=np.uint16)
    body, _ = executor._issue(opened[::-1], bits)
    columns = ((((1, 2), (5, 3)), 7), (((5, 8),), 21))
    expected = np.column_stack([
        executor._evaluate(body, 0, bits, opened, width, changes, last)
        for changes, last in columns
    ])
    # With the fused work limit below two lanes, use one call per lane.
    executor._batch_work = 3 * bits * 5
    actual = executor._evaluate_columns(body, 0, bits, opened, width, columns)
    np.testing.assert_array_equal(actual, expected)

    executor._batch_work = 0
    actual = executor._evaluate_columns(body, 0, bits, opened, width, columns)
    np.testing.assert_array_equal(actual, expected)
