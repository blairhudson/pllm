import itertools
import math
import zlib

import numpy as np
import pytest

from scripts.probe_tvo_sparse_sampling import (
    encoded_public_size,
    log_acceptance,
    residual_records,
    sampling_screen,
    sharpen_envelope,
    split_weights,
    unpack_record,
    upper_dots,
)


def test_public_index_delivery_counts_all_planes_and_group_counts():
    weights = np.tile(np.array([[-128, -1, 127], [0, -9, 6]], dtype=np.int8), (513, 1))
    prefix, _, counts = split_weights(weights, residual_bits=3, group_width=2)
    plane_blocks = [
        np.packbits(prefix.view(np.uint8) & (1 << bit), axis=1, bitorder="little").tobytes()
        for bit in range(3, 8)
    ]
    expected = len(zlib.compress(b"".join(plane_blocks) + counts.tobytes()))
    assert encoded_public_size(prefix, counts, 3) == expected


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_group_counts_bound_signed_dots_and_recover_exact_quantized_rows(bits):
    weights = np.array([[-128, -1, 127], [0, -9, 6], [-16, 1, -5]], dtype=np.int8)
    prefix, tail, counts = split_weights(weights, bits, group_width=2)
    records = residual_records(tail, bits)
    for row, record in enumerate(records):
        low = unpack_record(record.tobytes(), bits, weights.shape[1])
        np.testing.assert_array_equal(prefix[row].astype(np.int16) + low, weights[row])
    for values in itertools.product((-128, -2, 0, 3, 127), repeat=3):
        x = np.array(values, dtype=np.int8)
        observed = upper_dots(prefix.astype(np.int32) @ x, counts, x, group_width=2)
        assert np.all(observed >= weights.astype(np.int32) @ x)


def test_acceptance_uses_all_vocabulary_rows_and_checks_envelope():
    scores = np.array([-3000.0, -3001.0, -3002.0], dtype=np.float32)
    upper = scores + [0.0, 1.0, 3.0]
    expected = sum(math.exp(x) for x in (0, -1, -2)) / (2 + math.e)
    assert math.exp(log_acceptance(scores, upper, 1.0)) == pytest.approx(expected)
    assert log_acceptance(scores, scores, 0.5) == 0.0
    with pytest.raises(ValueError, match="fails to bound"):
        log_acceptance(scores, scores - 1, 1.0)


def test_fixed_refinement_replaces_only_fetched_scores_and_charges_proposals():
    scores = np.array([[0.0, -1.0, -2.0], [-1.0, -2.0, 0.0]])
    upper = np.array([[0.0, 4.0, -1.0], [-1.0, 0.0, 2.0]])
    tightened = sharpen_envelope(scores, upper, np.array([[1], [2]]))
    np.testing.assert_array_equal(tightened, [[0.0, -1.0, -1.0], [-1.0, 0.0, 0.0]])
    assert upper[0, 1] == 4.0
    log_target = math.log(0.01)
    original = sampling_screen(scores, upper, 6, (1.0,), log_target)
    refined = sampling_screen(scores, tightened, 5, (1.0,), log_target)
    assert refined["minimum_acceptance_per_slot_for_target"] > original["minimum_acceptance_per_slot_for_target"]
    assert [result["sampling"][0]["cases_meeting_acceptance_target"] for result in (original, refined)] == [0, 2]
