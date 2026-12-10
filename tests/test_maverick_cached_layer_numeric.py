import hashlib
from io import BytesIO

import numpy as np
import pytest

from benchmarks.research.maverick_cached_layer_numeric import (
    authenticate,
    certified_projection,
    q16_to_bf16_words,
)


def test_signed_tile_lifts_are_summed_without_a_whole_dot_field_limit():
    weights = np.full((64, 128), 3000, dtype=np.int64)
    inputs = np.stack([weights[0], -weights[0]])
    output, stats = certified_projection(weights, inputs)
    np.testing.assert_array_equal(output[:, 0], [1_152_000_000, -1_152_000_000])
    assert stats["tile_absolute_bound_max"] == 576_000_000
    assert stats["whole_dot_uncertified_rows"] == output.size

    with pytest.raises(ValueError, match="tile lacks a signed no-wrap certificate"):
        certified_projection(weights * 2, inputs)


def test_q16_to_bf16_rounds_once_at_signed_midpoints():
    sums = np.array([0, 65536, -65536, 16842751, 16842752, 16842753, -16842753])
    expected = [0, 0x3F80, 0xBF80, 0x4380, 0x4380, 0x4381, 0xC381]
    np.testing.assert_array_equal(q16_to_bf16_words(sums), expected)


def test_capture_validates_selected_and_unselected_bytes_before_returning():
    source = b"abcdef"
    lock = {"path": "fixture", "size": len(source), "sha256": hashlib.sha256(source).hexdigest()}
    regions = [(4, 2), (1, 2)]
    assert authenticate(BytesIO(source), lock, regions) == {(1, 2): b"bc", (4, 2): b"ef"}

    for tampered in (b"abcdeX", b"Xbcdef", source + b"X"):
        with pytest.raises(ValueError, match="file identity mismatch"):
            authenticate(BytesIO(tampered), lock, regions)
    with pytest.raises(ValueError, match="overlapping capture"):
        authenticate(BytesIO(source), lock, [(1, 4), (4, 2)])
