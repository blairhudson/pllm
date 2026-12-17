"""Check generated precision fixtures against the ordinary dense and RMS oracles."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_precision as screen


def _clear_outputs(data, count):
    # Invert the serialized BSGS diagonals independently of the fixture writer.
    tables = np.frombuffer(data, "<f8", 128 * 128).reshape(2, 64, 128)
    weights = [upstream._dense_weights(head, np.arange(128), 64, 64, 128) for head in tables]
    offset = tables.nbytes
    outputs = []
    for rows in (4, 1, 1):
        records, offset = screen.tail.packed._records(data, offset, count)
        tiles = np.frombuffer(data, "<f8", 3 * 4096, offset).reshape(3, 128, 32)
        offset += tiles.nbytes
        assert not np.any(tiles[:, :, rows:])
        np.testing.assert_array_equal(tiles[:2, :64], tiles[:2, 64:])
        residual = tiles[2] + sum(weight @ head[:64] for weight, head in zip(weights, tiles[:2], strict=True))
        rms = screen.tail.packed.replay(SimpleNamespace(records=records), residual.ravel())[-1]
        outputs.append((residual, rms.reshape(128, 32)))
    assert offset == len(data)
    return np.array(outputs, dtype="<f8")


def test_composed_wire_preserves_all_rows_and_both_heads():
    fixtures = dict(screen._prepare({"direct.bin", "composed.bin"}))
    direct = _clear_outputs(fixtures["direct.bin"], 121)
    composed = _clear_outputs(fixtures["composed.bin"], 127)
    np.testing.assert_array_equal(direct, composed)
    report = screen._measurements(composed.tobytes() + b"\n")
    assert len(report["rms_relative_l2"]) == 6
    assert max(report["residual_l2"]) < 1e-15
    assert report["rms_screen_pass"]


def test_decode_active_and_padding_errors_fail_independently():
    _, data = next(screen._prepare({"direct.bin"}))
    outputs = _clear_outputs(data, 121)
    outputs[1, 1, 0, 1] = 2e-7
    report = screen._measurements(outputs.tobytes() + b"\n")
    assert report["rms_max_abs_inactive_by_phase"] == [0, 2e-7, 0]
    assert not report["rms_screen_pass"]
    outputs[1, 1, 0, 1] = 0
    outputs[2, 1, 0, 0] += 1e-4
    report = screen._measurements(outputs.tobytes() + b"\n")
    assert report["rms_relative_l2"][-1] > screen.control.RELATIVE_TARGET
    assert not report["rms_screen_pass"]
    outputs[2, 0, 0, 31] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        screen._measurements(outputs.tobytes() + b"\n")
