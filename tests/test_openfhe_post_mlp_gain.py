from hashlib import sha256

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_post_mlp_gain as gain


def test_composed_gain_clear_parity_with_unchanged_legacy():
    plans, report = gain.comparison()
    data, legacy, _, schedule = control.fixture()
    assert plans["baseline"] == legacy
    assert control.resource_quote(data, legacy, schedule)["estimated_peak_bytes"] == 5_286_486_325
    assert report["tower_path"] == [20, 10, 9, 4, 3, 2]
    assert report["rotation_keys"] == (32, 64, 256, 512, 2048)
    assert report["relinearization_keys"] == 1
    assert (report["rms_live_tower_cap"], report["held_reply_live_tower_cap"]) == (195, 207)
    for arm, prefix_count, rms_count in (("baseline", 21, 114), ("pre", 25, 118), ("post", 25, 118)):
        result = report["arms"][arm]
        assert sha256(plans[arm]).hexdigest() == result["full_plan_sha256"]
        assert result["prefix_operations"] == prefix_count
        assert result["prefix_live_towers_trimmed"] == 57
        assert result["prefix_live_towers_with_original_skip"] == 77
        assert result["peak_live_towers_with_held_reply"] == 205
        assert [(p["operations"], p["live_towers"]) for p in result["rms_schedules"]] == [(rms_count, 193)] * 2
        assert [p["original_retained_skip_live_towers"] for p in result["rms_schedules"]] == [213, 213]
        assert result["checked_terminal_slots"] == 16_384
        assert result["rms_padding_abs_error_per_phase"] == [0, 0]
        assert result["mlp_padding_max_abs"] == 0
        assert np.max(result["rms_relative_l2_per_row"]) < 2e-8
        assert max(result["mlp_max_abs_error_per_phase"]) < 7e-8
    assert len(set(plans.values())) == 3


def _flip_byte(data, index):
    return data[:index] + bytes([data[index] ^ 1]) + data[index + 1:]


@pytest.mark.parametrize("index, message", [(0, "fixture digest"), (1, "legacy full plan digest")])
def test_composed_gain_refuses_legacy_drift(index, message):
    inputs = list(control.fixture())
    inputs[index] = _flip_byte(inputs[index], len(inputs[index]) - 1)
    with pytest.raises(ValueError, match=message):
        gain._comparison(*inputs)


def test_composed_gain_refuses_candidate_drift(monkeypatch):
    build = gain._build

    def shifted_insert(records, insert):
        return build(records, 7 if insert == 5 else insert)

    monkeypatch.setattr(gain, "_build", shifted_insert)
    with pytest.raises(ValueError, match="pre RMS digest drift"):
        gain.comparison()


@pytest.mark.parametrize("index", [21, 22])
def test_clear_domain_refuses_coefficient_or_epsilon_drift(index):
    data, plan, _, _ = control.fixture()
    source = np.frombuffer(data, dtype="<f8", count=control.SLOTS)
    records, _ = gain._records(plan, 0, 114)
    records[index] = _flip_byte(records[index], 6)
    with pytest.raises(ValueError, match="affine coefficient or epsilon offset drift"):
        gain._domain(source, records, 1)
